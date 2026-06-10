#!/usr/bin/env python3
import argparse
import json
import sys


def bench(fn, torch, rounds, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rounds):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/tmp/flash-kmeans-src")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--b", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--heuristic", action="store_true")
    ap.add_argument("--block-n", type=int)
    ap.add_argument("--block-k", type=int)
    ap.add_argument("--num-warps", type=int)
    ap.add_argument("--num-stages", type=int)
    args = ap.parse_args()

    sys.path.insert(0, args.src)
    import torch
    from flash_kmeans.assign_euclid_triton import euclid_assign_triton

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    torch.manual_seed(1234)
    x = torch.randn(args.b, args.n, args.d, device="cuda", dtype=dtype)
    c = torch.randn(args.b, args.k, args.d, device="cuda", dtype=dtype)
    x_sq = (x.float() ** 2).sum(-1)
    c_sq = (c.float() ** 2).sum(-1)
    out = torch.empty((args.b, args.n), device="cuda", dtype=torch.int32)

    kwargs = {"c_sq": c_sq, "use_heuristic": args.heuristic}
    if args.block_n is not None:
        kwargs["BLOCK_N"] = args.block_n
    if args.block_k is not None:
        kwargs["BLOCK_K"] = args.block_k
    if args.num_warps is not None:
        kwargs["num_warps"] = args.num_warps
    if args.num_stages is not None:
        kwargs["num_stages"] = args.num_stages

    def run():
        euclid_assign_triton(x, c, x_sq, out, **kwargs)

    # Trigger compilation outside measurement.
    run()
    torch.cuda.synchronize()
    ms = bench(run, torch, args.rounds, args.warmup)
    gpair_per_s = (args.b * args.n * args.k) / (ms * 1.0e6)
    result = {
        "b": args.b,
        "n": args.n,
        "k": args.k,
        "d": args.d,
        "dtype": args.dtype,
        "heuristic": args.heuristic,
        "rounds": args.rounds,
        "warmup": args.warmup,
        "triton_assign_ms": ms,
        "gpair_per_s": gpair_per_s,
        "block_n": args.block_n,
        "block_k": args.block_k,
        "num_warps": args.num_warps,
        "num_stages": args.num_stages,
    }
    print("[insituann:flash_kmeans_upstream:summary] " + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
