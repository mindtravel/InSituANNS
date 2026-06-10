#!/usr/bin/env python3
import argparse
import json
import sys
import time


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


def parse_int_list(value):
    return [int(x) for x in value.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/tmp/flash-kmeans-src")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--b", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--block-n", default="32,64,128,256")
    ap.add_argument("--block-k", default="16,32,64,128,256")
    ap.add_argument("--block-d", default="16,32,64,128")
    ap.add_argument("--warps", default="4,8")
    ap.add_argument("--stages", default="1,2,3,4")
    ap.add_argument("--max-tile", type=int, default=32768)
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

    block_ns = parse_int_list(args.block_n)
    block_ks = parse_int_list(args.block_k)
    block_ds = parse_int_list(args.block_d)
    warps = parse_int_list(args.warps)
    stages = parse_int_list(args.stages)

    best = None
    total = 0
    ok_count = 0
    start_wall = time.time()

    for bn in block_ns:
        for bk in block_ks:
            if bn * bk > args.max_tile:
                continue
            for bd in block_ds:
                if bd > max(args.d, 16):
                    continue
                for nw in warps:
                    for ns in stages:
                        total += 1
                        config = {
                            "BLOCK_N": bn,
                            "BLOCK_K": bk,
                            "BLOCK_D": bd,
                            "num_warps": nw,
                            "num_stages": ns,
                        }

                        def run():
                            euclid_assign_triton(
                                x,
                                c,
                                x_sq,
                                out,
                                c_sq=c_sq,
                                config=config,
                                use_heuristic=False,
                            )

                        row = {
                            "n": args.n,
                            "k": args.k,
                            "d": args.d,
                            "dtype": args.dtype,
                            "block_n": bn,
                            "block_k": bk,
                            "block_d": bd,
                            "num_warps": nw,
                            "num_stages": ns,
                            "rounds": args.rounds,
                            "warmup": args.warmup,
                            "ok": False,
                        }
                        try:
                            # Compile outside the timed section.
                            run()
                            torch.cuda.synchronize()
                            ms = bench(run, torch, args.rounds, args.warmup)
                            gpair_per_s = (args.b * args.n * args.k) / (ms * 1.0e6)
                            row.update({
                                "ok": True,
                                "triton_assign_ms": ms,
                                "gpair_per_s": gpair_per_s,
                            })
                            ok_count += 1
                            if best is None or ms < best["triton_assign_ms"]:
                                best = dict(row)
                        except Exception as exc:
                            row["error"] = str(exc).splitlines()[0][:240]
                            try:
                                torch.cuda.synchronize()
                            except Exception:
                                pass
                            torch.cuda.empty_cache()

                        print("[insituann:flash_kmeans_upstream:variant] " +
                              json.dumps(row, sort_keys=True), flush=True)

    summary = {
        "n": args.n,
        "k": args.k,
        "d": args.d,
        "dtype": args.dtype,
        "total": total,
        "ok": ok_count,
        "wall_s": time.time() - start_wall,
        "best": best,
    }
    print("[insituann:flash_kmeans_upstream:summary] " +
          json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
