#!/usr/bin/env python3
import argparse
import csv
import os
import shutil
import subprocess
import time
from pathlib import Path


def parse_list(text):
    return [int(x) for x in text.split(",") if x.strip()]


def latest_metrics_path(size):
    return Path(os.environ.get("INSITUANN_IVFPQ_METRICS_CSV", f"ivfpq_search_sift_pq_{size}_metrics.csv"))


def read_metrics(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def probe_block_threads(local_k):
    if local_k <= 10:
        return 8 * 32
    if local_k <= 16:
        return 4 * 32
    return 2 * 32


def main():
    ap = argparse.ArgumentParser(description="Sweep Residual PQ GPU parameters and record runnable configs.")
    ap.add_argument("--bin", default="./build/tests/benchmark/ivfpq_search/test_ivfpq_search")
    ap.add_argument("--size", default="1M")
    ap.add_argument("--nlist", type=int, default=4096)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--nquery", type=int, default=1000)
    ap.add_argument("--batch-size", default="256", help="single value or comma-separated list")
    ap.add_argument("--nprobe-list", default="16,64")
    ap.add_argument("--m-list", default="16")
    ap.add_argument("--thread-k-list", default="4,8,16")
    ap.add_argument("--local-k-list", default="10,16,32")
    ap.add_argument("--global-k-list", default="32,64,128,256")
    ap.add_argument("--layout", default="rowmajor", choices=["rowmajor", "aosoa"])
    ap.add_argument("--breakdown", action="store_true")
    ap.add_argument("--timeout-sec", type=int, default=0, help="per variant timeout; 0 disables timeout")
    ap.add_argument("--out-dir", default="tests/run_logs/residual_pq_gpu/param_sweep")
    args = ap.parse_args()
    batch_sizes = parse_list(args.batch_size)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    summary_path = out_dir / f"rpq_gpu_param_sweep_{args.size}_{stamp}.csv"

    fields = [
        "status", "returncode", "size", "nlist", "topk", "nquery", "batch_size",
        "nprobe", "pq_m", "thread_k", "local_k", "global_k", "layout",
        "gpu_ms", "coarse_search_ms", "rpq_gpu_search_ms", "rpq_probe_topk_ms",
        "rpq_global_reduce_ms", "rpq_d2h_ids_ms", "rpq_cpu_rerank_ms",
        "recall", "recall_at_1", "recall_at_5", "cpu_gpu_match",
        "log", "metrics_csv", "error_tail",
    ]
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for pq_m in parse_list(args.m_list):
            for thread_k in parse_list(args.thread_k_list):
                for local_k in parse_list(args.local_k_list):
                    for global_k in parse_list(args.global_k_list):
                        for batch_size in batch_sizes:
                            for nprobe in parse_list(args.nprobe_list):
                                row = {
                                    "size": args.size,
                                    "nlist": args.nlist,
                                    "topk": args.topk,
                                    "nquery": args.nquery,
                                    "batch_size": batch_size,
                                    "nprobe": nprobe,
                                    "pq_m": pq_m,
                                    "thread_k": thread_k,
                                    "local_k": local_k,
                                    "global_k": global_k,
                                    "layout": args.layout,
                                }
                                if pq_m != 16:
                                    row.update({
                                        "status": "unsupported",
                                        "returncode": "",
                                        "error_tail": "current SIFT residual PQ GPU kernel supports pq_m=16 only",
                                    })
                                    writer.writerow(row)
                                    f.flush()
                                    print(
                                        f"[insituann:rpq_gpu_param_sweep:variant] "
                                        f"status=unsupported m={pq_m} thread_k={thread_k} "
                                        f"local_k={local_k} global_k={global_k} nprobe={nprobe} "
                                        f"reason=pq_m_not_supported",
                                        flush=True,
                                    )
                                    continue
                                if thread_k < 4:
                                    row.update({
                                        "status": "unsupported",
                                        "returncode": "",
                                        "error_tail": "current residual PQ GPU probe kernel sweep supports thread_k>=4",
                                    })
                                    writer.writerow(row)
                                    f.flush()
                                    print(
                                        f"[insituann:rpq_gpu_param_sweep:variant] "
                                        f"status=unsupported m={pq_m} thread_k={thread_k} "
                                        f"local_k={local_k} global_k={global_k} nprobe={nprobe} "
                                        f"reason=thread_k_lt_4",
                                        flush=True,
                                    )
                                    continue
                                if thread_k * probe_block_threads(local_k) < local_k:
                                    row.update({
                                        "status": "unsupported",
                                        "returncode": "",
                                        "error_tail": "thread_k * block_threads is smaller than local_k",
                                    })
                                    writer.writerow(row)
                                    f.flush()
                                    print(
                                        f"[insituann:rpq_gpu_param_sweep:variant] "
                                        f"status=unsupported m={pq_m} thread_k={thread_k} "
                                        f"local_k={local_k} global_k={global_k} nprobe={nprobe} "
                                        f"reason=thread_k_block_threads_lt_local_k",
                                        flush=True,
                                    )
                                    continue

                                log_path = out_dir / (
                                    f"m{pq_m}_tk{thread_k}_lk{local_k}_gk{global_k}_"
                                    f"np{nprobe}_bs{batch_size}_{stamp}.log"
                                )
                                env = os.environ.copy()
                                env["INSITUANN_RPQ_CODE_LAYOUT"] = "rowmajor" if args.layout == "rowmajor" else "aosoa"
                                env["INSITUANN_RPQ_THREAD_K"] = str(thread_k)
                                env["INSITUANN_RPQ_LOCAL_K"] = str(local_k)
                                env["INSITUANN_RPQ_GLOBAL_K"] = str(global_k)
                                env["INSITUANN_NPROBE_LIST"] = str(nprobe)
                                env["INSITUANN_BATCH_SIZE_LIST"] = str(batch_size)
                                env["INSITUANN_CPU_FINE_THREADS"] = env.get("INSITUANN_CPU_FINE_THREADS", "32")
                                env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", env["INSITUANN_CPU_FINE_THREADS"])
                                env["INSITUANN_SKIP_CPU_BASELINE"] = "1"
                                env["INSITUANN_PHASE_LOG"] = "1"
                                if args.breakdown:
                                    env["INSITUANN_PQ_BREAKDOWN"] = "1"

                                cmd = [
                                    args.bin,
                                    "sift",
                                    args.size,
                                    str(args.nlist),
                                    str(args.topk),
                                    str(args.nquery),
                                    str(batch_size),
                                ]
                                print(
                                    f"[insituann:rpq_gpu_param_sweep:start] "
                                    f"m={pq_m} thread_k={thread_k} local_k={local_k} "
                                    f"global_k={global_k} nprobe={nprobe} batch_size={batch_size} "
                                    f"layout={args.layout} log={log_path}",
                                    flush=True,
                                )
                                t0 = time.monotonic()
                                with log_path.open("w") as log:
                                    try:
                                        proc = subprocess.run(
                                            cmd,
                                            env=env,
                                            stdout=log,
                                            stderr=subprocess.STDOUT,
                                            text=True,
                                            timeout=(args.timeout_sec if args.timeout_sec > 0 else None),
                                        )
                                        timed_out = False
                                    except subprocess.TimeoutExpired:
                                        log.write(f"\n[insituann:rpq_gpu_param_sweep:error] timeout_sec={args.timeout_sec}\n")
                                        proc = subprocess.CompletedProcess(cmd, returncode=124)
                                        timed_out = True
                                elapsed_sec = time.monotonic() - t0

                                row["returncode"] = proc.returncode
                                row["log"] = str(log_path)
                                metric_path = latest_metrics_path(args.size)
                                if proc.returncode == 0 and metric_path.exists():
                                    copied = out_dir / (
                                        f"m{pq_m}_tk{thread_k}_lk{local_k}_gk{global_k}_"
                                        f"np{nprobe}_bs{batch_size}_{stamp}.csv"
                                    )
                                    shutil.copyfile(metric_path, copied)
                                    rows = read_metrics(copied)
                                    metric = rows[-1] if rows else {}
                                    row.update({
                                        "status": "ok",
                                        "metrics_csv": str(copied),
                                        "gpu_ms": metric.get("gpu_ms", ""),
                                        "coarse_search_ms": metric.get("coarse_search_ms", ""),
                                        "rpq_gpu_search_ms": metric.get("rpq_gpu_search_ms", ""),
                                        "rpq_probe_topk_ms": metric.get("rpq_probe_topk_ms", ""),
                                        "rpq_global_reduce_ms": metric.get("rpq_global_reduce_ms", ""),
                                        "rpq_d2h_ids_ms": metric.get("rpq_d2h_ids_ms", ""),
                                        "rpq_cpu_rerank_ms": metric.get("rpq_cpu_rerank_ms", ""),
                                        "recall": metric.get("recall", ""),
                                        "recall_at_1": metric.get("recall_at_1", ""),
                                        "recall_at_5": metric.get("recall_at_5", ""),
                                        "cpu_gpu_match": metric.get("cpu_gpu_match", ""),
                                    })
                                else:
                                    tail = ""
                                    try:
                                        lines = log_path.read_text(errors="replace").splitlines()
                                        tail = " | ".join(lines[-8:])
                                    except OSError:
                                        pass
                                    row.update({
                                        "status": "timeout" if timed_out else "fail",
                                        "error_tail": tail,
                                    })
                                writer.writerow(row)
                                f.flush()
                                print(
                                    f"[insituann:rpq_gpu_param_sweep:variant] "
                                    f"status={row.get('status')} m={pq_m} thread_k={thread_k} "
                                    f"local_k={local_k} global_k={global_k} nprobe={nprobe} "
                                    f"elapsed_sec={elapsed_sec:.3f} returncode={proc.returncode} "
                                    f"gpu_ms={row.get('gpu_ms','')} recall={row.get('recall','')} "
                                    f"log={log_path}",
                                    flush=True,
                                )

    print(f"[insituann:rpq_gpu_param_sweep:summary] csv={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
