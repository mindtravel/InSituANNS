#!/usr/bin/env python3
import argparse
import csv
import itertools
import json
import re
import subprocess
import sys
import time
from pathlib import Path


SUMMARY_PREFIX = "[insituann:flash_kmeans_assign:summary]"
VARIANT_PREFIX = "[insituann:flash_kmeans_local_sweep:variant]"
SUMMARY_SWEEP_PREFIX = "[insituann:flash_kmeans_local_sweep:summary]"
PHASE_PREFIX = "[insituann:flash_kmeans_local_sweep:phase]"


def parse_int_list(value):
    return [int(item) for item in value.split(",") if item.strip()]


def parse_key_values(line):
    payload = line.split("]", 1)[1].strip()
    row = {}
    for token in payload.split():
        if "=" not in token:
            continue
        key, raw = token.split("=", 1)
        if raw in {"nan", "-nan"}:
            row[key] = raw
            continue
        try:
            if any(ch in raw for ch in [".", "e", "E"]):
                row[key] = float(raw)
            else:
                row[key] = int(raw)
        except ValueError:
            row[key] = raw
    return row


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


class TeeLogger:
    def __init__(self, path):
        self.path = path
        self.file = open(path, "w", encoding="utf-8")

    def write_line(self, line):
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


def main():
    ap = argparse.ArgumentParser(
        description="Sweep local Flash-KMeans v6 runtime parameters with compact prefixed logs.")
    ap.add_argument("--bin", default="./build/tests/unit/clustering/test_flash_kmeans_assign")
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--k", type=int, default=131072)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--variant", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--centroid-tiles", default="256")
    ap.add_argument("--cutlass-k-tiles", default="16,32")
    ap.add_argument("--cutlass-stages", default="2,4")
    ap.add_argument("--shared-reduce-min-tiles", default="1,32,64,128,256,512,1024,2048,4096,8192")
    ap.add_argument("--small-reduce-max-tiles", default="0,4,8,16,32")
    ap.add_argument("--limit", type=int, default=0, help="Stop after this many variants; 0 means no limit.")
    ap.add_argument("--out-dir", default="tests/run_logs")
    ap.add_argument("--separate-process", action="store_true",
                    help="Run each parameter combination in a fresh process. Default reuses one process and one data allocation.")
    args = ap.parse_args()

    repo = Path.cwd()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = out_dir / f"test_flash_kmeans_assign_sweep_{args.n}_{args.k}_{stamp}.log"
    jsonl_path = out_dir / f"test_flash_kmeans_assign_sweep_{args.n}_{args.k}_{stamp}.jsonl"
    csv_path = out_dir / f"test_flash_kmeans_assign_sweep_{args.n}_{args.k}_{stamp}.csv"

    centroid_tiles = parse_int_list(args.centroid_tiles)
    cutlass_k_tiles = parse_int_list(args.cutlass_k_tiles)
    cutlass_stages = parse_int_list(args.cutlass_stages)
    shared_reduce_min_tiles = parse_int_list(args.shared_reduce_min_tiles)
    small_reduce_max_tiles = parse_int_list(args.small_reduce_max_tiles)

    matrix = list(itertools.product(
        centroid_tiles,
        cutlass_k_tiles,
        cutlass_stages,
        shared_reduce_min_tiles,
        small_reduce_max_tiles,
    ))
    if args.limit > 0:
        matrix = matrix[:args.limit]

    logger = TeeLogger(log_path)
    jsonl = open(jsonl_path, "w", encoding="utf-8")
    rows = []
    best = None
    start_wall = time.time()

    logger.write_line(
        f"{PHASE_PREFIX} start repo={repo} log={log_path} jsonl={jsonl_path} csv={csv_path} "
        f"n={args.n} k={args.k} d={args.d} variant={args.variant} rounds={args.rounds} total={len(matrix)}")

    try:
        if not args.separate_process and args.limit <= 0:
            cmd = [
                args.bin,
                "--sweep-flash-only",
                str(args.n),
                str(args.k),
                str(args.d),
                str(args.variant),
                str(args.rounds),
                args.centroid_tiles,
                args.cutlass_k_tiles,
                args.cutlass_stages,
                args.shared_reduce_min_tiles,
                args.small_reduce_max_tiles,
            ]
            logger.write_line(f"{PHASE_PREFIX} mode=single_process cmd={' '.join(cmd)}")
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=repo,
            )
            case_id = 0
            for line in proc.stdout.splitlines():
                logger.write_line(line)
                if line.startswith(SUMMARY_PREFIX):
                    case_id += 1
                    row = {
                        "case": case_id,
                        "total": len(matrix),
                        "returncode": proc.returncode,
                        "ok": proc.returncode == 0,
                    }
                    row.update(parse_key_values(line))
                    if row["ok"] and "flash_ms" in row:
                        row["gpair_per_s"] = (args.n * args.k) / (float(row["flash_ms"]) * 1.0e6)
                        if best is None or float(row["flash_ms"]) < float(best["flash_ms"]):
                            best = dict(row)
                    rows.append(row)
                    jsonl.write(json.dumps(row, sort_keys=True) + "\n")
                    jsonl.flush()
                    logger.write_line(VARIANT_PREFIX + " " + json.dumps(row, sort_keys=True))
            if not rows:
                rows.append({
                    "case": 1,
                    "total": len(matrix),
                    "ok": False,
                    "returncode": proc.returncode,
                    "error": " | ".join(proc.stdout.splitlines()[-5:])[-500:],
                })
        else:
            for index, (centroid_tile, cutlass_k_tile, stages, shared_min, small_max) in enumerate(matrix, start=1):
                cmd = [
                    args.bin,
                    "--bench-flash-only",
                    str(args.n),
                    str(args.k),
                    str(args.d),
                    str(args.variant),
                    str(args.rounds),
                    str(centroid_tile),
                    str(cutlass_k_tile),
                    str(stages),
                    str(shared_min),
                    str(small_max),
                ]
                label = (
                    f"ctile{centroid_tile}_ktile{cutlass_k_tile}_s{stages}_"
                    f"shared{shared_min}_small{small_max}")
                logger.write_line(f"{PHASE_PREFIX} case={index}/{len(matrix)} label={safe_name(label)} cmd={' '.join(cmd)}")

                row = {
                    "case": index,
                    "total": len(matrix),
                    "n": args.n,
                    "k": args.k,
                    "d": args.d,
                    "variant": args.variant,
                    "rounds": args.rounds,
                    "centroid_tile": centroid_tile,
                    "cutlass_k_tile": cutlass_k_tile,
                    "cutlass_stages": stages,
                    "shared_reduce_min_tiles": shared_min,
                    "small_reduce_max_tiles": small_max,
                    "ok": False,
                }
                case_start = time.time()
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    cwd=repo,
                )
                row["returncode"] = proc.returncode
                row["wall_s"] = time.time() - case_start

                summary_seen = False
                for line in proc.stdout.splitlines():
                    logger.write_line(line)
                    if line.startswith(SUMMARY_PREFIX):
                        row.update(parse_key_values(line))
                        summary_seen = True

                row["ok"] = proc.returncode == 0 and summary_seen
                if not summary_seen:
                    tail = proc.stdout.splitlines()[-5:]
                    row["error"] = " | ".join(tail)[-500:]

                if row["ok"] and "flash_ms" in row:
                    row["gpair_per_s"] = (args.n * args.k) / (float(row["flash_ms"]) * 1.0e6)
                    if best is None or float(row["flash_ms"]) < float(best["flash_ms"]):
                        best = dict(row)

                rows.append(row)
                jsonl.write(json.dumps(row, sort_keys=True) + "\n")
                jsonl.flush()
                logger.write_line(VARIANT_PREFIX + " " + json.dumps(row, sort_keys=True))

    finally:
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        summary = {
            "n": args.n,
            "k": args.k,
            "d": args.d,
            "variant": args.variant,
            "rounds": args.rounds,
            "total": len(rows),
            "ok": sum(1 for row in rows if row.get("ok")),
            "failed": sum(1 for row in rows if not row.get("ok")),
            "wall_s": time.time() - start_wall,
            "best": best,
            "log": str(log_path),
            "jsonl": str(jsonl_path),
            "csv": str(csv_path),
        }
        logger.write_line(SUMMARY_SWEEP_PREFIX + " " + json.dumps(summary, sort_keys=True))
        jsonl.close()
        logger.close()

    return 0 if any(row.get("ok") for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
