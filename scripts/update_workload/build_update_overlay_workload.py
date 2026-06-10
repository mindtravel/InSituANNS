#!/usr/bin/env python3
"""Build a paper-style update overlay workload manifest.

This builder emits the new update workload format used by the shared benchmark
path.  It intentionally does not generate per-timepoint GT files; benchmarks
construct dynamic GT at runtime from static_gt + active inserts + tombstones.
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np


def parse_i64_list(text: str) -> list[int]:
    return [int(x) for x in text.replace(",", " ").split() if x]


def read_header(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        data = f.read(8)
    if len(data) != 8:
        raise RuntimeError(f"short header: {path}")
    n, d = struct.unpack("ii", data)
    return int(n), int(d)


def write_random_u8_vectors(path: Path, n: int, dim: int, seed: int, chunk: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with path.open("wb") as f:
        f.write(struct.pack("ii", n, dim))
        done = 0
        while done < n:
            cnt = min(chunk, n - done)
            rows = rng.integers(0, 256, size=(cnt, dim), dtype=np.uint8)
            rows.tofile(f)
            done += cnt



def write_timepoints(path: Path, timepoints: list[int], inserts: list[int], deletes: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timepoint_index", "timepoint", "active_insert_n", "active_delete_n"])
        for i, (t, ins, dele) in enumerate(zip(timepoints, inserts, deletes)):
            w.writerow([i, t, ins, dele])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="sift1b")
    ap.add_argument("--base-n", type=int, required=True)
    ap.add_argument("--query", type=Path, required=True)
    ap.add_argument("--static-gt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--gt-pool-k", type=int, default=1000)
    ap.add_argument("--timepoints", default="0,1,2,3")
    ap.add_argument("--insert-counts", default="0,10000000,50000000,100000000")
    ap.add_argument("--delete-counts", default="0,10000000,50000000,100000000")
    ap.add_argument("--seed", type=int, default=20260531)
    ap.add_argument("--chunk", type=int, default=100000)
    args = ap.parse_args()

    timepoints = parse_i64_list(args.timepoints)
    insert_counts = parse_i64_list(args.insert_counts)
    delete_counts = parse_i64_list(args.delete_counts)
    if not (len(timepoints) == len(insert_counts) == len(delete_counts)):
        raise SystemExit("timepoints, insert-counts, and delete-counts must have the same length")
    if args.topk <= 0:
        raise SystemExit("topk must be positive")
    if args.base_n <= 0:
        raise SystemExit("base-n must be positive")

    query_n, dim = read_header(args.query)
    gt_n, gt_k = read_header(args.static_gt)
    if gt_n < query_n:
        query_n = gt_n
    if gt_k < args.topk:
        raise SystemExit(f"static GT k={gt_k} is smaller than topk={args.topk}")

    max_insert = max(insert_counts) if insert_counts else 0
    max_delete = max(delete_counts) if delete_counts else 0
    if max_delete > args.base_n:
        raise SystemExit("delete count cannot exceed base-n")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    insert_path = out / "insert_vectors.bin"
    timepoints_path = out / "timepoints.csv"
    write_random_u8_vectors(insert_path, max_insert, dim, args.seed, args.chunk)
    write_timepoints(timepoints_path, timepoints, insert_counts, delete_counts)

    manifest = {
        "schema": "update_overlay_ivftensor_hash_v1",
        "dataset": args.dataset,
        "base_n": args.base_n,
        "query": str(args.query),
        "query_n": query_n,
        "dim": dim,
        "topk": args.topk,
        "gt_pool_k": min(args.gt_pool_k, gt_k),
        "static_gt": str(args.static_gt),
        "static_gt_shape": [gt_n, gt_k],
        "delta_mode": "random-u8",
        "seed": args.seed,
        "insert_vectors": str(insert_path),
        "insert_count_max": max_insert,
        "delete_count_max": max_delete,
        "delete_mode": "hash-ratio",
        "delete_source": "IVFTensor splitmix64(id) < active_delete_n / base_n",
        "timepoints_csv": str(timepoints_path),
        "semantics": {
            "snapshot": "static base ids [0, base_n)",
            "insert_ids": "[base_n, base_n + insert_count_max)",
            "gt": "runtime dynamic GT from static_gt pool, active random-u8 inserts, and tombstones",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"manifest={out / 'manifest.json'}")
    print(f"insert_vectors={insert_path}")
    print(f"timepoints={timepoints_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
