#!/usr/bin/env python3
"""Build an offline insert/delete workload and per-timepoint GT files.

This follows the update semantics used by IVFTensor's update_real_runner:
- the main index is an immutable static snapshot;
- inserts live in a delta overlay with ids starting at base_n;
- deletes are tombstones over static ids;
- update-aware GT filters deleted ids and adds query-copy inserted ids.

The script does not recompute exact NN over the full base.  It relies on a
static top-K' GT file (typically K'=100) and produces top-k timepoint GT files.
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
from pathlib import Path
from typing import Iterable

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


def detect_vector_format(path: Path, explicit: str) -> str:
    if explicit != "auto":
        return explicit
    n, d = read_header(path)
    payload = path.stat().st_size - 8
    if payload == n * d:
        return "u8bin"
    if payload == n * d * 4:
        return "fbin"
    raise RuntimeError(f"cannot infer vector format for {path}: n={n} d={d} payload={payload}")


def mmap_vectors(path: Path, fmt: str) -> tuple[np.memmap, int, int]:
    n, d = read_header(path)
    if fmt == "u8bin":
        arr = np.memmap(path, dtype=np.uint8, mode="r", offset=8, shape=(n, d))
    elif fmt == "fbin":
        arr = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, d))
    else:
        raise ValueError(fmt)
    return arr, n, d


def read_gt(path: Path) -> np.ndarray:
    n, k = read_header(path)
    return np.memmap(path, dtype=np.int32, mode="r", offset=8, shape=(n, k))


def write_ibin(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(arr, dtype=np.int32)
    with path.open("wb") as f:
        f.write(struct.pack("ii", arr.shape[0], arr.shape[1]))
        arr.tofile(f)


def write_insert_vectors(path: Path, query: np.memmap, fmt: str, insert_n: int, visible_n: int, chunk: int) -> None:
    n_query, dim = query.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.uint8 if fmt == "u8bin" else np.float32
    with path.open("wb") as f:
        f.write(struct.pack("ii", insert_n, dim))
        done = 0
        while done < insert_n:
            cnt = min(chunk, insert_n - done)
            rows = np.empty((cnt, dim), dtype=dtype)
            for j in range(cnt):
                rid = done + j
                q = query[rid % n_query]
                if rid < visible_n:
                    rows[j] = q
                else:
                    # Background inserts are deliberately far and are not added to GT.
                    if fmt == "u8bin":
                        rows[j] = np.asarray(255 - q, dtype=np.uint8)
                    else:
                        rows[j] = np.asarray(-q, dtype=np.float32)
            rows.tofile(f)
            done += cnt


def unique_gt_delete_order(gt: np.ndarray, max_delete: int) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    # Spread tombstones across queries: delete rank-0 for many queries before
    # deleting rank-1, instead of wiping out one query's whole GT prefix.
    for rank in range(gt.shape[1]):
        for q in range(gt.shape[0]):
            v = int(gt[q, rank])
            if v < 0 or v in seen:
                continue
            seen.add(v)
            out.append(v)
            if len(out) >= max_delete:
                return out
    return out


def build_timepoint_gt(
    static_gt: np.ndarray,
    topk: int,
    base_n: int,
    active_insert_n: int,
    visible_insert_n: int,
    deleted_ids: set[int],
) -> np.ndarray:
    n_query = static_gt.shape[0]
    out = np.full((n_query, topk), -1, dtype=np.int32)
    for q in range(n_query):
        row: list[int] = []
        # Query-copy insert: at most one exact-near inserted id per query.
        if q < active_insert_n and q < visible_insert_n:
            row.append(base_n + q)
        for x in static_gt[q]:
            v = int(x)
            if v < 0 or v in deleted_ids or v in row:
                continue
            row.append(v)
            if len(row) >= topk:
                break
        out[q, :len(row[:topk])] = row[:topk]
    return out


def write_events(path: Path, rows: Iterable[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="spacev1b")
    ap.add_argument("--base-n", type=int, required=True)
    ap.add_argument("--query", type=Path, required=True)
    ap.add_argument("--static-gt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--vector-format", choices=["auto", "u8bin", "fbin"], default="auto")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--timepoints", default="0,1,2,3")
    ap.add_argument("--insert-counts", default="0,10000,50000,100000")
    ap.add_argument("--delete-counts", default="0,10000,50000,100000")
    ap.add_argument("--chunk", type=int, default=100000)
    args = ap.parse_args()

    timepoints = parse_i64_list(args.timepoints)
    insert_counts = parse_i64_list(args.insert_counts)
    delete_counts = parse_i64_list(args.delete_counts)
    if not (len(timepoints) == len(insert_counts) == len(delete_counts)):
        raise SystemExit("timepoints, insert-counts, and delete-counts must have the same length")
    if args.topk <= 0:
        raise SystemExit("topk must be positive")

    fmt = detect_vector_format(args.query, args.vector_format)
    query, nq, dim = mmap_vectors(args.query, fmt)
    static_gt = read_gt(args.static_gt)
    if static_gt.shape[0] < nq:
        nq = static_gt.shape[0]
        query = query[:nq]
    if static_gt.shape[1] < args.topk:
        raise SystemExit(f"static GT k={static_gt.shape[1]} is smaller than requested topk={args.topk}")

    max_insert = max(insert_counts) if insert_counts else 0
    max_delete = max(delete_counts) if delete_counts else 0
    visible_insert_n = min(max_insert, nq)
    delete_order = unique_gt_delete_order(static_gt[:nq], max_delete)
    if len(delete_order) < max_delete:
        print(f"[WARN] only found {len(delete_order)} unique delete ids from static GT, requested {max_delete}")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    insert_path = out / ("insert_vectors.bin" if fmt == "u8bin" else "insert_vectors.fbin")
    write_insert_vectors(insert_path, query, fmt, max_insert, visible_insert_n, args.chunk)

    insert_rows = []
    for t, active_insert_n in zip(timepoints, insert_counts):
        for r in range(active_insert_n):
            insert_rows.append({
                "timepoint": t,
                "op": "insert",
                "id": args.base_n + r,
                "vector_row": r,
                "visible_in_gt": 1 if r < visible_insert_n else 0,
            })
    write_events(out / "insert_events.csv", insert_rows,
                 ["timepoint", "op", "id", "vector_row", "visible_in_gt"])

    delete_rows = []
    for t, active_delete_n in zip(timepoints, delete_counts):
        for r, vid in enumerate(delete_order[:active_delete_n]):
            delete_rows.append({"timepoint": t, "op": "delete", "id": vid, "delete_order": r})
    write_events(out / "delete_events.csv", delete_rows,
                 ["timepoint", "op", "id", "delete_order"])

    tp_rows = []
    gt_dir = out / "gt"
    for idx, (t, ins_n, del_n) in enumerate(zip(timepoints, insert_counts, delete_counts)):
        deleted = set(delete_order[:del_n])
        gt = build_timepoint_gt(static_gt[:nq], args.topk, args.base_n, ins_n, visible_insert_n, deleted)
        gt_path = gt_dir / f"gt_t{idx:04d}.ibin"
        write_ibin(gt_path, gt)
        tp_rows.append({
            "timepoint_index": idx,
            "timepoint": t,
            "active_insert_n": ins_n,
            "active_delete_n": del_n,
            "gt_path": str(gt_path),
        })
    write_events(out / "timepoints.csv", tp_rows,
                 ["timepoint_index", "timepoint", "active_insert_n", "active_delete_n", "gt_path"])

    manifest = {
        "dataset": args.dataset,
        "base_n": args.base_n,
        "query": str(args.query),
        "query_n": nq,
        "dim": dim,
        "vector_format": fmt,
        "static_gt": str(args.static_gt),
        "static_gt_shape": [int(static_gt.shape[0]), int(static_gt.shape[1])],
        "topk": args.topk,
        "insert_vectors": str(insert_path),
        "insert_count_max": max_insert,
        "visible_query_copy_insert_count": visible_insert_n,
        "delete_count_max": max_delete,
        "delete_source": "unique ids from static GT prefix order",
        "timepoints_csv": str(out / "timepoints.csv"),
        "insert_events_csv": str(out / "insert_events.csv"),
        "delete_events_csv": str(out / "delete_events.csv"),
        "gt_dir": str(gt_dir),
        "semantics": {
            "snapshot": "static base ids [0, base_n)",
            "insert_ids": "[base_n, base_n + insert_count_max)",
            "insert_gt": "query-copy: at most one inserted id per query is prepended to GT when active",
            "delete_gt": "deleted static ids are filtered from static GT and backfilled from static GT depth",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"manifest={out / 'manifest.json'}")
    print(f"insert_vectors={insert_path}")
    print(f"timepoints={out / 'timepoints.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
