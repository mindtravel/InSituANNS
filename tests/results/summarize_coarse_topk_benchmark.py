#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize coarse top-k benchmark CSV")
    parser.add_argument("csv", type=Path, help="CSV produced by test_coarse_topk_benchmark")
    parser.add_argument("--time-col", default="auto", help="Timing column: auto, ms_avg, ms, or another numeric column")
    parser.add_argument("--compact", action="store_true", help="Only print best algorithm per point")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional path for summarized best rows")
    return parser.parse_args()


def choose_time_col(fieldnames: list[str] | None, requested: str) -> str:
    if not fieldnames:
        raise SystemExit("empty CSV header")
    if requested != "auto":
        if requested not in fieldnames:
            raise SystemExit(f"time column not found: {requested}")
        return requested
    for candidate in ("ms_avg", "ms"):
        if candidate in fieldnames:
            return candidate
    raise SystemExit("cannot find timing column; expected ms_avg or ms")


def load_rows(path: Path, requested_time_col: str) -> tuple[list[dict[str, object]], str]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        time_col = choose_time_col(reader.fieldnames, requested_time_col)
        rows: list[dict[str, object]] = []
        for row in reader:
            if row.get("status") != "ok":
                continue
            row["batch_size"] = int(row["batch_size"])
            row["nlist"] = int(row["nlist"])
            row["nprobe"] = int(row["nprobe"])
            row[time_col] = float(row[time_col])
            rows.append(row)
    return rows, time_col


def main() -> None:
    args = parse_args()
    rows, time_col = load_rows(args.csv, args.time_col)
    by_point: dict[tuple[int, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_point[(int(row["batch_size"]), int(row["nprobe"]))].append(row)

    best_rows: list[dict[str, object]] = []
    print(f"file={args.csv} time_col={time_col} points={len(by_point)} rows={len(rows)}")
    print("best dispatch table:")
    for key in sorted(by_point):
        vals = sorted(by_point[key], key=lambda r: float(r[time_col]))
        best = vals[0]
        best_rows.append({
            "batch_size": best["batch_size"],
            "nlist": best["nlist"],
            "nprobe": best["nprobe"],
            "best_algo": best["algo"],
            "best_ms": best[time_col],
        })
        if args.compact:
            print(f"bs={key[0]:4d} nprobe={key[1]:4d} best={best['algo']:8s} {float(best[time_col]):.6f}ms")
        else:
            parts = []
            for value in vals:
                ratio = float(value[time_col]) / float(best[time_col])
                parts.append(f"{value['algo']}={float(value[time_col]):.6f}({ratio:.2f}x)")
            print(f"bs={key[0]:4d} nprobe={key[1]:4d} best={best['algo']:8s} {float(best[time_col]):.6f}ms  " + "  ".join(parts))

    counts: dict[str, int] = defaultdict(int)
    for row in best_rows:
        counts[str(row["best_algo"])] += 1
    print("\nfastest algo counts:")
    for algo in sorted(counts):
        print(f"{algo} {counts[algo]}")

    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["batch_size", "nlist", "nprobe", "best_algo", "best_ms"])
            writer.writeheader()
            writer.writerows(best_rows)
        print(f"\nwrote {args.out_csv}")


if __name__ == "__main__":
    main()
