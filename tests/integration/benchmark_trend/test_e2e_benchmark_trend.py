#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path


REQUIRED_COLUMNS = {
    "system",
    "dataset",
    "batch_size",
    "n_probes",
    "gpu_ms",
    "recall",
}


def parse_float(row: dict[str, str], key: str, context: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{context}: invalid {key}={row.get(key)!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{context}: non-finite {key}={value}")
    return value


def nondecreasing(values: list[float], tolerance: float) -> bool:
    return all(b + tolerance >= a for a, b in zip(values, values[1:]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate E2E benchmark trend sanity.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--recall-tolerance", type=float, default=1e-6)
    parser.add_argument("--latency-tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    with args.csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            print(f"[InSituANN benchmark_trend] empty CSV: {args.csv}", file=sys.stderr)
            return 1
        missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames))
        if missing:
            print(f"[InSituANN benchmark_trend] missing columns: {missing}", file=sys.stderr)
            return 1
        rows = list(reader)

    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["system"], row["dataset"], row["batch_size"])].append(row)

    errors: list[str] = []
    checked = 0
    for key, group_rows in sorted(groups.items()):
        group_rows.sort(key=lambda row: parse_float(row, "n_probes", str(key)))
        if len(group_rows) < 2:
            errors.append(f"{key}: need at least two nprobe points")
            continue

        nprobes = [parse_float(row, "n_probes", str(key)) for row in group_rows]
        recalls = [parse_float(row, "recall", str(key)) for row in group_rows]
        latencies = [parse_float(row, "gpu_ms", str(key)) for row in group_rows]

        if len(nprobes) != len(set(nprobes)):
            errors.append(f"{key}: duplicate nprobe values {nprobes}")
        if not nondecreasing(recalls, args.recall_tolerance):
            errors.append(f"{key}: recall should be nondecreasing with nprobe, got {recalls}")
        if not nondecreasing(latencies, args.latency_tolerance):
            errors.append(f"{key}: gpu_ms should be nondecreasing with nprobe, got {latencies}")
        checked += 1

    if errors:
        print("[InSituANN benchmark_trend] FAIL", file=sys.stderr)
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    print(f"[InSituANN benchmark_trend] PASS groups={checked} rows={len(rows)} csv={args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
