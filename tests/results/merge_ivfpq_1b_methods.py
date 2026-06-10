#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path

METHODS = ["auto", "overlap"]


def make_raw_patterns(nlist: int):
    return [
        re.compile(rf"^ivfpq_nlist{nlist}_([A-Za-z0-9_.-]+)_(\d{{8}}_\d{{6}})\.csv$"),
    ]


def match_raw(path_name: str, raw_patterns):
    for raw_re in raw_patterns:
        match = raw_re.match(path_name)
        if match:
            return match
    return None


def raw_method_and_run(match):
    return match.group(1), match.group(2)


def latest_raw(raw_dir: Path, method: str, raw_patterns):
    matches = []
    for path in raw_dir.glob("*.csv"):
        m = match_raw(path.name, raw_patterns)
        if not m:
            continue
        raw_method, run_id = raw_method_and_run(m)
        if raw_method == method:
            matches.append((run_id, path))
    return max(matches, default=(None, None))[1]


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def best_key(row):
    return (
        row.get("method", ""),
        int(to_float(row.get("batch_size"))),
        int(to_float(row.get("n_probes"))),
        int(to_float(row.get("topk"))),
    )


def better_row(new_row, old_row):
    if old_row is None:
        return True
    new_qps = to_float(new_row.get("qps"), -1.0)
    old_qps = to_float(old_row.get("qps"), -1.0)
    if new_qps != old_qps:
        return new_qps > old_qps
    new_ms = to_float(new_row.get("ivfpq_batch_total_ms"), float("inf"))
    old_ms = to_float(old_row.get("ivfpq_batch_total_ms"), float("inf"))
    return new_ms < old_ms


def read_rows(path: Path, method: str, raw_patterns):
    m = match_raw(path.name, raw_patterns)
    _, run_id = raw_method_and_run(m) if m else ("", "")
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row = dict(row)
            row["method"] = "ivfpq" if method == "default" else method
            row["raw_csv"] = str(path)
            row["run_id"] = run_id
            yield row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nlist", type=int, default=524288)
    ap.add_argument("--methods", default=",".join(METHODS))
    args = ap.parse_args()

    raw_patterns = make_raw_patterns(args.nlist)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    rows = []
    for method in methods:
        path = latest_raw(args.raw_dir, method, raw_patterns)
        if not path:
            print(f"[WARN] no raw csv for method={method} in {args.raw_dir}")
            continue
        print(f"[MERGE] {method}: {path}")
        rows.extend(read_rows(path, method, raw_patterns))
    if not rows:
        raise RuntimeError(f"no rows merged from {args.raw_dir}")

    cols = []
    for extra in ["method", "raw_csv", "run_id"]:
        if extra not in cols:
            cols.append(extra)
    for row in rows:
        for key in row.keys():
            if key not in cols:
                cols.append(key)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        args.out.unlink()
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OUT] {args.out}")


if __name__ == "__main__":
    main()
