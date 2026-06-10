#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path

METHODS = ["numa_off", "numa_on", "numa_off_overlap", "numa_on_overlap"]


def make_raw_patterns(size: str, nlist: int):
    return [
        re.compile(rf"^ivfflat_nlist{nlist}_(numa_off|numa_on|numa_off_overlap|numa_on_overlap)_(\d{{8}}_\d{{6}})\.(csv|log)$"),
        re.compile(rf"^ivfflat_search_[A-Za-z0-9]+_{re.escape(size)}_nlist{nlist}_(numa_off|numa_on|numa_off_overlap|numa_on_overlap)_(\d{{8}}_\d{{6}})\.(csv|log)$"),
    ]


def match_raw(path_name: str, raw_patterns):
    for raw_re in raw_patterns:
        match = raw_re.match(path_name)
        if match:
            return match
    return None


def latest_raw(raw_dir: Path, method: str, raw_patterns):
    matches = []
    for path in raw_dir.glob("*.csv"):
        m = match_raw(path.name, raw_patterns)
        if m and m.group(1) == method:
            matches.append((m.group(2), path))
    return max(matches, default=(None, None))[1]


def read_rows(path: Path, method: str, raw_patterns):
    m = match_raw(path.name, raw_patterns)
    run_id = m.group(2) if m else ""
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row = dict(row)
            row["method"] = method
            row["raw_csv"] = str(path)
            row["run_id"] = run_id
            yield row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", default="1B")
    ap.add_argument("--nlist", type=int, default=524288)
    ap.add_argument("--methods", default=",".join(METHODS))
    args = ap.parse_args()

    raw_patterns = make_raw_patterns(args.size, args.nlist)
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
