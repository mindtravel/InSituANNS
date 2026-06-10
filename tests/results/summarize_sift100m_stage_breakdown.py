#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def latest_raw(raw_dir: Path, method: str) -> Path | None:
    matches = sorted(raw_dir.glob(f'ivfflat_sift100m_{method}_*.csv'))
    matches = [p for p in matches if p.stat().st_size > 0]
    return matches[-1] if matches else None


def read_rows(path: Path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def f(row, key, default=0.0):
    value = row.get(key, '')
    if value == '':
        return default
    return float(value)


def summarize(label: str, path: Path, batch_sizes, nprobes):
    rows = read_rows(path)
    wanted_bs = set(batch_sizes)
    wanted_np = set(nprobes) if nprobes else None
    print(f"\n== {label} ==")
    for bs in batch_sizes:
        print(f"-- batch_size={bs} --")
        print(
            "nprobe total_ms coarse_ms coarse_pct meta_ms meta_pct "
            "fine_ms fine_pct prep_ms prep_pct qps recall"
        )
        found = False
        for r in rows:
            row_bs = int(f(r, 'batch_size'))
            row_np = int(f(r, 'n_probes'))
            if row_bs != bs:
                continue
            if wanted_np is not None and row_np not in wanted_np:
                continue
            found = True
            gpu_ms = f(r, 'gpu_ms')
            qps = 1000.0 * row_bs / gpu_ms if gpu_ms > 0.0 else 0.0
            print(
                f"{row_np:>6} "
                f"{f(r, 'stage_total_ms'):>8.4f} "
                f"{f(r, 'coarse_search_ms'):>9.4f} {100.0 * f(r, 'coarse_search_pct'):>8.2f}% "
                f"{f(r, 'probe_metadata_ms'):>7.4f} {100.0 * f(r, 'probe_metadata_pct'):>8.2f}% "
                f"{f(r, 'cpu_fine_ms'):>7.4f} {100.0 * f(r, 'cpu_fine_pct'):>8.2f}% "
                f"{f(r, 'query_preprocess_ms'):>7.4f} {100.0 * f(r, 'query_preprocess_pct'):>8.2f}% "
                f"{qps:>8.1f} {f(r, 'recall'):.4f}"
            )
        if not found:
            print("(no rows)")


def parse_int_list(value: str):
    if not value:
        return []
    return [int(x) for x in value.split(',') if x]


def main():
    parser = argparse.ArgumentParser(description='Summarize SIFT100M IVF-Flat stage timing breakdown from metrics CSVs.')
    parser.add_argument('--raw-dir', default='tests/results/sift100m_ivfflat/raw_csv')
    parser.add_argument('--numa-off', default='')
    parser.add_argument('--numa-on', default='')
    parser.add_argument('--batches', default='8,32', help='Comma-separated batch sizes to print.')
    parser.add_argument('--nprobes', default='', help='Optional comma-separated nprobe filter. Empty means all rows.')
    args = parser.parse_args()

    batch_sizes = parse_int_list(args.batches)
    nprobes = parse_int_list(args.nprobes)

    raw_dir = Path(args.raw_dir)
    off_path = Path(args.numa_off) if args.numa_off else latest_raw(raw_dir, 'numa_off')
    on_path = Path(args.numa_on) if args.numa_on else latest_raw(raw_dir, 'numa_on')
    if off_path and off_path.exists():
        summarize('numa_off', off_path, batch_sizes, nprobes)
    else:
        print(f"[WARN] missing numa_off csv: {off_path}")
    if on_path and on_path.exists():
        summarize('numa_on', on_path, batch_sizes, nprobes)
    else:
        print(f"[WARN] missing numa_on csv: {on_path}")


if __name__ == '__main__':
    main()
