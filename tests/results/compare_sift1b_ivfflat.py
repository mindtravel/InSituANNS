#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def f(row, key, default=0.0):
    value = row.get(key, "")
    if value == "" or value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def parse_ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


def read_ours(spec):
    label, path_text = spec.split("=", 1)
    path = Path(path_text)
    rows = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            bs = int(f(row, "batch_size"))
            nprobe = int(f(row, "n_probes"))
            gpu_ms = f(row, "gpu_ms")
            qps = bs * 1000.0 / gpu_ms if gpu_ms > 0 else 0.0
            rows.append({
                "source": label,
                "batch_size": bs,
                "nprobe": nprobe,
                "qps": qps,
                "total_ms": gpu_ms,
                "recall10": f(row, "recall"),
                "coarse_ms": f(row, "coarse_search_ms"),
                "fine_ms": f(row, "cpu_fine_ms"),
                "fine_scan_ms": f(row, "cpu_fine_scan_ms"),
                "fine_merge_ms": f(row, "cpu_fine_merge_ms"),
                "fine_runner_ms": f(row, "cpu_fine_runner_ms"),
                "fine_id_map_ms": f(row, "cpu_fine_id_map_ms"),
                "fine_scratch_clear_ms": f(row, "cpu_fine_scratch_clear_ms"),
                "fine_task_build_ms": f(row, "cpu_fine_task_build_ms"),
                "stage_total_ms": f(row, "stage_total_ms"),
            })
    return rows


def read_target(path, dataset):
    out = {}
    with Path(path).open(newline="") as fh:
        for row in csv.DictReader(fh):
            row_dataset = (row.get("dataset") or row.get("scale") or "").lower()
            if row_dataset != dataset.lower():
                continue
            bs = int(f(row, "batch_size"))
            nprobe = int(f(row, "nprobe"))
            qps = f(row, "qps_best") or f(row, "qps")
            total_ms = f(row, "total_ms_best") or (1000.0 * bs / qps if qps > 0 else 0.0)
            coarse_ms = f(row, "coarse_ms") or f(row, "coarse_ms_at_best")
            fine_ms = f(row, "fine_ms") or f(row, "fine_search_ms_at_best")
            out[(bs, nprobe)] = {
                "target_qps": qps,
                "target_total_ms": total_ms,
                "target_recall10": f(row, "recall10"),
                "target_coarse_ms": coarse_ms,
                "target_fine_ms": fine_ms,
            }
    return out


def main():
    ap = argparse.ArgumentParser(description="Compare InSituANN SIFT1B IVF-Flat results against target summary CSV.")
    ap.add_argument("--ours", action="append", required=True, help="label=csv_path, can be repeated")
    ap.add_argument("--target", default="tests/results/target/exact_cpu_pipeline_big3_fullsweep_repeat3_20260518_best_summary.csv")
    ap.add_argument("--target-dataset", default="SIFT1B")
    ap.add_argument("--out", default="tests/results/sift1b_ivfflat/sift1b_ivfflat_vs_target.csv")
    ap.add_argument("--batches", default="8,32,256,2048")
    ap.add_argument("--nprobes", default="")
    args = ap.parse_args()

    batches = set(parse_ints(args.batches)) if args.batches else None
    nprobes = set(parse_ints(args.nprobes)) if args.nprobes else None
    target = read_target(args.target, args.target_dataset)

    rows = []
    for spec in args.ours:
        for row in read_ours(spec):
            key = (row["batch_size"], row["nprobe"])
            if batches and key[0] not in batches:
                continue
            if nprobes and key[1] not in nprobes:
                continue
            tgt = target.get(key, {})
            target_qps = tgt.get("target_qps", 0.0)
            target_fine = tgt.get("target_fine_ms", 0.0)
            merged = dict(row)
            merged.update(tgt)
            merged["qps_over_target"] = row["qps"] / target_qps if target_qps > 0 else 0.0
            merged["target_over_qps"] = target_qps / row["qps"] if row["qps"] > 0 else 0.0
            merged["recall10_delta"] = row["recall10"] - tgt.get("target_recall10", 0.0)
            merged["fine_over_target"] = row["fine_ms"] / target_fine if target_fine > 0 else 0.0
            rows.append(merged)

    rows.sort(key=lambda r: (r["source"], r["batch_size"], r["nprobe"]))
    columns = [
        "source", "batch_size", "nprobe",
        "qps", "target_qps", "qps_over_target", "target_over_qps",
        "recall10", "target_recall10", "recall10_delta",
        "total_ms", "target_total_ms",
        "coarse_ms", "target_coarse_ms",
        "fine_ms", "target_fine_ms", "fine_over_target",
        "fine_scan_ms", "fine_merge_ms", "fine_runner_ms", "fine_id_map_ms",
        "fine_scratch_clear_ms", "fine_task_build_ms", "stage_total_ms",
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})

    print(f"[CSV] {out_path}")
    for source in sorted({r["source"] for r in rows}):
        src_rows = [r for r in rows if r["source"] == source and r.get("target_qps", 0) > 0]
        if not src_rows:
            print(f"[WARN] no comparable rows for {source}")
            continue
        avg_ratio = sum(r["qps_over_target"] for r in src_rows) / len(src_rows)
        weak = sorted(src_rows, key=lambda r: r["qps_over_target"])[:8]
        print(f"\n== {source} == comparable={len(src_rows)} avg_qps_over_target={avg_ratio:.4f}")
        print("weakest: bs nprobe qps target ratio target/ours recall_delta fine_ms target_fine fine_ratio")
        for r in weak:
            print(
                f"{int(r['batch_size']):>4} {int(r['nprobe']):>6} "
                f"{r['qps']:>9.1f} {r.get('target_qps', 0.0):>9.1f} "
                f"{r['qps_over_target']:>6.3f} {r['target_over_qps']:>8.3f} "
                f"{r['recall10_delta']:>+8.4f} "
                f"{r['fine_ms']:>8.3f} {r.get('target_fine_ms', 0.0):>10.3f} {r['fine_over_target']:>8.3f}"
            )


if __name__ == "__main__":
    main()
