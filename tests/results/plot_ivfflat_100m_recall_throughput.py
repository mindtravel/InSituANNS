#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fval(row, name, default=0.0):
    try:
        value = row.get(name, "")
        return default if value == "" else float(value)
    except Exception:
        return default


def load_processed_csv(path: Path, dataset: str):
    rows = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            method = row.get("method", "")
            if not method:
                continue
            batch = int(fval(row, "batch_size"))
            gpu_ms = fval(row, "gpu_ms")
            qps = batch * 1000.0 / gpu_ms if gpu_ms > 0 else 0.0
            rows.append({
                "label": method,
                "dataset": dataset,
                "batch_size": batch,
                "nprobe": int(fval(row, "n_probes")),
                "recall": fval(row, "recall"),
                "qps": qps,
            })
    return rows


def load_target_csv(path: Path, label: str, method: str, system: str, dataset: str, nlist: int):
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            row_dataset = (row.get("dataset") or row.get("scale") or "").lower()
            if row_dataset != dataset.lower():
                continue
            if (row.get("method") or "") != method:
                continue
            if (row.get("system") or "") != system:
                continue
            if int(fval(row, "nlist")) != nlist:
                continue
            if int(fval(row, "topk")) != 10:
                continue
            qps = fval(row, "qps")
            recall = fval(row, "recall10")
            if recall <= 0 or qps <= 0:
                continue
            rows.append({
                "label": label,
                "dataset": dataset,
                "batch_size": int(fval(row, "batch_size")),
                "nprobe": int(fval(row, "nprobe")),
                "recall": recall,
                "qps": qps,
            })
    return rows


def plot(rows, out_dir: Path, dataset: str, batches, out_prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if r["batch_size"] in batches]
    batches = [b for b in batches if any(r["batch_size"] == b for r in rows)]
    if not batches:
        raise RuntimeError("no rows to plot for requested batches")

    preferred = ["numa_off", "numa_off_overlap", "numa_on", "numa_on_overlap", "target"]
    labels = [label for label in preferred if any(r["label"] == label for r in rows)]
    colors = {
        "numa_off": "#C4763B",
        "numa_off_overlap": "#8F4AA8",
        "numa_on": "#2E9D8C",
        "numa_on_overlap": "#D04F72",
        "target": "#4A6FA5",
    }
    markers = {"numa_off": "o", "numa_off_overlap": "D", "numa_on": "s", "numa_on_overlap": "P", "target": "^"}
    x_ranges = [(0.0, 1.0), (0.6, 1.0)]

    fig, axes = plt.subplots(2, len(batches), figsize=(5.0 * len(batches), 7.2), squeeze=False)
    for row_idx, (x_min, x_max) in enumerate(x_ranges):
        for col_idx, batch in enumerate(batches):
            ax = axes[row_idx][col_idx]
            visible_qps = []
            for label in labels:
                pts = [r for r in rows if r["batch_size"] == batch and r["label"] == label]
                pts.sort(key=lambda r: (r["recall"], r["nprobe"]))
                if not pts:
                    continue
                ax.plot([r["recall"] for r in pts], [r["qps"] for r in pts], marker=markers[label], linewidth=1.8, markersize=4.5, label=label, color=colors[label])
                visible_qps.extend(r["qps"] for r in pts if x_min <= r["recall"] <= x_max and r["qps"] > 0)
            ax.set_xlim(x_min, x_max)
            ax.set_yscale("log")
            if visible_qps:
                ymin = min(visible_qps)
                ymax = max(visible_qps)
                if ymin == ymax:
                    ymin *= 0.9
                    ymax *= 1.1
                else:
                    ymin *= 0.85
                    ymax *= 1.18
                ax.set_ylim(ymin, ymax)
            ax.grid(True, which="both", alpha=0.25)
            if row_idx == 0:
                ax.set_title(f"{dataset.upper()} batch={batch}")
            if col_idx == 0:
                ax.set_ylabel("QPS (log scale)")
            ax.set_xlabel("Recall@10")
    handles, legend_labels = [], []
    for ax in axes.ravel():
        h, l = ax.get_legend_handles_labels()
        for handle, label in zip(h, l):
            if label not in legend_labels:
                handles.append(handle)
                legend_labels.append(label)
    if handles:
        fig.legend(handles, legend_labels, frameon=False, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    stem = out_prefix
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    print(f"wrote {png}")
    print(f"wrote {pdf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--processed", required=True)
    ap.add_argument("--target", default="tests/results/target/fulltrain100m_latest_all_results.csv")
    ap.add_argument("--target-method", default="Exact-CPU")
    ap.add_argument("--target-system", default="ivftensor-v3-u8-touched-pipeline")
    ap.add_argument("--nlist", type=int, default=131072)
    ap.add_argument("--out-dir", default="tests/results/figures")
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--batches", default="8,32,256,2048")
    args = ap.parse_args()

    rows = load_processed_csv(Path(args.processed), args.dataset)
    target_rows = load_target_csv(Path(args.target), "target", args.target_method, args.target_system, args.dataset, args.nlist)
    if not target_rows:
        print(f"[WARN] no target rows matched dataset={args.dataset} method={args.target_method} system={args.target_system} nlist={args.nlist}")
    else:
        print(f"[TARGET] matched {len(target_rows)} rows for system={args.target_system}")
    rows += target_rows
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    out_prefix = args.out_prefix or f"{args.dataset}_ivfflat_target_recall_throughput"
    plot(rows, Path(args.out_dir), args.dataset, batches, out_prefix)


if __name__ == "__main__":
    main()
