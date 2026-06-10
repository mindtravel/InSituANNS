#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def load_target(path: Path, method: str, label: str, nlist: int):
    best = {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row.get("method") != method:
                continue
            if (row.get("dataset") or "").lower() != "sift100m":
                continue
            if int(f(row, "nlist")) != nlist:
                continue
            topk_value = row.get("topk", "")
            if topk_value not in ("", None) and int(f(row, "topk")) != 10:
                continue
            bs = int(f(row, "batch_size"))
            nprobe = int(f(row, "nprobe"))
            qps = f(row, "qps")
            recall = f(row, "recall10")
            if qps <= 0 or recall <= 0:
                continue
            key = (bs, nprobe)
            old = best.get(key)
            if old is None or qps > old["qps"]:
                best[key] = {
                    "label": label,
                    "batch_size": bs,
                    "param": nprobe,
                    "recall": recall,
                    "qps": qps,
                }
    return list(best.values())


def load_hnsw(path: Path, label: str):
    rows = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("dataset") or "").upper() != "SIFT":
                continue
            scale = (row.get("scale") or "").upper()
            if scale != "100M":
                continue
            bs = int(f(row, "batch_size"))
            ef = int(f(row, "ef_search"))
            qps = f(row, "qps")
            recall = f(row, "recall_at_k")
            if qps <= 0 or recall <= 0:
                continue
            rows.append({
                "label": label,
                "batch_size": bs,
                "param": ef,
                "recall": recall,
                "qps": qps,
            })
    return rows


def plot(rows, out_dir: Path, batches, out_prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if r["batch_size"] in batches]
    batches = [b for b in batches if any(r["batch_size"] == b for r in rows)]
    if not batches:
        raise RuntimeError("no rows to plot")

    labels = ["Ours Exact", "Ours PQ-GPU", "Faiss-HNSW"]
    colors = {"Ours Exact": "#4A6FA5", "Ours PQ-GPU": "#2E9D8C", "Faiss-HNSW": "#C4763B"}
    markers = {"Ours Exact": "^", "Ours PQ-GPU": "s", "Faiss-HNSW": "o"}

    fig, axes = plt.subplots(1, len(batches), figsize=(4.8 * len(batches), 3.6), squeeze=False)
    for ax, bs in zip(axes[0], batches):
        for label in labels:
            pts = [r for r in rows if r["batch_size"] == bs and r["label"] == label]
            pts.sort(key=lambda r: (r["recall"], r["param"]))
            if not pts:
                continue
            ax.plot(
                [r["recall"] for r in pts],
                [r["qps"] for r in pts],
                marker=markers[label],
                linewidth=1.7,
                markersize=4.2,
                label=label,
                color=colors[label],
            )
        ax.set_title(f"SIFT100M batch={bs}")
        ax.set_xlabel("Recall@10")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
    axes[0][0].set_ylabel("QPS (log scale)")
    axes[0][-1].legend(frameon=False, loc="best")
    fig.tight_layout()
    png = out_dir / f"{out_prefix}.png"
    pdf = out_dir / f"{out_prefix}.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    print(f"[FIG] {png}")
    print(f"[FIG] {pdf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tests/results/target/fulltrain100m_latest_all_results.csv")
    ap.add_argument("--hnsw", default="bishe/01_experiments/raw_results/faiss_hnsw/faiss_hnsw_100m_latest.csv")
    ap.add_argument("--nlist", type=int, default=131072)
    ap.add_argument("--batches", default="8,256")
    ap.add_argument("--out-dir", default="tests/results/figures")
    ap.add_argument("--out-prefix", default="sift100m_ours_exact_pqgpu_hnsw_common_batches")
    args = ap.parse_args()

    rows = []
    rows += load_target(Path(args.target), "Exact-CPU", "Ours Exact", args.nlist)
    rows += load_target(Path(args.target), "PQ-GPU", "Ours PQ-GPU", args.nlist)
    rows += load_hnsw(Path(args.hnsw), "Faiss-HNSW")
    plot(rows, Path(args.out_dir), parse_ints(args.batches), args.out_prefix)


if __name__ == "__main__":
    main()
