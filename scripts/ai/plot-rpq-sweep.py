#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK TC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def load_rows(path: Path):
    rows = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({
                    "nprobe": int(float(r["n_probes"])),
                    "batch_size": int(float(r.get("batch_size", 0))),
                    "thread_k": int(float(r["rpq_thread_k"])),
                    "local_k": int(float(r["rpq_local_k"])),
                    "global_k": int(float(r["rpq_global_k"])),
                    "latency_ms": float(r["gpu_ms"]),
                    "qps": float(r.get("qps", 0.0)),
                    "recall": float(r["recall"]),
                    "recall_at_1": float(r["recall_at_1"]),
                    "recall_at_5": float(r["recall_at_5"]),
                })
            except (KeyError, ValueError):
                continue
    return rows


def filter_rows(rows):
    return [r for r in rows if r["batch_size"] == 256]


def pareto_front(rows):
    front = []
    for i, r in enumerate(rows):
        dominated = False
        for j, s in enumerate(rows):
            if i == j:
                continue
            if (
                s["recall"] >= r["recall"]
                and s["latency_ms"] <= r["latency_ms"]
                and (s["recall"] > r["recall"] or s["latency_ms"] < r["latency_ms"])
            ):
                dominated = True
                break
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda x: (x["latency_ms"], x["recall"]))


def best_by_threshold(rows, thresholds):
    best = []
    for th in thresholds:
        candidates = [r for r in rows if r["recall"] >= th]
        if candidates:
            row = min(candidates, key=lambda x: x["latency_ms"])
            best.append((th, row))
    return best


def label(row):
    return (
        f"np={row['nprobe']}\n"
        f"tk={row['thread_k']}, lk={row['local_k']}, gk={row['global_k']}"
    )


def y_limits(rows):
    y_min = min(r["recall"] for r in rows)
    y_max = max(r["recall"] for r in rows)
    lower = max(0.0, y_min - 0.03)
    upper = min(1.005, max(1.005, y_max + 0.02))
    return lower, upper


def infer_title(csv_path: Path):
    stem = csv_path.stem
    prefix = "ivfflat_search_"
    suffix = "_metrics"
    if stem.startswith(prefix):
        stem = stem[len(prefix):]
    if stem.endswith(suffix):
        stem = stem[:-len(suffix)]
    parts = stem.split("_")
    if len(parts) >= 3 and parts[1] == "pq":
        return f"{parts[0].upper()}{parts[2].upper()} Residual PQ GPU 参数扫描"
    return f"{csv_path.stem} Residual PQ GPU 参数扫描"


def infer_out_path(csv_path: Path):
    stem = csv_path.stem
    prefix = "ivfflat_search_"
    suffix = "_metrics"
    if stem.startswith(prefix):
        stem = stem[len(prefix):]
    if stem.endswith(suffix):
        stem = stem[:-len(suffix)]
    parts = stem.split("_")
    if len(parts) >= 3 and parts[1] == "pq":
        return Path(f"bishe/01_experiments/figures/rpq_sweep/{parts[0].lower()}{parts[2].lower()}_rpq_recall_latency.png")
    return Path(f"bishe/01_experiments/figures/rpq_sweep/{csv_path.stem}.png")


def plot_one(csv_path: Path, out: Path, title: str):
    rows = filter_rows(load_rows(csv_path))
    if not rows:
        print(f"[insituann:rpq_sweep_plot:skip] csv={csv_path} reason=no_valid_rows")
        return

    front = pareto_front(rows)
    thresholds = [0.95, 0.97, 0.985, 0.99, 0.995]
    threshold_best = best_by_threshold(rows, thresholds)
    y_min, y_max = y_limits(rows)

    out.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        (8, 16): "#6b7280",
        (8, 32): "#2563eb",
        (16, 16): "#d97706",
        (16, 32): "#dc2626",
    }
    markers = {128: "o", 256: "s", 512: "^"}

    fig, (ax_all, ax_front) = plt.subplots(
        1, 2, figsize=(10.2, 4.4), dpi=170, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    for row in rows:
        key = (row["thread_k"], row["local_k"])
        ax_all.scatter(
            row["latency_ms"],
            row["recall"],
            s=42,
            marker=markers.get(row["global_k"], "o"),
            color=colors.get(key, "#111827"),
            alpha=0.78,
        )

    ax_all.plot(
        [r["latency_ms"] for r in front],
        [r["recall"] for r in front],
        color="#111827",
        linewidth=1.1,
        alpha=0.7,
    )
    ax_all.scatter(
        [r["latency_ms"] for r in front],
        [r["recall"] for r in front],
        s=86,
        facecolors="none",
        edgecolors="#111827",
        linewidths=1.1,
    )
    ax_all.set_title("全部扫描点", fontsize=11)
    ax_all.set_xlabel("平均 batch 延迟（ms）")
    ax_all.set_ylabel("Recall@10")
    ax_all.grid(True, linewidth=0.45, alpha=0.35)
    ax_all.set_ylim(y_min, y_max)
    ax_all.set_xlim(left=0)

    ax_front.plot(
        [r["latency_ms"] for r in front],
        [r["recall"] for r in front],
        color="#111827",
        linewidth=1.1,
    )
    ax_front.scatter(
        [r["latency_ms"] for r in front],
        [r["recall"] for r in front],
        s=42,
        color="#2563eb",
    )
    target_thresholds = {0.95, 0.985, 0.995}
    annotated_rows = []
    for th, row in threshold_best:
        if th in target_thresholds and row not in annotated_rows:
            annotated_rows.append(row)
    if front[0] not in annotated_rows:
        annotated_rows.insert(0, front[0])
    for i, row in enumerate(annotated_rows):
        dy = -22 if row["recall"] > 0.99 else 7
        ax_front.annotate(
            label(row),
            (row["latency_ms"], row["recall"]),
            xytext=(6, dy),
            textcoords="offset points",
            fontsize=7,
        )
    ax_front.set_title("Pareto 前沿", fontsize=11)
    ax_front.set_xlabel("平均 batch 延迟（ms）")
    ax_front.grid(True, linewidth=0.45, alpha=0.35)
    ax_front.set_ylim(y_min, y_max + 0.01)
    ax_front.set_xlim(left=0, right=max(r["latency_ms"] for r in front) * 1.12)

    color_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=6, label=f"tk={tk}, lk={lk}")
        for (tk, lk), c in colors.items()
    ]
    marker_handles = [
        plt.Line2D([0], [0], marker=m, color="#374151", linestyle="None", markersize=6, label=f"gk={gk}")
        for gk, m in markers.items()
    ]
    fig.legend(
        handles=color_handles + marker_handles,
        loc="lower center",
        ncol=7,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)

    print(f"[insituann:rpq_sweep_plot:output] png={out} pdf={out.with_suffix('.pdf')}")
    for th, row in threshold_best:
        print(
            "[insituann:rpq_sweep_plot:best]"
            f" threshold={th:.3f}"
            f" latency_ms={row['latency_ms']:.4f}"
            f" recall={row['recall']:.4f}"
            f" nprobe={row['nprobe']}"
            f" thread_k={row['thread_k']}"
            f" local_k={row['local_k']}"
            f" global_k={row['global_k']}"
        )


def main():
    ap = argparse.ArgumentParser(description="Plot Residual PQ GPU parameter sweep.")
    ap.add_argument("--csv", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    if args.csv:
        csv_path = Path(args.csv)
        out = Path(args.out) if args.out else infer_out_path(csv_path)
        title = args.title if args.title else infer_title(csv_path)
        plot_one(csv_path, out, title)
        return

    csv_paths = sorted(Path(".").glob("ivfpq_search_*_pq_*_metrics.csv"))
    if not csv_paths:
        raise SystemExit("no ivfpq_search_*_pq_*_metrics.csv found")
    for csv_path in csv_paths:
        plot_one(csv_path, infer_out_path(csv_path), infer_title(csv_path))


if __name__ == "__main__":
    raise SystemExit(main())
