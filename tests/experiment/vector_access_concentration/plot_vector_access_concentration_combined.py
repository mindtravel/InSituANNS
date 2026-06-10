#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot vector-weighted access concentration curves from the C++ "
            "vector_access_concentration CSV output."
        )
    )
    parser.add_argument("--ann-root", type=Path, default=None,
                        help="Repository root. Defaults to two levels above this script.")
    parser.add_argument("--dataset", type=str, default="SIFT100M-128-euclidean")
    parser.add_argument("--n-lists", type=str, default="128,1024,8192,65536,524288",
                        help="Comma-separated n_lists values.")
    parser.add_argument("--ratios", type=str, default="0.0078125,0.015625,0.03125",
                        help="Comma-separated refine ratios. One panel will be written for each ratio.")
    parser.add_argument("--font-scale", type=float, default=1.5,
                        help="Scale factor for all plot text. Use 1.0 for original size.")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Output directory root. Default: <ann-root>/results/vector_access_concentration")
    parser.add_argument("--from-csv", type=Path, required=True,
                        help="C++ vector-access CSV to plot.")
    return parser.parse_args()


def parse_csv_ints(text: str) -> list[int]:
    values = [x.strip() for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("Expected at least one integer value.")
    return [int(x) for x in values]


def parse_csv_floats(text: str) -> list[float]:
    values = [x.strip() for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("Expected at least one float value.")
    return [float(x) for x in values]


def build_curve_colors(num_lines: int):
    if num_lines <= 10:
        cmap = matplotlib.colormaps["tab10"]
        return [cmap(i) for i in range(num_lines)]
    if num_lines <= 20:
        cmap = matplotlib.colormaps["tab20"]
        return [cmap(i) for i in range(num_lines)]
    cmap = matplotlib.colormaps["hsv"]
    return [cmap(x) for x in np.linspace(0, 1, num_lines, endpoint=False)]


def load_rows(csv_path: Path):
    rows_by_key = defaultdict(list)
    datasets = set()
    ratios_seen = set()
    n_lists_seen = set()

    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "dataset", "n_lists", "ratio", "cluster_count", "access_count", "vector_access"
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"CSV missing columns: {sorted(missing)}")
        for row in reader:
            dataset = row["dataset"]
            n_lists = int(row["n_lists"])
            ratio = float(row["ratio"])
            datasets.add(dataset)
            ratios_seen.add(ratio)
            n_lists_seen.add(n_lists)
            rows_by_key[(ratio, n_lists)].append(row)

    if not rows_by_key:
        raise RuntimeError(f"CSV has no data rows: {csv_path}")
    return rows_by_key, datasets, ratios_seen, n_lists_seen


def plot_from_precomputed_csv(args: argparse.Namespace, csv_path: Path, results_root: Path) -> None:
    rows_by_key, datasets, ratios_seen, n_lists_seen = load_rows(csv_path)

    dataset_name = next(iter(datasets)) if len(datasets) == 1 else args.dataset
    requested_ratios = [r for r in parse_csv_floats(args.ratios) if r in ratios_seen]
    requested_n_lists = [n for n in parse_csv_ints(args.n_lists) if n in n_lists_seen]
    if not requested_ratios:
        requested_ratios = sorted(ratios_seen)
    if not requested_n_lists:
        requested_n_lists = sorted(n_lists_seen)

    output_dir = results_root / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = build_curve_colors(len(requested_n_lists))

    fig, axes = plt.subplots(
        1,
        len(requested_ratios),
        figsize=(8.4 * len(requested_ratios), 6.0),
        sharex=True,
        sharey=True,
    )
    if len(requested_ratios) == 1:
        axes = [axes]

    print(f"[INFO] plotting precomputed CSV: {csv_path}")
    print(f"[INFO] dataset={dataset_name}")
    print(f"[INFO] n_lists={requested_n_lists}")
    print(f"[INFO] ratios={requested_ratios}")
    print(f"[INFO] output_dir={output_dir}")

    for ax, requested_ratio in zip(axes, requested_ratios):
        used_any = False
        for color, n_lists in zip(colors, requested_n_lists):
            rows = rows_by_key.get((requested_ratio, n_lists), [])
            if not rows:
                continue

            cluster_counts = np.asarray([int(r["cluster_count"]) for r in rows], dtype=np.float64)
            access_counts = np.asarray([int(r["access_count"]) for r in rows], dtype=np.float64)
            vector_access = np.asarray([int(r["vector_access"]) for r in rows], dtype=np.float64)

            sort_idx = np.argsort(access_counts, kind="stable")[::-1]
            sorted_cluster_sizes = cluster_counts[sort_idx]
            sorted_vector_access = vector_access[sort_idx]

            total_vectors = float(sorted_cluster_sizes.sum())
            total_vector_access = float(sorted_vector_access.sum())
            if total_vectors <= 0 or total_vector_access <= 0:
                print(f"[WARN] Skipping empty curve: n_lists={n_lists}, ratio={requested_ratio}")
                continue

            x = np.cumsum(sorted_cluster_sizes) / total_vectors
            y = np.cumsum(sorted_vector_access) / total_vector_access
            ax.plot(x, y, label=f"n_lists = {n_lists}", linewidth=2.0, color=color, alpha=0.55)
            used_any = True
            print(
                f"[INFO] ratio={requested_ratio:.6g} n_lists={n_lists} "
                f"visited={int((access_counts > 0).sum())}"
            )

        ax.plot([0, 1], [0, 1], linestyle=(0, (10, 6)), linewidth=1.4, color="gray", alpha=0.8)
        ax.set_xlabel("top accessed vectors fraction")
        ax.set_ylabel("cumulative vector access fraction")
        ax.set_title(f"Refine Ratio = {requested_ratio:.6g}")
        ax.grid(True, alpha=0.3)
        if used_any:
            ax.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    ratio_tag = "_".join(f"{ratio:.6g}" for ratio in requested_ratios)
    output_name = f"vector_access_concentration_ratios{ratio_tag}_{dataset_name}.png"
    fig_path = output_dir / output_name
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    print(f"[INFO] wrote {fig_path}")


def main() -> None:
    args = parse_args()

    font_scale = args.font_scale
    plt.rcParams.update({
        "font.size": 11 * font_scale,
        "axes.labelsize": 12 * font_scale,
        "axes.titlesize": 13 * font_scale,
        "xtick.labelsize": 10 * font_scale,
        "ytick.labelsize": 10 * font_scale,
        "legend.fontsize": 10 * font_scale,
    })

    script_path = Path(__file__).resolve()
    ann_root = args.ann_root or script_path.parent.parent.parent
    results_root = args.results_dir or (ann_root / "results" / "vector_access_concentration")
    plot_from_precomputed_csv(args, args.from_csv, results_root)


if __name__ == "__main__":
    main()
