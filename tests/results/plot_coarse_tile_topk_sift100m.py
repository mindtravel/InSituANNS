#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def f(row, key, default=0.0):
    value = row.get(key, "")
    if value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def load_rows(path: Path):
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["tile_size"] = int(f(row, "tile_size"))
        row["batch_size"] = int(f(row, "batch_size"))
        row["n_probes"] = int(f(row, "n_probes"))
    return rows


def plot_metric(rows, out_dir: Path, metric: str, ylabel: str, filename: str):
    batches = sorted({r["batch_size"] for r in rows})
    nprobes = sorted({r["n_probes"] for r in rows})
    tiles = sorted({r["tile_size"] for r in rows})
    colors = plt.cm.viridis([i / max(1, len(tiles) - 1) for i in range(len(tiles))])
    color_by_tile = dict(zip(tiles, colors))

    fig, axes = plt.subplots(1, len(batches), figsize=(4.8 * len(batches), 3.6), squeeze=False)
    for ax, batch in zip(axes[0], batches):
        for tile in tiles:
            pts = [r for r in rows if r["batch_size"] == batch and r["tile_size"] == tile]
            pts.sort(key=lambda r: r["n_probes"])
            if not pts:
                continue
            ax.plot(
                [r["n_probes"] for r in pts],
                [f(r, metric) for r in pts],
                marker="o",
                linewidth=1.8,
                markersize=4.0,
                label=f"tile={tile}",
                color=color_by_tile[tile],
            )
        ax.set_title(f"batch={batch}")
        ax.set_xlabel("nprobe")
        ax.set_xticks(nprobes)
        ax.grid(True, alpha=0.25)
    axes[0][0].set_ylabel(ylabel)
    axes[0][-1].legend(frameon=False, loc="best")
    fig.tight_layout()
    png = out_dir / f"{filename}.png"
    pdf = out_dir / f"{filename}.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    print(f"wrote {png}")
    print(f"wrote {pdf}")


def main():
    ap = argparse.ArgumentParser(description="Plot SIFT100M coarse tile topK tuning results.")
    ap.add_argument("--input", default="tests/results/coarse_tile_topk_sift100m/coarse_tile_topk_sift100m_summary.csv")
    ap.add_argument("--out-dir", default="tests/results/figures")
    args = ap.parse_args()

    rows = load_rows(Path(args.input))
    if not rows:
        raise RuntimeError("empty input csv")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_metric(rows, out_dir, "coarse_topk_ms", "coarse topK ms / batch", "sift100m_coarse_tile_topk_ms")
    plot_metric(rows, out_dir, "coarse_search_ms", "coarse search ms / batch", "sift100m_coarse_tile_coarse_ms")
    plot_metric(rows, out_dir, "qps", "QPS", "sift100m_coarse_tile_qps")


if __name__ == "__main__":
    main()
