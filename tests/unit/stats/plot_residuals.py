#!/usr/bin/env python3
"""
绘制 KMeans 残差统计图（向量化加速版）

用法:
    python plot_residuals.py [residual_csv] [stats_csv]

默认读取:
    - kmeans_residuals_sift1m.csv  (每个向量的残差)
    - kmeans_stats_sift1m.csv      (统计汇总)
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，避免显示窗口
import matplotlib.pyplot as plt


def _load_residuals_numpy(residual_csv):
    """用 NumPy 直接加载 residuals.csv，比 pandas 快 5-10x"""
    data = np.loadtxt(residual_csv, delimiter=',', skiprows=1,
                      dtype=[('cluster_id', np.int32), ('residual', np.float32)])
    return data


def _load_stats_numpy(stats_csv):
    """用 NumPy 解析 stats.csv 中的聚类统计段"""
    with open(stats_csv, 'r') as f:
        lines = f.readlines()

    data_start = None
    for i, line in enumerate(lines):
        if line.strip().startswith('cluster_id,count,mean,variance,min,max'):
            data_start = i + 1
            break

    if data_start is None:
        raise ValueError(f"Cannot find cluster data header in {stats_csv}")

    records = []
    for line in lines[data_start:]:
        line = line.strip()
        if not line or line.startswith('bin_start'):
            break
        parts = line.split(',')
        if len(parts) >= 6:
            records.append((int(parts[0]), int(parts[1]), float(parts[2]),
                            float(parts[3]), float(parts[4]), float(parts[5])))

    dtype = [('cluster_id', np.int32), ('count', np.int64), ('mean', np.float64),
             ('variance', np.float64), ('min', np.float64), ('max', np.float64)]
    return np.array(records, dtype=dtype)


def plot_top10_residuals(residual_csv, stats_csv=None, output_path="residual_dist_top10.png"):
    """绘制前10个聚类的残差分布直方图（向量化版）"""

    data = _load_residuals_numpy(residual_csv)
    print(f"Loaded {len(data)} residual records from {residual_csv}")

    # 向量化：用 np.unique 找到所有 cluster_id，取前10个
    unique_cids = np.unique(data['cluster_id'])
    top10_clusters = unique_cids[:10]
    print(f"Plotting top 10 clusters: {top10_clusters}")

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for idx, cid in enumerate(top10_clusters):
        ax = axes[idx]
        # 向量化筛选：布尔掩码比 pandas 的 df[df['x']==y] 快得多
        mask = data['cluster_id'] == cid
        cluster_data = data['residual'][mask]

        n_bins = min(50, max(10, len(cluster_data) // 10))
        ax.hist(cluster_data, bins=n_bins, color=colors[idx], alpha=0.7, edgecolor='black')

        # 向量化统计
        mean_val = cluster_data.mean()
        var_val = cluster_data.var(ddof=0)
        count = len(cluster_data)

        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'mean={mean_val:.2f}')
        ax.set_title(f'Cluster {cid}\nn={count}, mean={mean_val:.2f}, var={var_val:.2f}', fontsize=10)
        ax.set_xlabel('Residual (L2 squared)', fontsize=9)
        ax.set_ylabel('Count', fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Residual Distribution of Top 10 Clusters (SIFT1M)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved plot to {output_path}")
    plt.close()


def plot_residual_comparison(stats_csv, output_path="residual_comparison.png"):
    """从 stats_csv 读取每个聚类的统计量，绘制均值+方差+大小对比图（向量化版）"""

    stats = _load_stats_numpy(stats_csv)
    print(f"Loaded {len(stats)} cluster stats from {stats_csv}")

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10))

    # 向量化绘图：直接用数组，无需 pandas Series
    ax1.bar(stats['cluster_id'], stats['mean'], color='steelblue', alpha=0.7)
    ax1.set_ylabel('Mean Residual')
    ax1.set_title('Mean Residual per Cluster')
    ax1.grid(True, alpha=0.3)

    ax2.bar(stats['cluster_id'], stats['variance'], color='coral', alpha=0.7)
    ax2.set_ylabel('Variance')
    ax2.set_title('Residual Variance per Cluster')
    ax2.grid(True, alpha=0.3)

    ax3.bar(stats['cluster_id'], stats['count'], color='seagreen', alpha=0.7)
    ax3.set_ylabel('Vector Count')
    ax3.set_xlabel('Cluster ID')
    ax3.set_title('Cluster Size')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved comparison plot to {output_path}")
    plt.close()


def plot_global_histogram(residual_csv, output_path="residual_global_hist.png"):
    """绘制全局残差分布直方图（向量化版）"""

    data = _load_residuals_numpy(residual_csv)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(data['residual'], bins=100, color='purple', alpha=0.6, edgecolor='black')
    ax.axvline(data['residual'].mean(), color='red', linestyle='--', linewidth=2,
               label=f'global mean={data["residual"].mean():.2f}')
    ax.set_xlabel('Residual (L2 squared)')
    ax.set_ylabel('Count')
    ax.set_title('Global Residual Distribution (All Clusters)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved global histogram to {output_path}")
    plt.close()


def plot_cluster_size_distribution(stats_csv, output_path="cluster_size_dist.png"):
    """绘制聚类数量分布图（向量化版）"""

    stats = _load_stats_numpy(stats_csv)
    counts = stats['count']
    print(f"Loaded {len(counts)} cluster sizes from {stats_csv}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：聚类大小直方图
    ax1 = axes[0]
    n_bins = min(50, max(10, len(counts) // 5))
    ax1.hist(counts, bins=n_bins, color='teal', alpha=0.7, edgecolor='black')
    ax1.axvline(counts.mean(), color='red', linestyle='--', linewidth=2,
                label=f'mean={counts.mean():.1f}')
    ax1.axvline(np.median(counts), color='orange', linestyle='--', linewidth=2,
                label=f'median={np.median(counts):.1f}')
    ax1.set_xlabel('Cluster Size (Number of Vectors)')
    ax1.set_ylabel('Number of Clusters')
    ax1.set_title('Cluster Size Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 右图：聚类大小排序图（从大到小）
    ax2 = axes[1]
    sorted_counts = np.sort(counts)[::-1]
    ax2.bar(np.arange(len(sorted_counts)), sorted_counts, color='coral', alpha=0.7)
    ax2.set_xlabel('Cluster Rank')
    ax2.set_ylabel('Cluster Size')
    ax2.set_title('Cluster Size (Sorted Descending)')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved cluster size distribution to {output_path}")
    plt.close()


if __name__ == "__main__":
    default_dir = "tests/unit/stats/output"
    residual_csv = sys.argv[1] if len(sys.argv) > 1 else (default_dir + "/kmeans_residuals_sift1m.csv")
    stats_csv = sys.argv[2] if len(sys.argv) > 2 else (default_dir + "/kmeans_stats_sift1m.csv")

    print("=" * 50)
    print("KMeans Residual Distribution Plotter (Vectorized)")
    print("=" * 50)

    out_dir = os.path.dirname(os.path.abspath(stats_csv))
    os.makedirs(out_dir, exist_ok=True)
    plot_top10_residuals(residual_csv, stats_csv, out_dir + "/residual_dist_top10.png")
    plot_residual_comparison(stats_csv, out_dir + "/residual_comparison.png")
    plot_global_histogram(residual_csv, out_dir + "/residual_global_hist.png")
    plot_cluster_size_distribution(stats_csv, out_dir + "/cluster_size_dist.png")

    print("\nAll plots generated!")
