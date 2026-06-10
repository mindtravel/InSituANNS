#!/usr/bin/env python3
"""
批量分析所有聚类的方向显著性，并生成可视化报告

用法:
    python analyze_cluster_directions.py <residuals_vec.bin> [output_dir]

输出:
    - cluster_direction_report.csv  (所有聚类的方向分析结果)
    - direction_significance.png    (显著性散点图)
    - top_directional_clusters.png  (最显著聚类的残差分布)
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_vector_residuals(filepath):
    """加载向量残差二进制文件"""
    with open(filepath, 'rb') as f:
        magic = np.fromfile(f, dtype=np.uint32, count=1)[0]
        assert magic == 0x52455643, f"Invalid magic: {hex(magic)}"

        n = np.fromfile(f, dtype=np.int32, count=1)[0]
        dim = np.fromfile(f, dtype=np.int32, count=1)[0]
        k = np.fromfile(f, dtype=np.int32, count=1)[0]

        print(f"Loading vector residuals: n={n}, dim={dim}, k={k}")
        residuals = np.fromfile(f, dtype=np.float32, count=n * dim).reshape(n, dim)
        assignments = np.fromfile(f, dtype=np.int32, count=n)

    return residuals, assignments, k


def analyze_cluster_direction(cluster_residuals):
    """分析单个聚类的方向显著性和半径统计

    返回:
        dict: 包含 anisotropy, explained_variance_ratio, radius_stats 等
    """
    n = len(cluster_residuals)
    if n < 2:
        return {
            'n_vectors': n,
            'anisotropy': 0.0,
            'explained_variance_ratio': 0.0,
            'is_significant': False,
            'significance_level': 'insufficient_data',
            'mean_radius': 0.0,
            'std_radius': 0.0,
            'q95_radius': 0.0,
            'q99_radius': 0.0,
        }

    # 去中心化
    centered = cluster_residuals - cluster_residuals.mean(axis=0)

    # SVD
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)

    # 计算方向指标
    anisotropy = S[0] / S[1] if len(S) > 1 else float('inf')
    explained_var = S[0]**2 / np.sum(S**2) if np.sum(S**2) > 0 else 0.0

    # 判定显著性
    if anisotropy > 5.0 and explained_var > 0.6:
        level = 'strong'
        is_sig = True
    elif anisotropy > 2.0 and explained_var > 0.3:
        level = 'moderate'
        is_sig = True
    else:
        level = 'weak'
        is_sig = False

    # 计算半径统计量（L2 norm of residuals）
    radii = np.linalg.norm(cluster_residuals, axis=1)

    return {
        'n_vectors': n,
        'anisotropy': anisotropy,
        'explained_variance_ratio': explained_var,
        'is_significant': is_sig,
        'significance_level': level,
        'sigma_1': S[0],
        'sigma_2': S[1] if len(S) > 1 else 0.0,
        'sigma_3': S[2] if len(S) > 2 else 0.0,
        'mean_radius': float(np.mean(radii)),
        'std_radius': float(np.std(radii)),
        'q95_radius': float(np.percentile(radii, 95)),
        'q99_radius': float(np.percentile(radii, 99)),
    }


def analyze_all_clusters(residuals, assignments, k):
    """批量分析所有聚类"""
    results = []

    for cid in range(k):
        mask = assignments == cid
        cluster_residuals = residuals[mask]
        result = analyze_cluster_direction(cluster_residuals)
        result['cluster_id'] = cid
        results.append(result)

        if cid < 5 or cid == k - 1:
            print(f"Cluster {cid:4d}: n={result['n_vectors']:6d}  "
                  f"aniso={result['anisotropy']:6.2f}  "
                  f"var={result['explained_variance_ratio']:.3f}  "
                  f"level={result['significance_level']}")

    return results


def export_report(results, output_path):
    """导出 CSV 报告"""
    with open(output_path, 'w') as f:
        f.write('cluster_id,n_vectors,anisotropy,explained_variance_ratio,'
                'is_significant,significance_level,sigma_1,sigma_2,sigma_3,'
                'mean_radius,std_radius,q95_radius,q99_radius\n')
        for r in results:
            f.write(f"{r['cluster_id']},{r['n_vectors']},{r['anisotropy']:.4f},"
                    f"{r['explained_variance_ratio']:.4f},{int(r['is_significant'])},"
                    f"{r['significance_level']},{r['sigma_1']:.4f},"
                    f"{r['sigma_2']:.4f},{r['sigma_3']:.4f},"
                    f"{r['mean_radius']:.4f},{r['std_radius']:.4f},"
                    f"{r['q95_radius']:.4f},{r['q99_radius']:.4f}\n")
    print(f"\nReport exported to {output_path}")


def plot_significance_scatter(results, output_path):
    """绘制方向显著性散点图"""
    aniso = np.array([r['anisotropy'] for r in results])
    var = np.array([r['explained_variance_ratio'] for r in results])
    levels = [r['significance_level'] for r in results]

    # 颜色映射
    colors = []
    for level in levels:
        if level == 'strong':
            colors.append('#d62728')  # 红色 - 强方向
        elif level == 'moderate':
            colors.append('#ff7f0e')  # 橙色 - 中等
        else:
            colors.append('#1f77b4')  # 蓝色 - 弱/无方向

    fig, ax = plt.subplots(figsize=(10, 8))

    # 绘制散点
    scatter = ax.scatter(aniso, var, c=colors, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)

    # 添加阈值线
    ax.axhline(y=0.3, color='gray', linestyle='--', alpha=0.5, label='variance threshold (0.3)')
    ax.axhline(y=0.6, color='gray', linestyle='--', alpha=0.7, label='variance threshold (0.6)')
    ax.axvline(x=2.0, color='gray', linestyle=':', alpha=0.5, label='anisotropy threshold (2.0)')
    ax.axvline(x=5.0, color='gray', linestyle=':', alpha=0.7, label='anisotropy threshold (5.0)')

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#d62728', label='Strong (aniso>5, var>0.6)'),
        Patch(facecolor='#ff7f0e', label='Moderate (aniso>2, var>0.3)'),
        Patch(facecolor='#1f77b4', label='Weak/None')
    ]
    ax.legend(handles=legend_elements, loc='lower right')

    ax.set_xlabel('Anisotropy (σ₁/σ₂)', fontsize=12)
    ax.set_ylabel('Explained Variance Ratio', fontsize=12)
    ax.set_title('Cluster Direction Significance Analysis', fontsize=14, fontweight='bold')
    ax.set_xlim(0, max(aniso) * 1.05)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    # 添加统计信息
    n_strong = sum(1 for r in results if r['significance_level'] == 'strong')
    n_moderate = sum(1 for r in results if r['significance_level'] == 'moderate')
    n_weak = sum(1 for r in results if r['significance_level'] == 'weak')

    textstr = f'Total clusters: {len(results)}\n'
    textstr += f'Strong: {n_strong} ({n_strong/len(results)*100:.1f}%)\n'
    textstr += f'Moderate: {n_moderate} ({n_moderate/len(results)*100:.1f}%)\n'
    textstr += f'Weak/None: {n_weak} ({n_weak/len(results)*100:.1f}%)'

    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Scatter plot saved to {output_path}")
    plt.close()


def plot_top_clusters(residuals, assignments, results, output_path, top_n=10):
    """绘制方向最显著的聚类的残差分布"""
    # 按显著性排序
    sorted_results = sorted(results, key=lambda r: r['anisotropy'] * r['explained_variance_ratio'], reverse=True)
    top_clusters = sorted_results[:top_n]

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    for idx, result in enumerate(top_clusters):
        ax = axes[idx]
        cid = result['cluster_id']
        mask = assignments == cid
        cluster_residuals = residuals[mask]

        # 投影到第一主成分
        centered = cluster_residuals - cluster_residuals.mean(axis=0)
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ Vt[0]  # 投影到主方向

        ax.hist(proj, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(0, color='red', linestyle='--', linewidth=1.5)
        ax.set_title(
            f'Cluster {cid}\n'
            f'n={result["n_vectors"]}, aniso={result["anisotropy"]:.2f}\n'
            f'var={result["explained_variance_ratio"]:.3f}',
            fontsize=9
        )
        ax.set_xlabel('Projection on PC1', fontsize=8)
        ax.set_ylabel('Count', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Top {top_n} Most Directional Clusters (Projected on First Principal Component)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Top clusters plot saved to {output_path}")
    plt.close()


def plot_radius_distribution(results, output_path):
    """绘制每个聚类的半径统计量分布图"""
    mean_r = np.array([r['mean_radius'] for r in results])
    std_r = np.array([r['std_radius'] for r in results])
    q95_r = np.array([r['q95_radius'] for r in results])
    q99_r = np.array([r['q99_radius'] for r in results])
    n_vec = np.array([r['n_vectors'] for r in results])

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # (0,0) mean_radius vs cluster size
    ax = axes[0, 0]
    scatter = ax.scatter(n_vec, mean_r, c=mean_r, cmap='viridis', alpha=0.6, s=30)
    ax.set_xlabel('Cluster Size (n_vectors)')
    ax.set_ylabel('Mean Radius')
    ax.set_title('Mean Radius vs Cluster Size')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax)

    # (0,1) std_radius vs cluster size
    ax = axes[0, 1]
    scatter = ax.scatter(n_vec, std_r, c=std_r, cmap='plasma', alpha=0.6, s=30)
    ax.set_xlabel('Cluster Size (n_vectors)')
    ax.set_ylabel('Std Radius')
    ax.set_title('Std Radius vs Cluster Size')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax)

    # (0,2) Q95 vs cluster size
    ax = axes[0, 2]
    scatter = ax.scatter(n_vec, q95_r, c=q95_r, cmap='inferno', alpha=0.6, s=30)
    ax.set_xlabel('Cluster Size (n_vectors)')
    ax.set_ylabel('Q95 Radius')
    ax.set_title('Q95 Radius vs Cluster Size')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax)

    # (1,0) mean_radius histogram
    ax = axes[1, 0]
    ax.hist(mean_r, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(mean_r), color='red', linestyle='--', linewidth=2, label=f'global mean={np.mean(mean_r):.2f}')
    ax.axvline(np.median(mean_r), color='orange', linestyle='--', linewidth=2, label=f'global median={np.median(mean_r):.2f}')
    ax.set_xlabel('Mean Radius')
    ax.set_ylabel('Number of Clusters')
    ax.set_title('Distribution of Mean Radius')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (1,1) std_radius histogram
    ax = axes[1, 1]
    ax.hist(std_r, bins=50, color='coral', alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(std_r), color='red', linestyle='--', linewidth=2, label=f'global mean={np.mean(std_r):.2f}')
    ax.axvline(np.median(std_r), color='orange', linestyle='--', linewidth=2, label=f'global median={np.median(std_r):.2f}')
    ax.set_xlabel('Std Radius')
    ax.set_ylabel('Number of Clusters')
    ax.set_title('Distribution of Std Radius')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (1,2) Q95 vs Q99 scatter
    ax = axes[1, 2]
    scatter = ax.scatter(q95_r, q99_r, c=n_vec, cmap='coolwarm', alpha=0.6, s=30)
    ax.plot([q95_r.min(), q95_r.max()], [q95_r.min(), q95_r.max()], 'k--', alpha=0.5, label='y=x')
    ax.set_xlabel('Q95 Radius')
    ax.set_ylabel('Q99 Radius')
    ax.set_title('Q95 vs Q99 Radius')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='Cluster Size')

    plt.suptitle('Cluster Radius Statistics Distribution', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Radius distribution plot saved to {output_path}")
    plt.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <residuals_vec.bin> [output_dir]")
        sys.exit(1)

    bin_path = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(bin_path))
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("Cluster Direction Significance Analysis")
    print("=" * 60)

    # 加载数据
    residuals, assignments, k = load_vector_residuals(bin_path)
    print(f"  Total vectors: {len(residuals)}, Dim: {residuals.shape[1]}, Clusters: {k}")

    # 分析所有聚类
    print("\nAnalyzing all clusters...")
    results = analyze_all_clusters(residuals, assignments, k)

    # 导出报告
    report_path = os.path.join(out_dir, "cluster_direction_report.csv")
    export_report(results, report_path)

    # 生成可视化
    print("\nGenerating plots...")
    scatter_path = os.path.join(out_dir, "direction_significance.png")
    plot_significance_scatter(results, scatter_path)

    top_path = os.path.join(out_dir, "top_directional_clusters.png")
    plot_top_clusters(residuals, assignments, results, top_path)

    radius_path = os.path.join(out_dir, "radius_distribution.png")
    plot_radius_distribution(results, radius_path)

    print(f"\nAll outputs saved to: {out_dir}")
