#!/usr/bin/env python3
"""
读取 ivf_stats 导出的向量残差二进制文件

用法:
    python read_residuals_vec.py <residuals_vec.bin>

返回:
    residuals: [n, dim] numpy array (float32)
    assignments: [n] numpy array (int32)
"""

import sys
import numpy as np


def load_vector_residuals(filepath):
    """加载向量残差二进制文件

    文件格式：
      Header (16 bytes):
        - magic:     uint32 = 0x52455643
        - n_vectors: int32
        - dim:       int32
        - k:         int32
      Data:
        - residuals:   [n, dim] float32
        - assignments: [n] int32
    """
    with open(filepath, 'rb') as f:
        magic = np.fromfile(f, dtype=np.uint32, count=1)[0]
        assert magic == 0x52455643, f"Invalid magic: {hex(magic)}, expected 0x52455643"

        n = np.fromfile(f, dtype=np.int32, count=1)[0]
        dim = np.fromfile(f, dtype=np.int32, count=1)[0]
        k = np.fromfile(f, dtype=np.int32, count=1)[0]

        print(f"Loading vector residuals: n={n}, dim={dim}, k={k}")

        residuals = np.fromfile(f, dtype=np.float32, count=n * dim).reshape(n, dim)
        assignments = np.fromfile(f, dtype=np.int32, count=n)

    return residuals, assignments, k


def get_cluster_residuals(residuals, assignments, cid):
    """提取指定聚类的所有向量残差"""
    mask = assignments == cid
    return residuals[mask]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <residuals_vec.bin>")
        sys.exit(1)

    filepath = sys.argv[1]
    residuals, assignments, k = load_vector_residuals(filepath)

    print(f"  residuals shape: {residuals.shape}, dtype: {residuals.dtype}")
    print(f"  assignments shape: {assignments.shape}, dtype: {assignments.dtype}")
    print(f"  k (clusters): {k}")

    # 示例：提取聚类 0 的残差并做 PCA
    cid = 0
    cluster_residuals = get_cluster_residuals(residuals, assignments, cid)
    print(f"\nCluster {cid}: {len(cluster_residuals)} vectors")

    if len(cluster_residuals) > 0:
        # 去中心化（残差已经去中心化了，但再确认一下）
        centered = cluster_residuals - cluster_residuals.mean(axis=0)

        # SVD
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)

        print(f"  Singular values (top 5): {S[:5]}")
        print(f"  Anisotropy (σ1/σ2): {S[0]/S[1]:.2f}" if len(S) > 1 else "  Only 1 component")
        print(f"  Explained variance ratio: {S[0]**2 / np.sum(S**2):.3f}")
