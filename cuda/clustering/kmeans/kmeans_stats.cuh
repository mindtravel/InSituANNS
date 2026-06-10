#ifndef KMEANS_STATS_CUH
#define KMEANS_STATS_CUH

#include "utils/pch.h"
#include <vector>
#include <cmath>

// ============================================================
// KMeans 残差统计（最简版，用于 IVF 索引优化）
// ============================================================

/**
 * 单个聚类的残差统计
 */
struct ClusterResidualStats {
    int cluster_id;       // 聚类 ID
    int count;            // 向量数量
    double mean;          // 残差均值
    double variance;      // 残差方差
    double min_val;       // 最小残差
    double max_val;       // 最大残差
    // ---- 半径统计（欧氏距离，非平方） ----
    double mean_radius;   // 平均半径
    double std_radius;    // 半径标准差
    double q95_radius;    // 95 分位数半径
    double q99_radius;    // 99 分位数半径
    bool valid;           // 是否有效（count >= min_cluster_size）
};

/**
 * 全局残差统计
 */
struct GlobalResidualStats {
    double mean;          // 全局平均残差
    double variance;      // 全局残差方差
    double min_val;       // 全局最小残差
    double max_val;       // 全局最大残差
    int empty_clusters;   // 空聚类数量
};

/**
 * 残差分布直方图
 */
struct ResidualHistogram {
    int num_bins;                    // bin 数量
    double bin_width;                // 每个 bin 的宽度
    double min_val;                  // 最小值
    std::vector<int> counts;         // [num_bins] 每个 bin 的计数
    std::vector<double> bin_edges;   // [num_bins+1] bin 边界
};

/**
 * 完整统计结果
 */
struct KMeansStatsResult {
    std::vector<ClusterResidualStats> per_cluster;  // [k]
    GlobalResidualStats global;                       // 全局统计
    ResidualHistogram histogram;                      // 残差分布直方图
    int n_vectors;
    int dim;
    int k;
};

// ============================================================
// 接口函数
// ============================================================

/**
 * 计算 KMeans 聚类残差统计量
 *
 * 输入：
 *   - h_data: 原始向量数据 [n, dim] row-major（CPU pinned memory）
 *   - h_centroids: 聚类中心 [k, dim]（CPU memory）
 *   - h_assign: 每个向量的聚类分配 [n]（CPU memory）
 *   - n, dim, k: 数据规模
 *   - dist_type: 距离类型
 *   - num_bins: 直方图 bin 数量（默认 50）
 *
 * 输出：
 *   - result: 统计结果（CPU 内存）
 */
void compute_kmeans_residual_stats(
    const float* h_data,        // [n, dim] CPU
    const float* h_centroids,   // [k, dim] CPU
    const int* h_assign,        // [n] CPU
    int n,
    int dim,
    int k,
    DistanceType dist_type,
    KMeansStatsResult* result,
    int num_bins = 50
);

/**
 * 打印统计结果
 */
void print_kmeans_stats(const KMeansStatsResult& result);

/**
 * 导出统计结果到 CSV（每行一个聚类）
 */
void export_kmeans_stats_to_csv(
    const KMeansStatsResult& result,
    const std::string& filepath
);

#endif // KMEANS_STATS_CUH
