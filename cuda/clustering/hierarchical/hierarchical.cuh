#ifndef IVF_HIERARCHICAL_CUH
#define IVF_HIERARCHICAL_CUH

#include "clustering/clustering.cuh"

/**
 * Balanced Hierarchical Clustering (均衡分层聚类)
 *
 * 主要逻辑（与 design.md 对齐）：
 * 1. 训练集采样 n_train = alpha * n
 * 2. 一级 KMeans（K1 = sqrt(M)）
 * 3. 二级自适应：对每个一级簇 n'_i > s 继续分裂
 * 4. 三级分配：对全量数据重新分配到 M' 中心
 */
class BalancedHierarchicalClustering : public ClusteringInterface {
public:
    explicit BalancedHierarchicalClustering(float alpha = 0.1f);
    ~BalancedHierarchicalClustering() override;

    void fit(const float* h_data, int n, int dim, const ClusteringConfig& cfg) override;
    ClusteringResult get_result() override;
    float* release_reordered_data() override;

private:
    void release();

    float alpha_;
    bool fitted_;

    ClusteringResult result_;
    ClusterInfo cluster_info_;

    float* h_centroids_;
    float* h_reordered_data_;
    idx_t* h_reordered_indices_;
};

/**
 * Basic Hierarchical Clustering (基础分层聚类)
 *
 * 主要逻辑：
 * 1. 初始：1 个聚类（全部数据）
 * 2. 迭代：每次找到当前最大的聚类，将其分裂成 K 份
 * 3. 直到总聚类数达到目标 C
 * 4. 最后：对全量数据重新分配到最终中心
 */
class BasicHierarchicalClustering : public ClusteringInterface {
public:
    explicit BasicHierarchicalClustering(int split_k = 2);
    ~BasicHierarchicalClustering() override;

    void fit(const float* h_data, int n, int dim, const ClusteringConfig& cfg) override;
    ClusteringResult get_result() override;
    float* release_reordered_data() override;

private:
    void release();

    int split_k_;
    bool fitted_;

    ClusteringResult result_;
    ClusterInfo cluster_info_;

    float* h_centroids_;
    float* h_reordered_data_;
    idx_t* h_reordered_indices_;
};

#endif // IVF_HIERARCHICAL_CUH
