#ifndef IVF_CLUSTERING_CUH
#define IVF_CLUSTERING_CUH

#include "utils/pch.h"
#include "clustering/kmeans/kmeans_policy.cuh"
#include <cstddef>

/**
 * 聚类模块抽象接口（阶段二）
 * 支持 KMeans 及未来 HNSW/随机投影等可插拔实现。
 */

// ============================================================
// 聚类结果布局：与 IVF 搜索使用的 ClusterInfo 一致
// ============================================================
struct ClusterInfo {
    idx_t* offsets;   // [k] 每个 cluster 的起始位置（重排后数据中）
    int* counts;          // [k] 每个 cluster 的向量数量
    int k;                // cluster 数量
};

// ============================================================
// 聚类配置
// ============================================================
struct ClusteringConfig {
    int n_clusters;
    int max_iters;
    DistanceType distance_mode;
    unsigned int seed;
    bool use_minibatch;
    int batch_size;
    int device_id;
    KMeansAssignOperator assign_operator = KMeansAssignOperator::Kmeans;
    KMeansTrainStrategy train_strategy = KMeansTrainStrategy::FullLloyd;
    KMeansComputePrecision compute_precision = KMeansComputePrecision::Tf32;
    /** 可选：每轮迭代及最终聚类误差（sum dist^2）写回此处；非空时底层会输出每轮 obj */
    float* h_objective = nullptr;
    /**
     * 可选：fit 完成后将实际簇数写回此处。
     * 对于 KMeans，actual == n_clusters；对于层次聚类，actual >= n_clusters。
     * 传 nullptr 时忽略。
     */
    int* actual_n_clusters = nullptr;
    /**
     * 训练采样比例：用于控制 K-means 训练时使用的数据比例。
     *  - 1.0：使用全量数据（默认）
     *  - 0.1：使用 10% 的数据进行训练
     * 训练后，所有数据都会被分配到最近的中心点并重排。
     */
    float train_sample_ratio = 1.0f;
    /**
     * 最大训练样本数：用于限制训练数据的上限。
     *  - 0：不限制（默认）
     *  - >0：最多使用这么多样本进行训练
     * 与 train_sample_ratio 同时使用时，取较小值。
     */
    int train_max_samples = 0;
    int progressive_stage1_samples = 0;
    int progressive_stage2_samples = 0;
    int fast_ivf_train_samples = 0;
    KMeansFinalAssignStrategy final_assign_strategy = KMeansFinalAssignStrategy::Exact;
    KMeansReorderPolicy reorder_policy = KMeansReorderPolicy::Standard;
    bool cluster_only = false;
};

// ============================================================
// 聚类结果（fit 完成后由 get_result() 返回）
// 所有指针由实现方分配，调用方若需长期持有应自行拷贝。
// ============================================================
struct ClusteringResult {
    float* centroids;           // [k, dim]
    int* assignments;            // [n] 每个向量所属 cluster
    int* cluster_sizes;          // [k]，可与 ClusterInfo.counts 一致
    float* reordered_data;       // [n, dim] 按 cluster 重排后的数据（IVF 用）
    idx_t* reordered_indices;      // [n] 重排后的原始索引（IVF 用）
    ClusterInfo* cluster_info;   // offsets / counts / k
    int n_vectors;
    int dim;
    bool reordered_data_owned;   // true: reordered_data 由聚类器分配，可转移所有权；false: 指向外部缓冲区

    ClusteringResult()
        : centroids(nullptr),
          assignments(nullptr),
          cluster_sizes(nullptr),
          reordered_data(nullptr),
          reordered_indices(nullptr),
          cluster_info(nullptr),
          n_vectors(0),
          dim(0),
          reordered_data_owned(false) {}
};

// ============================================================
// 聚类接口
// ============================================================
class ClusteringInterface {
public:
    virtual void fit(const float* h_data, int n, int dim, const ClusteringConfig& cfg) = 0;
    virtual ClusteringResult get_result() = 0;
    /**
     * 转移 reordered_data 的所有权给调用方。
     * 返回 reordered_data 指针，并将内部指针置为 nullptr。
     * 仅当聚类器拥有数据所有权时有效（reordered_data_owned=true）。
     */
    virtual float* release_reordered_data() = 0;
    virtual ~ClusteringInterface() = default;
};

// In-place 聚类接口（数据原地重排，无额外 n*dim 拷贝）
class InPlaceClusteringInterface {
public:
    virtual void fit(float* h_data, int n, int dim, const ClusteringConfig& cfg) = 0;
    virtual ClusteringResult get_result() = 0;
    /**
     * 转移 reordered_data 的所有权给调用方。
     * 对于 In-place 接口，返回最近一次 fit 的输入数据指针并置空内部引用。
     * 调用方需自行保证该指针的释放策略（malloc/free 或 cudaMallocHost/cudaFreeHost）。
     */
    virtual float* release_reordered_data() = 0;
    virtual ~InPlaceClusteringInterface() = default;
};

/**
 * KMeans 聚类实现：包装现有 ivf_kmeans，输出满足 ClusteringResult。
 */
class KMeansClustering : public ClusteringInterface {
public:
    KMeansClustering() = default;
    void fit(const float* h_data, int n, int dim, const ClusteringConfig& cfg) override;
    ClusteringResult get_result() override;
    float* release_reordered_data() override;
    ~KMeansClustering() override;

private:
    ClusteringResult result_{};
    ClusterInfo cluster_info_{};
    float* h_centroids_ = nullptr;
    bool fitted_ = false;
};

/**
 * KMeans In-place 聚类实现：原地重排，无额外 n*dim 内存分配。
 * 支持数据所有权转移：通过 release_reordered_data() 可获取原地重排后的数据指针。
 */
class KMeansClusteringInPlace : public InPlaceClusteringInterface {
public:
    KMeansClusteringInPlace() = default;
    void fit(float* h_data, int n, int dim, const ClusteringConfig& cfg) override;
    ClusteringResult get_result() override;
    float* release_reordered_data() override;
    ~KMeansClusteringInPlace() override;

private:
    ClusteringResult result_{};
    ClusterInfo cluster_info_{};
    float* h_centroids_ = nullptr;
    float* h_data_ = nullptr;  // 保存传入的数据指针，支持所有权转移
    bool fitted_ = false;
};

#endif // IVF_CLUSTERING_CUH
