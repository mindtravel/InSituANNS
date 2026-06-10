#ifndef CLUSTER_DATASET_CUH
#define CLUSTER_DATASET_CUH

#include "clustering/clustering.cuh"
#include "dataset_aosoa.cuh"
#include "dataset_metadata.cuh"
#include "dataset_reordered_storage.cuh"
#include <cstdlib>
#include <string>

/**
 * 统一的Cluster数据集结构
 * 使用 ClusterInfo 和连续存储的数据，与实际的搜索接口保持一致。
 * 支持通过 ClusteringInterface 初始化（阶段二聚类抽象）。
 */
struct ClusterDataset {
    insituann::dataset::ReorderedRowMajorStorage row_major_storage;
    insituann::dataset::DatasetAosoaStorage aosoa_storage;

    /* 兼容现有调用点：统一映射到新 storage 结构 */
    float*& reordered_data;      // = row_major_storage.fp32
    uint8_t*& reordered_data_u8; // = row_major_storage.u8
    insituann::ownership::BufferOwner& reordered_data_owner_; // = row_major_storage.fp32_owner

    idx_t* reordered_indices;     // [n_total_vectors] compact 重排索引（与 reordered_data 同步）
    float* centroids;           // [cluster_info.k, vector_dim] 聚类中心（CPU内存）
    ClusterInfo cluster_info;   // cluster信息（offsets和counts，其中k为cluster数量）
    int n_total_vectors;        // 总向量数
    int vector_dim;             // 向量维度
    /* L2 norm 预处理（聚类结束时计算，供搜索使用） - 仅 row-major 格式 */
    float* vector_l2_norm;      // [n_total_vectors] 每个向量的 L2 norm 平方（||x||^2），供 CPU 精筛使用

    ClusterDataset();

    /**
     * 初始化ClusterDataset（使用K-means聚类），使用原地重排（in-place）避免额外内存分配
     * 新增采样参数：
     * @param train_sample_ratio  训练采样比例，1.0=全量（默认），0.1=10%采样
     * @param train_max_samples   最大训练样本数，0=不限制（默认）
     */
    void init_with_kmeans(
        int n_total_vectors,
        int vector_dim,
        int n_clusters,
        float* h_objective,
        float* h_data = nullptr,
        int kmeans_iters = 20,
        bool use_minibatch = false,
        DistanceType distance_mode = COSINE_DISTANCE,
        unsigned int seed = 1234,
        int batch_size = (1 << 20),
        int device_id = 0,
        insituann::ownership::BufferOwner input_owner = insituann::ownership::BufferOwner::Borrowed,
        float train_sample_ratio = 1.0f,             // 训练采样比例
        int train_max_samples = 0,                   // 最大训练样本数
        KMeansTrainStrategy train_strategy = KMeansTrainStrategy::FullLloyd,
        int progressive_stage1_samples = 0,
        int progressive_stage2_samples = 0,
        int fast_ivf_train_samples = 0,
        KMeansFinalAssignStrategy final_assign_strategy = KMeansFinalAssignStrategy::Exact,
        bool cluster_only = false,
        const std::string& cache_dataset_name = "",
        const std::string& cache_algo_tag = "",
        bool use_cache = true,
        KMeansReorderPolicy reorder_policy = KMeansReorderPolicy::Standard,
        const std::string& raw_base_path = ""
    );

    /** 返回 compact reordered_data 的元素个数 */
    size_t get_reordered_data_size() const;

    const insituann::dataset::ReorderedRowMajorStorage& get_row_major_storage() const;
    const insituann::dataset::DatasetAosoaStorage& get_aosoa_storage() const;
    const float* get_row_major_fp32() const;
    const uint8_t* get_row_major_u8() const;
    const float* get_aosoa_fp32() const;
    const long long* get_aosoa_offsets() const;
    int get_aosoa_tile() const;
    size_t get_aosoa_data_size() const;
    insituann::ownership::BufferOwner row_major_owner() const;

private:
    void _compute_vector_l2_norm(const float* row_source, bool numa_first_touch_row_major);

public:
    void init_from_cluster_metadata(
        const idx_t* h_reordered_indices,
        const float* h_centroids,
        const idx_t* h_cluster_offsets,
        const int* h_cluster_counts,
        int n_total_vectors_,
        int vector_dim_,
        int n_clusters_
    );

    void set_reordered_fp32_owned(
        float* h_reordered_data,
        insituann::ownership::BufferOwner data_owner,
        bool numa_first_touch_row_major = false,
        bool print_numa_distribution = false
    );

    void set_reordered_u8_owned(
        uint8_t* h_reordered_data_u8,
        insituann::ownership::BufferOwner data_owner,
        bool print_numa_distribution = false
    );

    void set_aosoa_owned(
        float* h_aosoa_data,
        insituann::ownership::BufferOwner data_owner,
        long long* h_aosoa_offsets,
        insituann::ownership::BufferOwner offsets_owner,
        int tile,
        bool print_numa_distribution = false
    );

public:
    /**
     * 释放ClusterDataset占用的内存
     */
    void release();

    /**
     * 检查ClusterDataset是否已初始化
     */
    bool is_valid() const;

    /**
     * 获取cluster数量
     */
    int get_n_clusters() const;

};

#include "dataset_impl_ctor_policy.cuh"
#include "dataset_impl_builders.cuh"
#include "dataset_impl_init.cuh"
#include "dataset_impl_state.cuh"

#endif // CLUSTER_DATASET_CUH
