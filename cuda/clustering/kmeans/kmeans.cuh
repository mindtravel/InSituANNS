#ifndef PGVECTOR_CUDA_KMEANS_CUH
#define PGVECTOR_CUDA_KMEANS_CUH

#include "utils/pch.h"
#include "clustering/clustering.cuh"
#include "clustering/kmeans/kmeans_policy.cuh"
#include "clustering/utils.cuh"
#include <cub/cub.cuh>

// ============================================================
// Config
// ============================================================
enum KMeansInitPolicy {
    /** n*k_eff 过大时在 CPU 上改用随机初始化，避免 kmeans++ 卡死 */
    KMEANS_INIT_AUTO_THRESHOLD = 0,
    KMEANS_INIT_FORCE_KMEANSPP = 1,
    KMEANS_INIT_FORCE_RANDOM = 2,
};

struct KMeansInitStats {
    int mode;        // 0=kmeans++, 1=random_fallback
    double init_ms;  // wall-clock initialization time in milliseconds
    int n;
    int k_eff;
};

struct KMeansLloydStats {
    int n = 0;
    int dim = 0;
    int k = 0;
    int iters = 0;
    int batch_size = 0;
    int total_batches = 0;
    int ktile = 0;
    bool use_flash_assign = false;
    bool timing_valid = false;
    double total_ms = 0.0;
    double init_ms = 0.0;
    double batch_ms = 0.0;
    double update_ms = 0.0;
    double final_assign_ms = 0.0;
    double objective_ms = 0.0;
    float last_iter_objective = 0.0f;
    float final_objective = 0.0f;
};

struct KMeansCase {
    int n;          // number of vectors
    int dim;        // vector dimension
    int k;          // number of clusters
    int iters;      // Lloyd iterations
    int minibatch_iters;      // Minibatch iters
    int seed;       // random seed
    DistanceType dist;  // 使用 pch.h 中定义的 DistanceType
    KMeansComputePrecision precision = KMeansComputePrecision::Tf32;
    KMeansInitPolicy init_policy = KMEANS_INIT_AUTO_THRESHOLD;
    bool use_flash_assign = false;
    bool collect_timing = false;
};

// ============================================================
// StreamEnv: 为每个流分配独立的中间 buffer，避免竞态条件
// ============================================================
struct StreamEnv {
    float* d_xnorm2;      // [B]
    float* d_best_dist2;  // [B]
    idx_t*   d_best_idx;    // [B]
    float* d_dot;         // [B * Ktile]

    // Sort-by-cluster 累加路径所需缓冲（allocate_accum_sort 时分配）
    idx_t*   d_sorted_keys;    // [B] 排序后的 cluster id（SortPairs 输出 key）
    idx_t*   d_sorted_vals;    // [B] 排序后的样本下标（SortPairs 输出 value）
    idx_t*   d_sample_idx;     // [B] 样本下标序列 [0,1,...,B-1]（SortPairs 输入 value）
    int*   d_unique_ids;     // [B] RunLengthEncode 输出：唯一 cluster id
    int*   d_run_counts;     // [B] RunLengthEncode 输出：每段长度
    int*   d_run_offsets;    // [B+1] ExclusiveSum 输出：段起始偏移
    int*   d_num_runs;       // [1]  RunLengthEncode 输出：活跃 cluster 数（device）
    int*   h_num_runs;       // [1]  pinned host 镜像，供 cudaMemcpyAsync 后无阻塞读取
    void*  d_cub_tmp;        // CUB 临时存储
    size_t cub_tmp_bytes;    // d_cub_tmp 的字节数

    StreamEnv()
        : d_xnorm2(nullptr), d_best_dist2(nullptr), d_best_idx(nullptr), d_dot(nullptr),
          d_sorted_keys(nullptr), d_sorted_vals(nullptr), d_sample_idx(nullptr),
          d_unique_ids(nullptr), d_run_counts(nullptr), d_run_offsets(nullptr),
          d_num_runs(nullptr), h_num_runs(nullptr), d_cub_tmp(nullptr), cub_tmp_bytes(0) {}

    void allocate(int B, int Ktile, int dot_B = -1);
    /** 额外分配 sort-by-cluster 累加路径所需缓冲；k 用于确定 CUB 排序的 key 范围 */
    void allocate_accum_sort(int B, int k);
    void free();
};

// ============================================================
// GPU Kernels Declaration
// ============================================================

/**
 * Kernel: 更新聚类中心
 *
 * @param centroids 输出：更新后的聚类中心 [k, dim]
 * @param accum 输入：累加器 [k, dim]
 * @param counts 输入：每个聚类的向量数量 [k]
 * @param k 聚类数量
 * @param dim 向量维度
 */
__global__ void kernel_update_centroids(
    float* __restrict__ centroids,   // [k, dim]
    const float* __restrict__ accum, // [k, dim]
    const int* __restrict__ counts,  // [k]
    int k, int dim
);

/**
 * Kernel: Minibatch更新聚类中心（使用自适应学习率）
 *
 * @param centroids 输入输出：聚类中心 [k, dim]
 * @param accum 输入：minibatch累加器 [k, dim]
 * @param counts 输入：minibatch中每个聚类的向量数量 [k]
 * @param total_counts 输入输出：累计分配次数 [k]（用于计算自适应学习率）
 * @param k 聚类数量
 * @param dim 向量维度
 */
__global__ void kernel_update_centroids_minibatch(
    float* __restrict__ centroids,      // [k, dim] (in/out)
    const float* __restrict__ accum,    // [k, dim]
    const int* __restrict__ counts,     // [k]
    int* __restrict__ total_counts,      // [k] (in/out)
    int k, int dim
);

/**
 * Kernel: 初始化最佳匹配（best_dist2 = INF, best_idx = 0）
 */
__global__ void kernel_init_best(
    float* __restrict__ best_dist2,
    idx_t* __restrict__ best_idx,
    int n
);

/**
 * Kernel: 从 GEMM 结果（col-major dotT）更新最佳匹配
 */
__global__ void kernel_update_best_from_dotT(
    const float* __restrict__ dotT,      // [curK, curB] col-major
    const float* __restrict__ xnorm2,     // [curB]
    const float* __restrict__ cnorm2_global,  // [k] 全局centroid范数
    int curB,
    int curK,
    int cbase,                            // centroid起始偏移
    idx_t* __restrict__ best_idx,          // [curB]
    float* __restrict__ best_dist2        // [curB]
);

/**
 * Kernel: 从分配结果累加（用于 GEMM 版本）
 */
__global__ void kernel_accum_from_assign(
    const float* __restrict__ data,   // [n, dim]
    int n, int dim,
    const idx_t* __restrict__ assign, // [n]
    float* __restrict__ accum,    // [k, dim]
    int* __restrict__ counts      // [k]
);

/**
 * Kernel: Sort-by-cluster 分段累加（无 atomic 竞争版本）
 *
 * 每个 Block 处理一个活跃 cluster 的所有样本，用 float4 向量化读取。
 * 同一 Block 内不同线程负责不同维度分量，最终无竞争地写回 accum。
 *
 * @param data4          输入数据，强制转型为 float4 [n, dim/4]
 * @param sorted_indices 排序后的样本下标 [curB]（SortPairs 输出 value）
 * @param cluster_offsets 每段在 sorted_indices 中的起始偏移 [num_active+1]
 * @param active_clusters 活跃 cluster id 列表 [num_active]
 * @param accum           全局累加器 [k, dim]
 * @param counts          全局计数器 [k]
 * @param num_active      活跃 cluster 数
 * @param dim_v4          dim / 4
 */
__global__ void kernel_segmented_accum_v2(
    const float4* __restrict__ data4,
    const idx_t*   __restrict__ sorted_indices,
    const int*   __restrict__ cluster_offsets,
    const int*   __restrict__ active_clusters,
    float*       __restrict__ accum,
    int*         __restrict__ counts,
    int num_active, int dim_v4
);

/**
 * Kernel: 对数组求和（block reduce）
 */
__global__ void kernel_reduce_sum(
    const float* __restrict__ data,
    float* __restrict__ output,  // 单个 float 的累加器
    int n
);

// ============================================================
// GPU KMeans Runner
// ============================================================

/**
 * 执行 assignment 的辅助函数（不更新质心）
 * 用于 Final Assignment Pass，确保 d_assign 严格对应最终的 d_centroids
 *
 * @param cfg KMeans 配置
 * @param h_data 主机端向量数据 [n, dim] row-major
 * @param d_assign 输出：设备端分配结果 [n]
 * @param d_centroids 输入：设备端聚类中心 [k, dim]（最终位置）
 * @param d_cnorm2 临时：centroid 范数 [k]（会被计算和更新）
 * @param env StreamEnv：包含中间 buffer
 * @param d_data_buffer 数据缓冲区 [B, dim]（复用外部已分配的显存，避免循环内分配/释放）
 * @param stream CUDA 流
 * @param handle cuBLAS handle
 * @param B batch 大小
 * @param Ktile centroid 分块大小
 * @param n 向量数量
 * @param dim 向量维度
 * @param k 聚类数量
 */
void perform_assignment_only(
    const KMeansCase& cfg,
    const float* h_data,
    idx_t* d_assign,
    const float* d_centroids,
    float* d_cnorm2,
    StreamEnv& env,
    float* d_data_buffer,
    cudaStream_t stream,
    cublasHandle_t handle,
    int B,
    int Ktile,
    int n,
    int dim,
    int k,
    float* d_objective_sum = nullptr
);

/**
 * Lloyd 工作区：复用 cuBLAS 句柄、双缓冲与 GEMM/assign 中间缓冲。
 * 层次聚类二级 K-means 连续多次调用时，用 create + with_workspace + destroy
 * 避免每次 gpu_kmeans_lloyd 重复 cudaMalloc/cublasCreate。
 */
struct KMeansLloydWorkspace;

KMeansLloydWorkspace* kmeans_lloyd_workspace_create(int max_n, int max_k, int dim);
void kmeans_lloyd_workspace_destroy(KMeansLloydWorkspace* ws);

/**
 * 在已分配的工作区内执行 Lloyd（要求 cfg.n<=max_n, cfg.k<=max_k, cfg.dim==dim）。
 */
void gpu_kmeans_lloyd_with_workspace(
    KMeansLloydWorkspace* ws,
    const KMeansCase& cfg,
    const float* h_data,
    idx_t* d_assign,
    float* d_centroids,
    float* h_objective
);

/**
 * GPU KMeans Lloyd 算法实现（GEMM 优化版本）
 *
 * 使用 GEMM 计算距离矩阵，适用于大规模 K 的情况
 * 复用 l2norm 模块计算范数，使用 cublas GEMM 计算内积
 *
 * @param cfg KMeans 配置
 * @param h_data 主机端向量数据 [n, dim] row-major (float)，支持大于显存的数据集
 * @param d_assign 输出：设备端分配结果 [n]
 * @param d_centroids 输入输出：设备端聚类中心 [k, dim] float（输入为初始值，输出为最终值），常驻显存
 * @param h_objective 输出：目标函数值（所有点到最近聚类中心的距离平方和）
 */
void gpu_kmeans_lloyd(
    const KMeansCase& cfg,
    const float* h_data,            // [n, dim] row-major，主机端数据
    idx_t* d_assign,                 // [n]
    float* d_centroids,             // [k, dim] float (in/out)，常驻显存
    float* h_objective               // scalar (sum dist2)
);

/**
 * GPU KMeans Minibatch 算法实现（GEMM 优化版本）
 *
 * 每次迭代只使用一个minibatch来更新聚类中心，使用学习率进行增量更新
 * 适用于大规模数据集和在线学习场景
 *
 * @param cfg KMeans 配置
 * @param h_data 主机端向量数据 [n, dim] row-major (float)
 * @param d_assign 输出：设备端分配结果 [n] (可选，minibatch可能不更新所有assign)
 * @param d_centroids 输入输出：设备端聚类中心 [k, dim] float（输入为初始值，输出为最终值），常驻显存
 * @param h_objective 输出：目标函数值（可选）
 */
void gpu_kmeans_minibatch(
    const KMeansCase& cfg,
    const float* h_data,            // [n, dim] row-major，主机端数据
    idx_t* d_assign,                 // [n] (可选)
    float* d_centroids,             // [k, dim] float (in/out)，常驻显存
    float* h_objective               // scalar (sum dist2) (可选)
);

// ============================================================
// CPU Initialization Functions
// ============================================================

/**
 * 确定性初始化聚类中心：从数据中随机采样 k 个不同的点
 *
 * 使用 Fisher-Yates 洗牌算法确保无放回抽样，k 个聚类中心都是不同的点
 * 使用固定的随机种子确保 CPU 和 GPU 测试使用相同的初始聚类中心
 *
 * @param cfg KMeans 配置（包含 seed）
 * @param data 输入数据 [n, dim] row-major
 * @param out_centroids 输出：初始聚类中心 [k, dim] row-major
 */
__host__ void init_centroids_by_sampling(
    const KMeansCase& cfg,
    const float* data,        // [n, dim]
    float* out_centroids      // [k, dim]
);

/**
 * 获取最近一次 init_centroids_by_sampling 的统计信息（线程局部）。
 */
__host__ KMeansInitStats get_last_kmeans_init_stats();

__host__ KMeansLloydStats get_last_kmeans_lloyd_stats();

// ============================================================
// Vector Reordering After Clustering
// (ClusterInfo 定义在 clustering/clustering.cuh)
// ============================================================

/**
 * GPU Kernel: 计算每个cluster内的索引位置
 */
__global__ void kernel_compute_cluster_indices(
    const int* __restrict__ assign,      // [n]
    int* __restrict__ cluster_indices,   // [n] 输出：每个向量在其cluster内的索引
    int* __restrict__ cluster_counts,    // [k] 输入输出：每个cluster的计数（需要原子操作）
    int n, int k
);

/**
 * GPU Kernel: Exclusive scan (前缀和)
 * 计算 offsets[i] = sum(counts[0..i-1])
 *
 * @param counts 输入：每个cluster的计数 [k]
 * @param offsets 输出：每个cluster的起始位置 [k]
 * @param k cluster数量
 */
__global__ void kernel_exclusive_scan(
    const int* __restrict__ counts,   // [k]
    int* __restrict__ offsets,        // [k]
    int k
);

/**
 * GPU Kernel: 根据assign结果重排向量
 *
 * @param data_in 输入：原始向量数据 [n, dim] row-major
 * @param assign 输入：分配结果 [n]，assign[i] 表示第i个向量属于哪个cluster
 * @param cluster_offsets 输入：每个cluster的起始位置 [k]
 * @param cluster_indices 输入：每个cluster内的索引 [n]
 * @param data_out 输出：重排后的向量数据 [n, dim] row-major
 * @param n 向量数量
 * @param dim 向量维度
 */
__global__ void kernel_reorder_vectors_by_cluster(
    const float* __restrict__ data_in,   // [n, dim]
    const int* __restrict__ assign,      // [n]
    const int* __restrict__ cluster_offsets,  // [k]
    const int* __restrict__ cluster_indices,   // [n]
    float* __restrict__ data_out,        // [n, dim]
    int n, int dim
);

/**
 * GPU版本：根据聚类结果重排向量（流式处理，支持大数据集）
 *
 * 将属于同一cluster的向量连续存储在一起，提高后续访问的局部性
 * 使用流式处理，支持大于GPU内存的数据集
 *
 * @param cfg KMeans 配置
 * @param h_data_in 输入：主机端原始向量数据 [n, dim] row-major（可以是pageable或pinned memory）
 * @param h_assign 输入：主机端分配结果 [n]
 * @param h_data_out 输出：主机端重排后的向量数据 [n, dim] row-major
 * @param h_cluster_info 输出：主机端cluster信息（offsets和counts），可以为nullptr
 * @param device_id GPU设备ID
 * @param B batch大小（例如 1<<20 = 1M）
 * @param stream CUDA流，可以为0使用默认流
 */
void gpu_reorder_vectors_by_cluster(
    const KMeansCase& cfg,
    const float* h_data_in,    // [n,dim] CPU
    const int*   h_assign,     // [n] CPU
    float*       h_data_out,   // [n,dim] CPU
    ClusterInfo* h_cluster_info, // optional host output
    int device_id = 0,
    int B = (1 << 20),         // batch size (e.g. 1<<20)
    cudaStream_t stream = 0
);



/**
 * IVF K-means：只做聚类（不构建排列、不重排数据）
 *
 * 该函数只做K-means聚类，返回：
 * 1. 聚类中心
 * 2. 每个向量的聚类分配结果
 * 3. 每个聚类的大小
 *
 * @param cfg KMeans配置
 * @param h_data 输入：原始向量数据 [n, dim] row-major (pageable memory)
 * @param d_centroids 输入输出：设备端聚类中心 [k, dim] (输入为初始值，输出为最终值)
 * @param h_assign 输出：主机端聚类分配 [n]，可以为nullptr
 * @param h_cluster_sizes 输出：每个聚类的大小 [k]，可以为nullptr
 * @param use_minibatch 是否使用Minibatch算法（true=Minibatch, false=Lloyd）
 * @param device_id GPU设备ID
 * @param h_objective 输出：目标函数值，可以为nullptr
 * @return 成功返回true，失败返回false
 */
bool ivf_kmeans_clustering(
    const KMeansCase& cfg,
    const float* h_data,            // [n, dim] CPU input
    float* d_centroids,            // [k, dim] GPU (in/out)
    idx_t* h_assign,                  // [n] CPU output (optional)
    int* h_cluster_sizes,           // [k] CPU output (optional)
    bool use_minibatch = false,    // true for minibatch, false for Lloyd
    int device_id = 0,
    float* h_objective = nullptr,  // optional output
    idx_t** d_assign_out = nullptr   // [out] 设备端 assign 指针，不拷贝回 host
);

/**
 * IVF K-means：完整的K-means聚类到内存物理重排流程
 *
 * 该函数整合了以下步骤：
 * 1. K-means聚类（Lloyd或Minibatch算法）
 * 2. 构建permutation数组（按cluster重排）
 * 3. 重排向量数据（物理内存重排）
 * 4. 重排索引数组（如果提供）
 *
 * @param cfg KMeans配置
 * @param h_data_in 输入：原始向量数据 [n, dim] row-major (pageable memory)
 * @param h_data_out 输出：重排后的向量数据 [n, dim] row-major (pageable memory)，必须预先分配
 * @param d_centroids 输入输出：设备端聚类中心 [k, dim] (输入为初始值，输出为最终值)
 * @param h_cluster_info 输出：cluster信息（offsets和counts），可以为nullptr
 * @param use_minibatch 是否使用Minibatch算法（true=Minibatch, false=Lloyd）
 * @param device_id GPU设备ID
 * @param batch_size permutation构建的batch大小（例如 1<<20）
 * @param h_objective 输出：目标函数值，可以为nullptr
 * @param h_indices_in 输入：原始索引数组 [n]，通常为 [0, 1, 2, ..., n-1]，可以为nullptr
 * @param h_indices_out 输出：重排后的索引数组 [n]，必须预先分配，可以为nullptr
 * @return 成功返回true，失败返回false
 */
// ------------------------------------------------------------
// Out-of-place version (default, better performance)
// ------------------------------------------------------------
bool ivf_kmeans(
    const KMeansCase& cfg,
    const float* h_data_in,        // [n, dim] CPU input
    float* h_data_out,             // [n, dim] CPU output (must be pre-allocated)
    float* d_centroids,            // [k, dim] GPU (in/out)
    ClusterInfo* h_cluster_info,   // optional output
    bool use_minibatch = false,    // true for minibatch, false for Lloyd
    int device_id = 0,
    int batch_size = (1 << 20),   // batch size for permutation building
    float* h_objective = nullptr, // optional output
    const idx_t* h_indices_in = nullptr,  // [n] CPU 原始索引数组（可选）
    idx_t* h_indices_out = nullptr,       // [n] CPU 重排后的索引数组（可选）
    KMeansReorderPolicy reorder_policy = KMeansReorderPolicy::Standard
);

// ------------------------------------------------------------
// In-place version (memory efficient, O(1) extra space)
// ------------------------------------------------------------
bool ivf_kmeans_inplace(
    const KMeansCase& cfg,
    float* h_data,                 // [n, dim] CPU in/out (in-place reorder)
    float* d_centroids,            // [k, dim] GPU (in/out)
    ClusterInfo* h_cluster_info,   // optional output
    bool use_minibatch = false,    // true for minibatch, false for Lloyd
    int device_id = 0,
    int batch_size = (1 << 20),   // batch size for permutation building
    float* h_objective = nullptr, // optional output
    idx_t* h_indices = nullptr      // [n] CPU 索引数组（可选，in-place reorder）
);

/**
 * 释放ClusterInfo结构的内存
 */
void free_cluster_info(ClusterInfo* info, bool is_device);

#endif // PGVECTOR_CUDA_KMEANS_CUH
