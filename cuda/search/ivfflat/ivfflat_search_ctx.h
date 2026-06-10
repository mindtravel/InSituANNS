/**
 * IVF 搜索管线上下文与参数：统一定义 cuda / host / 聚合 ctx 及 Arg。
 * 只保留 CPU_FP32_FINE_SEARCH 路径所需字段。
 */
#ifndef INSITUANN_IVF_SEARCH_CTX_H
#define INSITUANN_IVF_SEARCH_CTX_H

#include "utils/pch.h"
#ifdef __cplusplus
#include "search/kernels/fine/cpu_fine/types/cpu_ivf_storage.h"
#include "search/kernels/fine/cpu_fine/types/cpu_fine_run.h"
#endif
#include <cublas_v2.h>
#include <cstdlib>
#include <cstring>
#include "benchmark/recall_method.h"

// Forward declaration for cuVS resource
namespace raft { class resources; }
#ifdef __cplusplus
namespace insituann { namespace cpu_fine {
struct CpuFineKernelCombo;
} }
#endif

// Helper to delete cuvs_res without full type (defined in ivfflat_search.cu)
extern void ivfflat_search_delete_cuvs_res(raft::resources* res);

#ifdef __cplusplus
#include <string>
#include <unordered_map>
#include <vector>

struct IVFSearchBatchTiming {
    int batch_id = 0;
    int start_query = 0;
    int n_queries = 0;
    double time_ms = 0.0;
};

struct IVFSearchStageTiming {
    std::string name;
    double time_ms = 0.0;
};

struct IVFSearchBenchmarkResult {
    double total_time_ms = 0.0;
    double avg_batch_time_ms = 0.0;
    double query_preprocess_ms = 0.0;
    double coarse_search_ms = 0.0;
    double probe_metadata_ms = 0.0;
    double cpu_fine_ms = 0.0;
    double recall_at_1 = -1.0;
    double recall_at_5 = -1.0;
    double recall_at_10 = -1.0;
    std::vector<IVFSearchBatchTiming> batch_timings;
    std::vector<IVFSearchStageTiming> stage_timings;
    std::unordered_map<std::string, double> numeric_fields;
    std::unordered_map<std::string, std::string> string_fields;
};
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** 数据集名称（字符串，包含数据集类型和大小信息） */
#define DATASET_NAME_MAX_LEN 64
#define CPU_FINE_COMBO_NAME_MAX_LEN 64

typedef enum IVFCoarseL2TopKPolicy {
    IVF_COARSE_L2_TOPK_WARPSORT = 0,
    IVF_COARSE_L2_TOPK_TILE = 1,
    IVF_COARSE_L2_TOPK_CUB_TILE = 2
} IVFCoarseL2TopKPolicy;

typedef enum IVFSearchBenchmarkMode {
    IVF_SEARCH_BENCHMARK_FULL = 0,      /* 计时 + recall，结果仅通过 IVFSearchBenchmarkResult 返回 */
    IVF_SEARCH_BENCHMARK_TIME_ONLY = 1, /* 只保留 SearchBenchmark 计时，不算 recall */
    IVF_SEARCH_BENCHMARK_DISABLED = 2   /* 完全不创建 SearchBenchmark */
} IVFSearchBenchmarkMode;

typedef enum CpuFineClusterMetadataMode {
    CPU_FINE_CLUSTER_METADATA_SCRATCH = 0,
    CPU_FINE_CLUSTER_METADATA_FULL = 1,
    CPU_FINE_CLUSTER_METADATA_COMPACT = 2
} CpuFineClusterMetadataMode;

/** ivf_search 的维度/规模参数 */
typedef struct IVFSearchArg {
    int n_query;
    int query_batch_size;
    int n_dim;
    int n_total_clusters;
    int n_total_vectors;
    int n_probes;
    int k;
    int distance_mode;   /* DistanceType：L2_DISTANCE / COSINE_DISTANCE */
    char cpu_fine_combo_name[CPU_FINE_COMBO_NAME_MAX_LEN];
    int max_probe_slots;
    bool fp16_coarse;
    int benchmark_mode;  /* IVFSearchBenchmarkMode */
    int recall_method;   /* IVFRecallMethod */
    bool cpu_batch_pipeline_overlap;
    char dataset_name[DATASET_NAME_MAX_LEN];
} IVFSearchArg;

/** IVFFlat 粗筛上下文：只管理 coarse 阶段所需资源 */
typedef struct IVFFlatCoarseCtx {
    /* host inputs/outputs */
    const int* h_cluster_sizes;
    const float* h_cluster_centers;
    const float* h_queries;
    const uint8_t* h_queries_u8;
    idx_t** h_coarse_index;
    float** h_coarse_dist;
    float* h_topk_dist_out;
    idx_t* h_topk_index_out;
    int current_n_querys;
    int coarse_sub_batch_size;

    /* device + streams */
    int* d_cluster_size;
    float* d_cluster_centers;
    __half* d_cluster_centers_fp16;
    int* d_probe_vector_offset;
    int* d_probe_vector_offset_compact;
    float* d_cluster_centers_norm;
    __half* d_cluster_centers_norm_fp16;
    int* d_cluster_query_count[2];
    int* d_cluster_write_pos[2];
    int* d_pool_cluster_offset[2];
    int* d_cluster_query_data[2];
    int* d_active_cluster_ids[2];
    int* d_active_cluster_count[2];
    int* d_cluster_to_active_pos[2];
    int* d_compact_cluster_query_count[2];
    int* d_compact_cluster_query_offset[2];
    int* d_compact_cluster_write_pos[2];
    int* d_compact_cluster_query_data[2];
    idx_t* d_pool_topk_tmp[2];
    float* d_pool_topk_dist[2];
    idx_t* d_pool_topk_index[2];
    float* d_pool_query_batch[2];
    __half* d_pool_query_fp16[2];
    float* d_pool_query_norm[2];
    __half* d_pool_query_norm_fp16[2];
    float* d_pool_top_nprobe_dist[2];
    float* d_tile_top_nprobe_dist[2];
    float* d_pool_inner_product[2];
    float* d_coarse_l2_tile_topk_scratch_dist[2];
    idx_t* d_top_nprobe_index[2];
    idx_t* d_tile_top_nprobe_index[2];
    idx_t* d_coarse_l2_tile_topk_scratch_index[2];
    int coarse_cluster_tile_size;
    int coarse_l2_topk_policy;
    int n_padded_cache;
    cublasHandle_t cublas_handle;
    cudaStream_t stream_0;
    cudaStream_t stream_1;
    cudaEvent_t ev_coarse_done[2];
    cudaEvent_t ev_fine_done;
    double debug_coarse_gemm_ms;
    double debug_coarse_topk_ms;
    raft::resources* cuvs_res;
} IVFFlatCoarseCtx;

/** IVFFlat 精筛上下文：只管理 CPU fine 所需资源 */
typedef struct IVFFlatFineCtx {
    const int* h_cluster_sizes;
    const float* h_queries;
    const uint8_t* h_queries_u8;
    float* h_topk_dist_out;
    idx_t* h_topk_index_out;
    const float* h_cluster_vectors;
    const float* h_cluster_vectors_aosoa;
    const uint8_t* h_cluster_vectors_u8;
    const idx_t* h_reordered_indices;
    const float* h_cluster_centers;
    float* h_cluster_norm;
    const long long* h_cluster_offsets_aosoa_ll;
    int h_cluster_aosoa_tile;

    int* h_cluster_offsets;
    idx_t* h_top_nprobe_batch;
    int* h_topk_local_idx_batch;
    int* h_cluster_query_offset_batch;
    int* h_cluster_query_data_batch;
    int* h_active_cluster_ids_batch;
    int h_active_cluster_count_batch;
    int* h_numa_cluster_boundaries;
    int h_numa_cluster_boundary_count;
    int h_use_compact_metadata;
    long long* h_cluster_offsets_ll;
    uint8_t* h_query_u8_tmp;
    float* h_thread_dists;
    int* h_thread_idxs;
    int* h_thread_sizes;
    uint8_t* h_thread_touched;
    size_t h_thread_topk_capacity;
    size_t h_thread_query_capacity;
#ifdef __cplusplus
    const insituann::cpu_fine::CpuFineKernelCombo* cached_combo;
    insituann::cpu_fine::CpuIvfStorageView cached_storage_view;
    insituann::cpu_fine::CpuFineQueryPrepareFn cached_query_prepare;
    insituann::cpu_fine::CpuFineClusterDynamicFn cached_cluster_runner;
#else
    const void* cached_combo;
    void* cached_query_prepare;
    void* cached_cluster_runner;
#endif
    int cached_cluster_metadata_mode;
} IVFFlatFineCtx;

/** IVFPQ 精筛上下文（结构先定义，逻辑后续接入） */
typedef struct IVFPQFineCtx {
    const uint8_t* h_pq_codes;
    const float* h_pq_codebook;
    const float* h_base_fp32;
    const float* h_queries_fp32;
    int pq_M;
    int pq_K;
    int pq_rerank_n;
    int pq_use_float_rerank;
} IVFPQFineCtx;

/** 顶层搜索上下文 */
typedef struct IVFSearchCtx {
    IVFSearchArg arg;
    IVFFlatCoarseCtx flat_coarse;
    IVFFlatFineCtx flat_fine;
    IVFPQFineCtx pq_fine;
} IVFSearchCtx;

inline void ivf_search_ctx_zero(IVFSearchCtx* ctx) {
    if (!ctx) return;
    std::memset(ctx, 0, sizeof(IVFSearchCtx));
}

inline void ivf_search_flat_coarse_free_all(IVFFlatCoarseCtx* ctx) {
    if (!ctx) return;
#define FREE_DEVICE(p) do { if ((ctx)->p) { cudaFree((ctx)->p); (ctx)->p = nullptr; } } while(0)
    FREE_DEVICE(d_cluster_size);
    FREE_DEVICE(d_cluster_centers);
    FREE_DEVICE(d_cluster_centers_fp16);
    FREE_DEVICE(d_probe_vector_offset);
    FREE_DEVICE(d_probe_vector_offset_compact);
    FREE_DEVICE(d_cluster_centers_norm);
    FREE_DEVICE(d_cluster_centers_norm_fp16);
    FREE_DEVICE(d_cluster_query_count[0]);
    FREE_DEVICE(d_cluster_query_count[1]);
    FREE_DEVICE(d_cluster_write_pos[0]);
    FREE_DEVICE(d_cluster_write_pos[1]);
    FREE_DEVICE(d_pool_cluster_offset[0]);
    FREE_DEVICE(d_pool_cluster_offset[1]);
    FREE_DEVICE(d_cluster_query_data[0]);
    FREE_DEVICE(d_cluster_query_data[1]);
    FREE_DEVICE(d_active_cluster_ids[0]);
    FREE_DEVICE(d_active_cluster_ids[1]);
    FREE_DEVICE(d_active_cluster_count[0]);
    FREE_DEVICE(d_active_cluster_count[1]);
    FREE_DEVICE(d_cluster_to_active_pos[0]);
    FREE_DEVICE(d_cluster_to_active_pos[1]);
    FREE_DEVICE(d_compact_cluster_query_count[0]);
    FREE_DEVICE(d_compact_cluster_query_count[1]);
    FREE_DEVICE(d_compact_cluster_query_offset[0]);
    FREE_DEVICE(d_compact_cluster_query_offset[1]);
    FREE_DEVICE(d_compact_cluster_write_pos[0]);
    FREE_DEVICE(d_compact_cluster_write_pos[1]);
    FREE_DEVICE(d_compact_cluster_query_data[0]);
    FREE_DEVICE(d_compact_cluster_query_data[1]);
    FREE_DEVICE(d_pool_topk_tmp[0]);
    FREE_DEVICE(d_pool_topk_tmp[1]);
    FREE_DEVICE(d_pool_topk_dist[0]);
    FREE_DEVICE(d_pool_topk_dist[1]);
    FREE_DEVICE(d_pool_topk_index[0]);
    FREE_DEVICE(d_pool_topk_index[1]);
    FREE_DEVICE(d_pool_query_batch[0]);
    FREE_DEVICE(d_pool_query_batch[1]);
    FREE_DEVICE(d_pool_query_fp16[0]);
    FREE_DEVICE(d_pool_query_fp16[1]);
    FREE_DEVICE(d_pool_query_norm[0]);
    FREE_DEVICE(d_pool_query_norm[1]);
    FREE_DEVICE(d_pool_query_norm_fp16[0]);
    FREE_DEVICE(d_pool_query_norm_fp16[1]);
    FREE_DEVICE(d_pool_top_nprobe_dist[0]);
    FREE_DEVICE(d_pool_top_nprobe_dist[1]);
    FREE_DEVICE(d_tile_top_nprobe_dist[0]);
    FREE_DEVICE(d_tile_top_nprobe_dist[1]);
    FREE_DEVICE(d_pool_inner_product[0]);
    FREE_DEVICE(d_pool_inner_product[1]);
    FREE_DEVICE(d_coarse_l2_tile_topk_scratch_dist[0]);
    FREE_DEVICE(d_coarse_l2_tile_topk_scratch_dist[1]);
    FREE_DEVICE(d_top_nprobe_index[0]);
    FREE_DEVICE(d_top_nprobe_index[1]);
    FREE_DEVICE(d_tile_top_nprobe_index[0]);
    FREE_DEVICE(d_tile_top_nprobe_index[1]);
    FREE_DEVICE(d_coarse_l2_tile_topk_scratch_index[0]);
    FREE_DEVICE(d_coarse_l2_tile_topk_scratch_index[1]);
#undef FREE_DEVICE
    if (ctx->stream_0) { cudaStreamDestroy(ctx->stream_0); ctx->stream_0 = 0; }
    if (ctx->stream_1) { cudaStreamDestroy(ctx->stream_1); ctx->stream_1 = 0; }
    if (ctx->cublas_handle) { cublasDestroy(ctx->cublas_handle); ctx->cublas_handle = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (ctx->ev_coarse_done[i]) { cudaEventDestroy(ctx->ev_coarse_done[i]); ctx->ev_coarse_done[i] = 0; }
    }
    if (ctx->ev_fine_done) { cudaEventDestroy(ctx->ev_fine_done); ctx->ev_fine_done = 0; }
    if (ctx->cuvs_res) { ivfflat_search_delete_cuvs_res(ctx->cuvs_res); ctx->cuvs_res = nullptr; }
}

inline void ivf_search_flat_fine_free_all(IVFFlatFineCtx* ctx) {
    if (!ctx) return;
    if (ctx->h_cluster_norm) {
        ctx->h_cluster_norm = nullptr;
    }
    if (ctx->h_cluster_offsets) {
        cudaFreeHost(ctx->h_cluster_offsets);
        ctx->h_cluster_offsets = nullptr;
    }
    if (ctx->h_top_nprobe_batch) {
        cudaFreeHost(ctx->h_top_nprobe_batch);
        ctx->h_top_nprobe_batch = nullptr;
    }
    if (ctx->h_topk_local_idx_batch) {
        std::free(ctx->h_topk_local_idx_batch);
        ctx->h_topk_local_idx_batch = nullptr;
    }
    if (ctx->h_cluster_query_offset_batch) {
        cudaFreeHost(ctx->h_cluster_query_offset_batch);
        ctx->h_cluster_query_offset_batch = nullptr;
    }
    if (ctx->h_cluster_query_data_batch) {
        cudaFreeHost(ctx->h_cluster_query_data_batch);
        ctx->h_cluster_query_data_batch = nullptr;
    }
    if (ctx->h_active_cluster_ids_batch) {
        cudaFreeHost(ctx->h_active_cluster_ids_batch);
        ctx->h_active_cluster_ids_batch = nullptr;
    }
    ctx->h_active_cluster_count_batch = 0;
    if (ctx->h_numa_cluster_boundaries) {
        std::free(ctx->h_numa_cluster_boundaries);
        ctx->h_numa_cluster_boundaries = nullptr;
    }
    ctx->h_numa_cluster_boundary_count = 0;
    ctx->h_use_compact_metadata = 0;
    if (ctx->h_cluster_offsets_ll) {
        std::free(ctx->h_cluster_offsets_ll);
        ctx->h_cluster_offsets_ll = nullptr;
    }
    ctx->h_cluster_offsets_aosoa_ll = nullptr;
    ctx->h_cluster_aosoa_tile = 0;
    if (ctx->h_query_u8_tmp) {
        std::free(ctx->h_query_u8_tmp);
        ctx->h_query_u8_tmp = nullptr;
    }
    if (ctx->h_thread_dists) {
        std::free(ctx->h_thread_dists);
        ctx->h_thread_dists = nullptr;
    }
    if (ctx->h_thread_idxs) {
        std::free(ctx->h_thread_idxs);
        ctx->h_thread_idxs = nullptr;
    }
    if (ctx->h_thread_sizes) {
        std::free(ctx->h_thread_sizes);
        ctx->h_thread_sizes = nullptr;
    }
    if (ctx->h_thread_touched) {
        std::free(ctx->h_thread_touched);
        ctx->h_thread_touched = nullptr;
    }
    ctx->h_thread_topk_capacity = 0;
    ctx->h_thread_query_capacity = 0;
    ctx->cached_combo = nullptr;
    ctx->cached_storage_view = {};
    ctx->cached_query_prepare = nullptr;
    ctx->cached_cluster_runner = nullptr;
    ctx->cached_cluster_metadata_mode = CPU_FINE_CLUSTER_METADATA_SCRATCH;
}

inline void ivf_search_ctx_free_all(IVFSearchCtx* ctx) {
    if (!ctx) return;
    ivf_search_flat_fine_free_all(&ctx->flat_fine);
    ivf_search_flat_coarse_free_all(&ctx->flat_coarse);
}

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <stdexcept>
#define CUDA_CTX_ERROR(ctx, msg) do { ivf_search_flat_coarse_free_all(&(ctx)); throw std::runtime_error(msg); } while(0)
#endif

#endif /* INSITUANN_IVF_SEARCH_CTX_H */
