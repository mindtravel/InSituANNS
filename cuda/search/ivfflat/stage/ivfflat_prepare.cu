#ifndef _LIMITS_H_
#define _LIMITS_H_
#endif
#include <limits.h>
#include "utils/pch.h"
#include "search/ivfflat/ivfflat_search.cuh"
#include "search/ivfflat/stage/ivfflat_stages.cuh"
#include "search/kernels/fine/cpu_fine/dispatch/cpu_ivf_kernel_combos.h"
#include "search/kernels/fine/cpu_fine/executor/cpu_fine_query_prepare.h"
#include "search/kernels/fine/cpu_fine/types/cpu_ivf_storage_aosoa.h"
#include "search/ivfflat/pipeline/ivf_cpu_compact_metadata.h"
#include "search/kernels/coarse/topk/coarse_l2_topk_policy.h"
#include "search/kernels/coarse/topk/coarse_l2_tile_topk.cuh"
#include "l2norm/l2norm.cuh"
#include "l2norm/l2norm_fp16.cuh"
#include "quantization/linear/prepare_fp16_host.h"
#include "utils/cudatimer.h"
#include "utils/utils.cuh"
#include "utils/check_cuda_error.cuh"
#include "cpu/utils/cpu_affinity.h"
#include "cpu/utils/numa_cluster_owner.h"

#include <raft/core/resources.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

/** 将每个 cluster size 向上取整到 32 的倍数（与 cuvs kIndexGroupSize 一致，用于 interleaved 时 probe_vector_offset） */
__global__ void round_up_to_interleaved_group_kernel(
    const int* __restrict__ d_in,
    int* __restrict__ d_out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int v = static_cast<int>(d_in[i]);
        d_out[i] = ((v + 31) / 32) * 32;
    }
}

static int choose_coarse_sub_batch_size(
    int requested_batch_size,
    int n_total_clusters,
    int n_probes,
    int dim)
{
    if (requested_batch_size <= 0) return requested_batch_size;

    constexpr long long kGiB = 1024LL * 1024 * 1024;
    constexpr long long kMaxGemmElems = 1900000000LL;
    constexpr int kAlign = 32;

    size_t gpu_free = 0, gpu_total = 0;
    if (cudaMemGetInfo(&gpu_free, &gpu_total) != cudaSuccess) {
        return requested_batch_size;
    }

    const long long headroom = std::max(4LL * kGiB, (long long)gpu_total / 8);
    long long usable = (long long)gpu_free - headroom;
    if (usable < (long long)gpu_free / 5) usable = (long long)gpu_free / 5;
    usable = usable * 9 / 10;

    const long long bytes_per_query =
        (long long)n_total_clusters * sizeof(float) +
        (long long)n_probes * (sizeof(float) + sizeof(idx_t)) +
        (long long)dim * sizeof(float) +
        4096;
    int max_sub_mem = (int)std::min(
        (long long)requested_batch_size,
        usable / std::max(bytes_per_query, 1LL));
    int max_sub_int = (int)(kMaxGemmElems / std::max(n_total_clusters, 1));
    int max_sub = std::min(max_sub_mem, max_sub_int);
    if (max_sub < 1) max_sub = 1;
    if (max_sub >= kAlign) max_sub = (max_sub / kAlign) * kAlign;
    if (max_sub < 1) max_sub = 1;

    if (max_sub < requested_batch_size) {
        std::fprintf(stderr,
                     "[ivfflat_prepare] coarse auto-tiling enabled: "
                     "coarse_sub_batch_size=%d (query_batch_size=%d, nlist=%d, nprobe=%d)\n",
                     max_sub, requested_batch_size, n_total_clusters, n_probes);
    }
    return max_sub;
}

static insituann::cpu_fine::CpuIvfStorageView prepare_cpu_fine_storage_view(
    CpuFineVectorLayout layout,
    const IVFSearchArg* arg,
    const IVFFlatFineCtx* fine)
{
    if (!fine->h_cluster_offsets_ll) {
        throw std::runtime_error("ivfflat_prepare: missing h_cluster_offsets_ll before storage view cache");
    }
    if (layout == CPU_FINE_LAYOUT_FP32_ROW_MAJOR) {
        if (!fine->h_cluster_vectors) {
            throw std::runtime_error("ivfflat_prepare: missing row-major cluster vectors");
        }
        return insituann::cpu_fine::make_fp32_row_major_storage(
            fine->h_cluster_vectors,
            fine->h_cluster_offsets_ll,
            fine->h_cluster_sizes,
            arg->n_dim,
            arg->n_total_clusters,
            arg->n_total_vectors);
    }
    if (layout == CPU_FINE_LAYOUT_FP32_AOSOA) {
        if (!fine->h_cluster_vectors_aosoa || !fine->h_cluster_offsets_aosoa_ll ||
            fine->h_cluster_aosoa_tile <= 0) {
            throw std::runtime_error("ivfflat_prepare: missing AoSoA vectors/offsets/tile");
        }
        return insituann::cpu_fine::make_fp32_aosoa_storage(
            fine->h_cluster_vectors_aosoa,
            fine->h_cluster_offsets_aosoa_ll,
            fine->h_cluster_offsets_ll,
            fine->h_cluster_sizes,
            fine->h_cluster_aosoa_tile,
            arg->n_dim,
            arg->n_total_clusters,
            arg->n_total_vectors);
    }
    if (layout == CPU_FINE_LAYOUT_U8_ROW_MAJOR) {
        if (!fine->h_cluster_vectors_u8) {
            throw std::runtime_error("ivfflat_prepare: missing u8 row-major vectors");
        }
        return insituann::cpu_fine::make_u8_row_major_storage(
            fine->h_cluster_vectors_u8,
            fine->h_cluster_offsets_ll,
            fine->h_cluster_sizes,
            arg->n_dim,
            arg->n_total_clusters,
            arg->n_total_vectors);
    }
    throw std::runtime_error("ivfflat_prepare: unsupported CPU fine vector layout");
}

static int choose_coarse_cluster_tile_size(
    int coarse_batch_size,
    int n_total_clusters,
    int n_probes)
{
    if (coarse_batch_size <= 0 || n_total_clusters <= 0) return n_total_clusters;

    constexpr long long kGiB = 1024LL * 1024 * 1024;
    constexpr long long kMaxGemmElems = 1900000000LL;
    constexpr int kAlign = 256;

    size_t gpu_free = 0, gpu_total = 0;
    if (cudaMemGetInfo(&gpu_free, &gpu_total) != cudaSuccess) {
        return n_total_clusters;
    }

    const long long headroom = std::max(4LL * kGiB, (long long)gpu_total / 8);
    long long usable = (long long)gpu_free - headroom;
    if (usable < (long long)gpu_free / 5) usable = (long long)gpu_free / 5;
    usable = usable * 9 / 10;

    // GEMM output dominates. cuVS large-k path may also allocate a rowwise index
    // matrix, so budget for both float distances and idx_t indices.
    const long long bytes_per_cluster =
        (long long)coarse_batch_size * (sizeof(float) + sizeof(idx_t));
    int max_tile_mem = (int)std::min(
        (long long)n_total_clusters,
        usable / std::max(bytes_per_cluster, 1LL));
    int max_tile_int = (int)(kMaxGemmElems / std::max(coarse_batch_size, 1));
    int max_tile = std::min(max_tile_mem, max_tile_int);
    max_tile = std::max(max_tile, std::min(n_total_clusters, n_probes));
    if (max_tile >= kAlign) max_tile = (max_tile / kAlign) * kAlign;
    if (max_tile < n_probes) max_tile = n_probes;
    if (max_tile > n_total_clusters) max_tile = n_total_clusters;

    if (max_tile < n_total_clusters) {
        std::fprintf(stderr,
                     "[ivfflat_prepare] coarse cluster tiling enabled: "
                     "coarse_cluster_tile_size=%d (nlist=%d, nprobe=%d)\n",
                     max_tile, n_total_clusters, n_probes);
    }
    return max_tile;
}

/**
 * Stage0 一次性准备：prefix sum、cluster center norm。
 */
void ivfflat_prepare(
    IVFSearchCtx* ctx
) {
    IVFFlatCoarseCtx* coarse = &ctx->flat_coarse;
    IVFFlatFineCtx* fine = &ctx->flat_fine;
    IVFSearchArg* arg = &ctx->arg;

    const int n_query = arg->n_query;
    const int n_total_clusters = arg->n_total_clusters;
    const int n_probes = arg->n_probes;
    const int k = arg->k;
    const int max_batch   = arg->query_batch_size;
    const int dim         = arg->n_dim;
    const int max_cpu_threads = insituann::resolve_cpu_fine_thread_count();
    if (coarse->coarse_sub_batch_size <= 0) {
        coarse->coarse_sub_batch_size = choose_coarse_sub_batch_size(
            max_batch, n_total_clusters, n_probes, dim);
    } else {
        coarse->coarse_sub_batch_size = std::min(coarse->coarse_sub_batch_size, max_batch);
    }
    const int coarse_max_batch = coarse->coarse_sub_batch_size;
    const int max_pairs   = max_batch * arg->n_probes;
    const int max_entries = max_pairs;
    const auto* cpu_fine_combo = insituann::cpu_fine::resolve_cpu_fine_combo_ptr_or_throw(
        arg->cpu_fine_combo_name, arg->dataset_name);
    if (!insituann::cpu_fine::cpu_fine_combo_supported_by_host(*cpu_fine_combo)) {
        throw std::runtime_error("ivfflat_prepare: selected CPU fine combo is not supported by this host");
    }
    fine->cached_combo = cpu_fine_combo;
    const bool can_use_metadata = coarse->coarse_sub_batch_size >= max_batch;
    const bool compact_metadata_capable = cpu_fine_combo->cluster_compact_metadata != nullptr;
    fine->h_use_compact_metadata =
        (can_use_metadata && ivf_cpu_should_use_compact_metadata(max_batch, n_probes, n_total_clusters,
                                                                 compact_metadata_capable)) ? 1 : 0;
    if (!can_use_metadata) {
        fine->cached_cluster_runner = cpu_fine_combo->cluster_scratch;
        fine->cached_cluster_metadata_mode = CPU_FINE_CLUSTER_METADATA_SCRATCH;
    } else if (fine->h_use_compact_metadata != 0) {
        fine->cached_cluster_runner = cpu_fine_combo->cluster_compact_metadata;
        fine->cached_cluster_metadata_mode = CPU_FINE_CLUSTER_METADATA_COMPACT;
    } else {
        fine->cached_cluster_runner = cpu_fine_combo->cluster_metadata;
        fine->cached_cluster_metadata_mode = CPU_FINE_CLUSTER_METADATA_FULL;
    }
    if (!fine->cached_cluster_runner) {
        throw std::runtime_error("ivfflat_prepare: selected CPU fine combo has no runner for prepared metadata mode");
    }
    const int max_topk    = max_batch * arg->k;
    constexpr long long kCoarseClusterTilingAutoElems = 512LL * 1024 * 1024;
    const bool use_coarse_cluster_tiling =
        (long long)max_batch * (long long)n_total_clusters >= kCoarseClusterTilingAutoElems;
    coarse->coarse_cluster_tile_size = (arg->fp16_coarse || !use_coarse_cluster_tiling)
        ? n_total_clusters
        : choose_coarse_cluster_tile_size(coarse_max_batch, n_total_clusters, n_probes);
    const int coarse_cluster_tile = coarse->coarse_cluster_tile_size;
    coarse->coarse_l2_topk_policy =
        insituann::coarse::choose_l2_topk_policy(coarse_max_batch, n_probes);

    if (n_query <= 0 || arg->n_dim <= 0 || n_total_clusters <= 0 || k <= 0) {
        fprintf(stderr, "[ERROR] ivfflat_prepare: 无效参数 - n_query=%d, n_dim=%d, n_total_clusters=%d, k=%d\n",
               n_query, arg->n_dim, n_total_clusters, k);
        throw std::invalid_argument("invalid ivf_search configuration");
    }
    if (arg->distance_mode != (int)L2_DISTANCE) {
        throw std::invalid_argument("ivfflat_prepare: cached CPU fine path only supports L2 distance");
    }
    if (!coarse->h_cluster_sizes) {
        fprintf(stderr, "[ERROR] ivfflat_prepare: h_cluster_sizes is null\n");
        throw std::invalid_argument("h_cluster_sizes must be provided");
    }

    // d_cluster_size 由 prepare 阶段分配（如果外部未提供）
    if (coarse->d_cluster_size == nullptr) {
        CUDA_CHECK(cudaMalloc(&coarse->d_cluster_size, (size_t)n_total_clusters * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(coarse->d_cluster_size, coarse->h_cluster_sizes,
                     (size_t)n_total_clusters * sizeof(int), cudaMemcpyHostToDevice));
    }

    if (n_probes <= 0 || n_probes > n_total_clusters) {
        fprintf(stderr, "[ERROR] ivfflat_prepare: 无效n_probes - n_probes=%d, n_total_clusters=%d\n",
               n_probes, n_total_clusters);
        throw std::invalid_argument("invalid n_probes");
    }

    cudaStream_t stream = coarse->stream_0 ? coarse->stream_0 : 0;

    const int ps = 0;  // prepare 阶段使用 slot 0

    CUDA_CHECK(cudaMalloc(&coarse->d_probe_vector_offset, (size_t)(n_total_clusters + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&coarse->d_probe_vector_offset_compact, (size_t)(n_total_clusters + 1) * sizeof(int)));
    CHECK_CUDA_ERRORS;

    // 先计算 prefix sum 得到 n_padded，以便分配大缓冲区
    // 计算 probe_vector_offset（cluster size 的 prefix sum，padded 到 32 的倍数）
    int* d_cluster_size_padded = nullptr;
    cudaMalloc(&d_cluster_size_padded, (size_t)(n_total_clusters + 1) * sizeof(int));
    dim3 block_round(256);
    dim3 grid_round((n_total_clusters + block_round.x - 1) / block_round.x);
    round_up_to_interleaved_group_kernel<<<grid_round, block_round, 0, stream>>>(
        coarse->d_cluster_size, d_cluster_size_padded, n_total_clusters);
    CUDA_LAUNCH_CHECK("round_up_to_interleaved_group_kernel");
    compute_prefix_sum(d_cluster_size_padded, coarse->d_probe_vector_offset, n_total_clusters, stream);
    CUDA_SYNC_CHECK(stream, "after compute_prefix_sum 1");
    // compact offset（非 padded）
    compute_prefix_sum(coarse->d_cluster_size, coarse->d_probe_vector_offset_compact, n_total_clusters, stream);
    CUDA_SYNC_CHECK(stream, "after compute_prefix_sum 2");

    // 获取 padded 总向量数并缓存（interleaved 布局需要）
    int n_padded = 0;
    CUDA_CHECK(cudaMemcpy(&n_padded, coarse->d_probe_vector_offset + n_total_clusters, sizeof(int), cudaMemcpyDeviceToHost));
    coarse->n_padded_cache = n_padded;

    // 预计算聚类前缀和到 host，避免每次搜索重复计算
    CUDA_CHECK(cudaMallocHost(&fine->h_cluster_offsets, (size_t)(n_total_clusters + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(fine->h_cluster_offsets, coarse->d_probe_vector_offset_compact,
                          (size_t)(n_total_clusters + 1) * sizeof(int), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMallocHost(&fine->h_top_nprobe_batch,
                              (size_t)max_batch * n_probes * sizeof(idx_t)));
    CUDA_CHECK(cudaMallocHost(&fine->h_cluster_query_offset_batch,
                              (size_t)(n_total_clusters + 1) * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&fine->h_cluster_query_data_batch,
                              (size_t)max_batch * n_probes * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&fine->h_active_cluster_ids_batch,
                              (size_t)max_batch * n_probes * sizeof(int)));
    fine->h_active_cluster_count_batch = 0;
    fine->h_topk_local_idx_batch = static_cast<int*>(
        std::malloc((size_t)max_batch * k * sizeof(int)));
    fine->h_cluster_offsets_ll = static_cast<long long*>(
        std::malloc((size_t)(n_total_clusters + 1) * sizeof(long long)));
    fine->h_query_u8_tmp = static_cast<uint8_t*>(
        std::malloc((size_t)max_batch * dim * sizeof(uint8_t)));
    fine->h_thread_topk_capacity = (size_t)max_cpu_threads * (size_t)max_batch * (size_t)k;
    fine->h_thread_query_capacity = (size_t)max_cpu_threads * (size_t)max_batch;
    fine->h_thread_dists = static_cast<float*>(
        std::malloc(fine->h_thread_topk_capacity * sizeof(float)));
    fine->h_thread_idxs = static_cast<int*>(
        std::malloc(fine->h_thread_topk_capacity * sizeof(int)));
    fine->h_thread_sizes = static_cast<int*>(
        std::malloc(fine->h_thread_query_capacity * sizeof(int)));
    fine->h_thread_touched = static_cast<uint8_t*>(
        std::malloc(fine->h_thread_query_capacity * sizeof(uint8_t)));
    const int numa_nodes_for_boundaries = std::max(1, std::min(insituann::get_numa_node_count(), max_cpu_threads));
    const std::vector<int> numa_boundaries = insituann::numa::build_cluster_owner_boundaries_by_counts(
        coarse->h_cluster_sizes, n_total_clusters, numa_nodes_for_boundaries);
    fine->h_numa_cluster_boundaries = static_cast<int*>(
        std::malloc(numa_boundaries.size() * sizeof(int)));
    fine->h_numa_cluster_boundary_count = static_cast<int>(numa_boundaries.size());
    if (fine->h_numa_cluster_boundaries) {
        std::memcpy(
            fine->h_numa_cluster_boundaries,
            numa_boundaries.data(),
            numa_boundaries.size() * sizeof(int));
    }
    if (!fine->h_topk_local_idx_batch ||
        !fine->h_cluster_offsets_ll || !fine->h_query_u8_tmp ||
        !fine->h_thread_dists || !fine->h_thread_idxs ||
        !fine->h_thread_sizes || !fine->h_thread_touched ||
        !fine->h_numa_cluster_boundaries) {
        throw std::bad_alloc();
    }
    for (int i = 0; i <= n_total_clusters; ++i) {
        fine->h_cluster_offsets_ll[i] = static_cast<long long>(fine->h_cluster_offsets[i]);
    }
    fine->cached_storage_view = prepare_cpu_fine_storage_view(cpu_fine_combo->layout, arg, fine);
    fine->cached_query_prepare = insituann::cpu_fine::query_prepare_for_layout(cpu_fine_combo->layout);
    if (!fine->cached_query_prepare) {
        throw std::runtime_error("ivfflat_prepare: selected CPU fine combo has no query prepare function");
    }

    cudaFree(d_cluster_size_padded);

    // device 内存池：按上界一次性分配，各 stage 直接使用
    // 双份 [2]：流水线模式下 slot 0/1 各用一份，粗筛和精筛可 overlap

    for (int s = 0; s < 2; ++s) {
        CUDA_CHECK(cudaMalloc(&coarse->d_cluster_query_count[s],     (size_t)(n_total_clusters + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_cluster_write_pos[s],        (size_t)(n_total_clusters + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_pool_cluster_offset[s],      (size_t)(n_total_clusters + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_cluster_query_data[s],       (size_t)max_entries * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_active_cluster_ids[s],       (size_t)n_total_clusters * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_active_cluster_count[s],     sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_cluster_to_active_pos[s],    (size_t)n_total_clusters * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_compact_cluster_query_count[s],  (size_t)n_total_clusters * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_compact_cluster_query_offset[s], (size_t)(n_total_clusters + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_compact_cluster_write_pos[s],    (size_t)n_total_clusters * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_compact_cluster_query_data[s],   (size_t)max_entries * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coarse->d_pool_topk_tmp[s],           (size_t)max_topk * sizeof(idx_t)));
        CUDA_CHECK(cudaMalloc(&coarse->d_pool_topk_dist[s],          (size_t)max_batch * k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&coarse->d_pool_topk_index[s],        (size_t)max_batch * k * sizeof(idx_t)));

        CUDA_CHECK(cudaMalloc(&coarse->d_pool_top_nprobe_dist[s],    (size_t)coarse_max_batch * n_probes * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&coarse->d_top_nprobe_index[s], (size_t)coarse_max_batch * n_probes * sizeof(idx_t)));
        CUDA_CHECK(cudaMalloc(&coarse->d_tile_top_nprobe_dist[s],    (size_t)coarse_max_batch * n_probes * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&coarse->d_tile_top_nprobe_index[s],   (size_t)coarse_max_batch * n_probes * sizeof(idx_t)));
        CUDA_CHECK(cudaMalloc(&coarse->d_pool_inner_product[s],      (size_t)coarse_max_batch * coarse_cluster_tile * sizeof(float)));
        size_t l2_tile_topk_scratch = 0;
        if (coarse->coarse_l2_topk_policy == IVF_COARSE_L2_TOPK_TILE) {
            l2_tile_topk_scratch = insituann::coarse::l2_tile_topk_heap_scratch_elements(
                coarse_max_batch, n_total_clusters, n_probes);
        } else if (coarse->coarse_l2_topk_policy == IVF_COARSE_L2_TOPK_CUB_TILE) {
            l2_tile_topk_scratch = insituann::coarse::l2_tile_topk_cub_scratch_elements(
                coarse_max_batch, n_total_clusters, n_probes);
        }
        if (l2_tile_topk_scratch > 0) {
            CUDA_CHECK(cudaMalloc(&coarse->d_coarse_l2_tile_topk_scratch_dist[s],
                                  l2_tile_topk_scratch * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&coarse->d_coarse_l2_tile_topk_scratch_index[s],
                                  l2_tile_topk_scratch * sizeof(idx_t)));
        }

        CUDA_CHECK(cudaMalloc(&coarse->d_pool_query_batch[s],    (size_t)coarse_max_batch * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&coarse->d_pool_query_norm[s],      (size_t)coarse_max_batch * sizeof(float)));
    }

    CHECK_CUDA_ERRORS;

    // cublas handle 跨 batch 复用
    cublasStatus_t cublas_err = cublasCreate(&coarse->cublas_handle);
    if (cublas_err != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[ivfflat_prepare ERROR] cublasCreate failed: %d\n", cublas_err);
    }
    if (coarse->stream_0)
        cublasSetStream(coarse->cublas_handle, coarse->stream_0);

    // 分配并上传 cluster centers，计算 norm（用于粗筛）
    // 每次 prepare 都重新上传，不检查是否已经存在
    if (arg->fp16_coarse) {
        // FP16 路径：从 host 转换并上传
        if (coarse->h_cluster_centers == nullptr) {
            fprintf(stderr, "[ivfflat_prepare] ERROR: h_cluster_centers is nullptr!\n");
            fflush(stderr);
        }
        ivf::convert_fp32_to_fp16_upload(coarse->h_cluster_centers, n_total_clusters, dim, &coarse->d_cluster_centers_fp16);
        CUDA_CHECK(cudaMalloc(&coarse->d_cluster_centers_norm_fp16, (size_t)n_total_clusters * sizeof(__half)));
        compute_l2_norm_fp16_gpu(coarse->d_cluster_centers_fp16, coarse->d_cluster_centers_norm_fp16, n_total_clusters, dim, stream);
        CUDA_SYNC_CHECK(stream, "after compute_l2_norm_fp16_gpu for cluster_centers");
    } else {
        // 分配并上传
        CUDA_CHECK(cudaMalloc(&coarse->d_cluster_centers, (size_t)n_total_clusters * dim * sizeof(float)));
        cudaMemcpy(coarse->d_cluster_centers, coarse->h_cluster_centers, (size_t)n_total_clusters * dim * sizeof(float), cudaMemcpyHostToDevice);
        // 计算 norm
        CUDA_CHECK(cudaMalloc(&coarse->d_cluster_centers_norm, (size_t)n_total_clusters * sizeof(float)));
        compute_l2_norm_gpu(coarse->d_cluster_centers, coarse->d_cluster_centers_norm, n_total_clusters, dim, L2NORM_AUTO, stream);
        CUDA_SYNC_CHECK(stream, "after compute_l2_norm_gpu for cluster_centers");
    }

    /* 创建 cuVS resource（供批间复用） */
    if (!coarse->cuvs_res) {
        coarse->cuvs_res = new raft::resources();
    }
}
