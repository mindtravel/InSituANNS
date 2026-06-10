#ifndef INSITUANN_SEARCH_COARSE_STAGE_RUNNER_CUH
#define INSITUANN_SEARCH_COARSE_STAGE_RUNNER_CUH

#include "utils/pch.h"
#include "search/kernels/coarse/stage/coarse_fp16.cuh"
#include "search/kernels/coarse/topk/coarse_l2_topk_policy.h"
#include "search/kernels/coarse/topk/coarse_l2_tile_topk.cuh"
#include "search/kernels/coarse/topk/coarse_tiling_topk.cuh"
#include "search/kernels/coarse/fusion/fusion_dist_topk.cuh"
#include "utils/check_cuda_error.cuh"
#include "utils/cuda_fill.cuh"

#include <algorithm>
#include <cfloat>
#include <stdexcept>

namespace raft { class resources; }

namespace insituann::coarse {

struct CoarseStageRunArgs {
    bool fp16_coarse = false;
    int distance_mode = 0;
    int n_query = 0;
    int dim = 0;
    int nlist = 0;
    int nprobe = 0;
    int cluster_tile_size = 0;
    int l2_topk_policy = IVF_COARSE_L2_TOPK_WARPSORT;

    const float* d_query = nullptr;
    const __half* d_query_fp16 = nullptr;
    const float* d_query_norm = nullptr;
    const __half* d_query_norm_fp16 = nullptr;
    const float* d_cluster_centers = nullptr;
    const __half* d_cluster_centers_fp16 = nullptr;
    const float* d_cluster_centers_norm = nullptr;
    const __half* d_cluster_centers_norm_fp16 = nullptr;

    float* d_inner_product = nullptr;
    float* d_top_nprobe_dist = nullptr;
    idx_t* d_top_nprobe_index = nullptr;
    float* d_tile_top_nprobe_dist = nullptr;
    idx_t* d_tile_top_nprobe_index = nullptr;
    float* d_l2_topk_scratch_dist = nullptr;
    idx_t* d_l2_topk_scratch_index = nullptr;

    cublasHandle_t cublas_handle = nullptr;
    cudaStream_t stream = 0;
    raft::resources* cuvs_res = nullptr;
};

struct CoarseStageTiming {
    double init_topk_ms = 0.0;
    double tile_fill_ms = 0.0;
    double gemm_ms = 0.0;
    double topk_ms = 0.0;
    double merge_ms = 0.0;
};

inline double coarse_elapsed_event_ms(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    return static_cast<double>(ms);
}

inline void run_l2_topk_policy(
    const CoarseStageRunArgs& a,
    const float* d_cluster_norm,
    int n_clusters,
    int k,
    float* d_out_dist,
    idx_t* d_out_index)
{
    bool topk_done = false;
    switch (a.l2_topk_policy) {
        case IVF_COARSE_L2_TOPK_TILE:
            topk_done = insituann::coarse::l2_tile_topk_heap(
                a.d_inner_product,
                a.d_query_norm,
                d_cluster_norm,
                a.n_query,
                n_clusters,
                k,
                d_out_dist,
                d_out_index,
                a.d_l2_topk_scratch_dist,
                a.d_l2_topk_scratch_index,
                a.stream);
            if (!topk_done) {
                throw std::runtime_error("coarse L2 tile topk policy is unsupported for this search task");
            }
            break;
        case IVF_COARSE_L2_TOPK_CUB_TILE:
            topk_done = insituann::coarse::l2_tile_topk_cub(
                a.d_inner_product,
                a.d_query_norm,
                d_cluster_norm,
                a.n_query,
                n_clusters,
                k,
                d_out_dist,
                d_out_index,
                a.d_l2_topk_scratch_dist,
                a.d_l2_topk_scratch_index,
                a.stream);
            if (!topk_done) {
                throw std::runtime_error("coarse L2 cub tile topk policy is unsupported for this search task");
            }
            break;
        case IVF_COARSE_L2_TOPK_WARPSORT:
            insituann::fusion_dist_topk_warpsort::fusion_l2_topk_warpsort<float, idx_t>(
                a.d_query_norm,
                d_cluster_norm,
                a.d_inner_product,
                a.n_query,
                n_clusters,
                k,
                d_out_dist,
                d_out_index,
                true,
                a.stream,
                a.cuvs_res);
            break;
        default:
            throw std::runtime_error("unknown coarse L2 topk policy");
    }
}

inline void run_coarse_stage(const CoarseStageRunArgs& a, CoarseStageTiming* timing = nullptr) {
    if (a.n_query <= 0 || a.dim <= 0 || a.nlist <= 0 || a.nprobe <= 0) {
        throw std::invalid_argument("run_coarse_stage: invalid shape");
    }
    if (!a.cublas_handle || !a.d_inner_product || !a.d_top_nprobe_dist || !a.d_top_nprobe_index) {
        throw std::invalid_argument("run_coarse_stage: missing required workspace");
    }

    if (a.fp16_coarse) {
        coarse_stage_fp16(
            a.d_query_fp16,
            a.d_cluster_centers_fp16,
            a.d_query_norm_fp16,
            a.d_cluster_centers_norm_fp16,
            a.n_query,
            a.dim,
            a.nlist,
            a.nprobe,
            a.d_top_nprobe_dist,
            a.d_top_nprobe_index,
            a.distance_mode,
            nullptr,
            nullptr,
            a.d_inner_product,
            a.cublas_handle,
            a.stream);
        return;
    }

    const int cluster_tile_size = a.cluster_tile_size > 0 ? a.cluster_tile_size : a.nlist;
    const bool use_cluster_tiling = cluster_tile_size < a.nlist;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasSetStream(a.cublas_handle, a.stream);

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    if (timing) {
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));
    }

    if (!use_cluster_tiling) {
        if (timing) CUDA_CHECK(cudaEventRecord(ev_start, a.stream));
        cublasStatus_t st = cublasSgemm(
            a.cublas_handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            a.nlist,
            a.n_query,
            a.dim,
            &alpha,
            a.d_cluster_centers,
            a.dim,
            a.d_query,
            a.dim,
            &beta,
            a.d_inner_product,
            a.nlist);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("run_coarse_stage: full cublasSgemm failed");
        }
        CUDA_LAUNCH_CHECK("run_coarse_stage full cublasSgemm");
        if (timing) {
            CUDA_CHECK(cudaEventRecord(ev_stop, a.stream));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            timing->gemm_ms += coarse_elapsed_event_ms(ev_start, ev_stop);
        }

        if (timing) CUDA_CHECK(cudaEventRecord(ev_start, a.stream));
        if ((DistanceType)a.distance_mode == COSINE_DISTANCE) {
            insituann::fusion_dist_topk_warpsort::fusion_cos_topk_warpsort<float, idx_t>(
                a.d_query_norm,
                a.d_cluster_centers_norm,
                a.d_inner_product,
                a.n_query,
                a.nlist,
                a.nprobe,
                a.d_top_nprobe_dist,
                a.d_top_nprobe_index,
                true,
                a.stream,
                a.cuvs_res);
        } else if ((DistanceType)a.distance_mode == L2_DISTANCE) {
            run_l2_topk_policy(
                a,
                a.d_cluster_centers_norm,
                a.nlist,
                a.nprobe,
                a.d_top_nprobe_dist,
                a.d_top_nprobe_index);
        } else {
            throw std::runtime_error("run_coarse_stage: unsupported distance mode");
        }
        if (timing) {
            CUDA_CHECK(cudaEventRecord(ev_stop, a.stream));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            timing->topk_ms += coarse_elapsed_event_ms(ev_start, ev_stop);
        }
    } else {
        dim3 fill_block(256);
        dim3 fill_grid((a.n_query * a.nprobe + fill_block.x - 1) / fill_block.x);
        if (timing) CUDA_CHECK(cudaEventRecord(ev_start, a.stream));
        fill_kernel<<<fill_grid, fill_block, 0, a.stream>>>(
            a.d_top_nprobe_dist, FLT_MAX, a.n_query * a.nprobe);
        insituann::cuda_utils::launch_fill_value(
            a.d_top_nprobe_index, (idx_t)-1, a.n_query * a.nprobe, a.stream);
        CUDA_LAUNCH_CHECK("run_coarse_stage fill top-nprobe");
        if (timing) {
            CUDA_CHECK(cudaEventRecord(ev_stop, a.stream));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            timing->init_topk_ms += coarse_elapsed_event_ms(ev_start, ev_stop);
        }

        for (int cluster_start = 0; cluster_start < a.nlist; cluster_start += cluster_tile_size) {
            const int tile_len = std::min(cluster_tile_size, a.nlist - cluster_start);
            const int tile_k = std::min(a.nprobe, tile_len);
            const float* d_cluster_centers = a.d_cluster_centers + (size_t)cluster_start * a.dim;
            const float* d_cluster_norm = a.d_cluster_centers_norm + cluster_start;

            dim3 tile_fill_grid((a.n_query * tile_k + fill_block.x - 1) / fill_block.x);
            if (timing) CUDA_CHECK(cudaEventRecord(ev_start, a.stream));
            fill_kernel<<<tile_fill_grid, fill_block, 0, a.stream>>>(
                a.d_tile_top_nprobe_dist, FLT_MAX, a.n_query * tile_k);
            insituann::cuda_utils::launch_fill_value(
                a.d_tile_top_nprobe_index, (idx_t)-1, a.n_query * tile_k, a.stream);
            CUDA_LAUNCH_CHECK("run_coarse_stage fill tile topk");
            if (timing) {
                CUDA_CHECK(cudaEventRecord(ev_stop, a.stream));
                CUDA_CHECK(cudaEventSynchronize(ev_stop));
                timing->tile_fill_ms += coarse_elapsed_event_ms(ev_start, ev_stop);
            }

            if (timing) CUDA_CHECK(cudaEventRecord(ev_start, a.stream));
            cublasStatus_t st = cublasSgemm(
                a.cublas_handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                tile_len,
                a.n_query,
                a.dim,
                &alpha,
                d_cluster_centers,
                a.dim,
                a.d_query,
                a.dim,
                &beta,
                a.d_inner_product,
                tile_len);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("run_coarse_stage: tiled cublasSgemm failed");
            }
            CUDA_LAUNCH_CHECK("run_coarse_stage tiled cublasSgemm");
            if (timing) {
                CUDA_CHECK(cudaEventRecord(ev_stop, a.stream));
                CUDA_CHECK(cudaEventSynchronize(ev_stop));
                timing->gemm_ms += coarse_elapsed_event_ms(ev_start, ev_stop);
            }

            if (timing) CUDA_CHECK(cudaEventRecord(ev_start, a.stream));
            if ((DistanceType)a.distance_mode == COSINE_DISTANCE) {
                insituann::fusion_dist_topk_warpsort::fusion_cos_topk_warpsort<float, idx_t>(
                    a.d_query_norm,
                    d_cluster_norm,
                    a.d_inner_product,
                    a.n_query,
                    tile_len,
                    tile_k,
                    a.d_tile_top_nprobe_dist,
                    a.d_tile_top_nprobe_index,
                    true,
                    a.stream,
                    a.cuvs_res);
            } else if ((DistanceType)a.distance_mode == L2_DISTANCE) {
                run_l2_topk_policy(
                    a,
                    d_cluster_norm,
                    tile_len,
                    tile_k,
                    a.d_tile_top_nprobe_dist,
                    a.d_tile_top_nprobe_index);
            } else {
                throw std::runtime_error("run_coarse_stage: unsupported distance mode");
            }
            if (timing) {
                CUDA_CHECK(cudaEventRecord(ev_stop, a.stream));
                CUDA_CHECK(cudaEventSynchronize(ev_stop));
                timing->topk_ms += coarse_elapsed_event_ms(ev_start, ev_stop);
            }

            if (timing) CUDA_CHECK(cudaEventRecord(ev_start, a.stream));
            insituann::coarse::add_cluster_tile_offset(
                a.d_tile_top_nprobe_index, a.n_query, tile_k, cluster_start, a.stream);
            insituann::coarse::merge_tile_topk(
                a.d_top_nprobe_dist,
                a.d_top_nprobe_index,
                a.d_tile_top_nprobe_dist,
                a.d_tile_top_nprobe_index,
                a.n_query,
                a.nprobe,
                tile_k,
                a.stream);
            if (timing) {
                CUDA_CHECK(cudaEventRecord(ev_stop, a.stream));
                CUDA_CHECK(cudaEventSynchronize(ev_stop));
                timing->merge_ms += coarse_elapsed_event_ms(ev_start, ev_stop);
            }
        }
    }

    if (timing) {
        CUDA_CHECK(cudaEventDestroy(ev_start));
        CUDA_CHECK(cudaEventDestroy(ev_stop));
    }
    CHECK_CUDA_ERRORS;
}

}  // namespace insituann::coarse

#endif  // INSITUANN_SEARCH_COARSE_STAGE_RUNNER_CUH
