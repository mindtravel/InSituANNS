#ifndef INSITUANN_CUDA_CLUSTERING_KMEANS_FLASH_KMEANS_ASSIGN_V2_KERNEL_CUH
#define INSITUANN_CUDA_CLUSTERING_KMEANS_FLASH_KMEANS_ASSIGN_V2_KERNEL_CUH

#include "utils/pch.h"

#include <mma.h>

#include <limits>

namespace insituann {
namespace clustering {
namespace kmeans {

/**
 * Triton small-D FlashAssign translated to CUDA:
 *
 *   x_tile:     [BN, D]
 *   c_tile:     [D, BK]
 *   warp_cross: [warps, 16, 16] = x_subtile @ c_subtile
 *   dist:       x_sq[:,None] + c_sq[None,:] - 2 * cross_tile
 *   best:       online argmin over K tiles
 *
 * The block computes one [BN, BK] cross tile. It maps the tile to 16x16x8
 * TF32 WMMA micro-tiles, using 16 warps for BN=64, BK=64. This matches the
 * important structure of the Triton `tl.dot` path while keeping the global
 * N x K distance matrix materialization-free.
 */
template <int BN, int BK, int KTILE>
__global__ void flash_assign_l2_v2_wmma_kernel(
    const float* __restrict__ data,
    const float* __restrict__ centroids,
    const float* __restrict__ x_sq,
    const float* __restrict__ c_sq,
    int n,
    int k,
    int dim,
    int d_pad,
    idx_t* __restrict__ best_idx,
    float* __restrict__ best_dist)
{
    static_assert(BN % 16 == 0, "BN must be a multiple of WMMA_M=16");
    static_assert(BK % 16 == 0, "BK must be a multiple of WMMA_N=16");
    static_assert(KTILE == 8, "TF32 WMMA k tile is 8");

    using namespace nvcuda;

    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WARPS_M = BN / WMMA_M;
    constexpr int WARPS_N = BK / WMMA_N;
    constexpr int WARPS_PER_BLOCK = WARPS_M * WARPS_N;

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id - warp_m * WARPS_N;
    const int row_base = warp_m * WMMA_M;
    const int col_base = warp_n * WMMA_N;
    const int nbase = blockIdx.x * BN;

    extern __shared__ float smem[];
    float* x_tile = smem;                          // [BN, d_pad]
    float* c_tile = x_tile + (size_t)BN * d_pad;   // [d_pad, BK], row-major
    float* warp_cross = c_tile + (size_t)d_pad * BK; // [WARPS_PER_BLOCK, 16, 16]
    float* partial_min = warp_cross + (size_t)WARPS_PER_BLOCK * WMMA_M * WMMA_N; // [WARPS_PER_BLOCK, 16]
    float* x_sq_tile = partial_min + (size_t)WARPS_PER_BLOCK * WMMA_M; // [BN]
    float* c_sq_tile = x_sq_tile + BN;               // [BK]
    float* best_tile = c_sq_tile + BK;               // [BN]
    int* best_idx_tile = reinterpret_cast<int*>(best_tile + BN); // [BN]
    int* partial_idx = best_idx_tile + BN;            // [WARPS_PER_BLOCK, 16]

    for (int linear = tid; linear < BN * d_pad; linear += blockDim.x) {
        const int row = linear / d_pad;
        const int d = linear - row * d_pad;
        const int global_row = nbase + row;
        const float v = (d < dim && global_row < n)
            ? data[(size_t)global_row * dim + d]
            : 0.0f;
        x_tile[(size_t)row * d_pad + d] = v;
    }

    for (int row = tid; row < BN; row += blockDim.x) {
        const int global_row = nbase + row;
        x_sq_tile[row] = (global_row < n) ? x_sq[global_row] : 0.0f;
        best_tile[row] = std::numeric_limits<float>::max();
        best_idx_tile[row] = -1;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, KTILE, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, KTILE, wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, KTILE, float> acc_frag;

    for (int kbase = 0; kbase < k; kbase += BK) {
        for (int linear = tid; linear < d_pad * BK; linear += blockDim.x) {
            const int d = linear / BK;
            const int col = linear - d * BK;
            const int global_k = kbase + col;
            const float v = (d < dim && global_k < k)
                ? centroids[(size_t)global_k * dim + d]
                : 0.0f;
            c_tile[(size_t)d * BK + col] = v;
        }
        for (int col = tid; col < BK; col += blockDim.x) {
            const int global_k = kbase + col;
            c_sq_tile[col] = (global_k < k) ? c_sq[global_k] : 0.0f;
        }
        __syncthreads();

        if (warp_id < WARPS_PER_BLOCK) {
            wmma::fill_fragment(acc_frag, 0.0f);
            for (int dbase = 0; dbase < d_pad; dbase += KTILE) {
                wmma::load_matrix_sync(
                    a_frag,
                    x_tile + (size_t)row_base * d_pad + dbase,
                    d_pad);
                wmma::load_matrix_sync(
                    b_frag,
                    c_tile + (size_t)dbase * BK + col_base,
                    BK);
#pragma unroll
                for (int e = 0; e < a_frag.num_elements; ++e) {
                    a_frag.x[e] = wmma::__float_to_tf32(a_frag.x[e]);
                }
#pragma unroll
                for (int e = 0; e < b_frag.num_elements; ++e) {
                    b_frag.x[e] = wmma::__float_to_tf32(b_frag.x[e]);
                }
                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
            }

            wmma::store_matrix_sync(
                warp_cross + (size_t)warp_id * WMMA_M * WMMA_N,
                acc_frag,
                WMMA_N,
                wmma::mem_row_major);
        }
        __syncthreads();

        if (warp_id < WARPS_PER_BLOCK && lane < WMMA_M) {
            const int local_row = lane;
            const int row = row_base + local_row;
            float row_best = std::numeric_limits<float>::max();
            int row_idx = -1;
            for (int local_col = 0; local_col < WMMA_N; ++local_col) {
                const int col = col_base + local_col;
                const int global_k = kbase + col;
                if (global_k >= k) break;
                float dist = x_sq_tile[row] + c_sq_tile[col] -
                    2.0f * warp_cross[(size_t)warp_id * WMMA_M * WMMA_N +
                                       local_row * WMMA_N + local_col];
                dist = fmaxf(dist, 0.0f);
                if (dist < row_best) {
                    row_best = dist;
                    row_idx = global_k;
                }
            }
            const int partial_slot = warp_id * WMMA_M + local_row;
            partial_min[partial_slot] = row_best;
            partial_idx[partial_slot] = row_idx;
        }
        __syncthreads();

        for (int row = tid; row < BN; row += blockDim.x) {
            const int global_row = nbase + row;
            if (global_row >= n) continue;

            const int warp_m_for_row = row / WMMA_M;
            const int local_row = row - warp_m_for_row * WMMA_M;
            float tile_best = std::numeric_limits<float>::max();
            int tile_idx = -1;
            for (int wn = 0; wn < WARPS_N; ++wn) {
                const int warp_for_partial = warp_m_for_row * WARPS_N + wn;
                const int partial_slot = warp_for_partial * WMMA_M + local_row;
                const float dist = partial_min[partial_slot];
                if (dist < tile_best) {
                    tile_best = dist;
                    tile_idx = partial_idx[partial_slot];
                }
            }
            if (tile_best < best_tile[row]) {
                best_tile[row] = tile_best;
                best_idx_tile[row] = tile_idx;
            }
        }
        __syncthreads();
    }

    for (int row = tid; row < BN; row += blockDim.x) {
        const int global_row = nbase + row;
        if (global_row < n) {
            best_idx[global_row] = (idx_t)best_idx_tile[row];
            best_dist[global_row] = best_tile[row];
        }
    }
}

template <int BN, int BK, int KTILE>
__global__ void flash_assign_l2_v2_wmma_direct_kernel(
    const float* __restrict__ data,
    const float* __restrict__ centroids,
    const float* __restrict__ x_sq,
    const float* __restrict__ c_sq,
    int n,
    int k,
    int dim,
    idx_t* __restrict__ best_idx,
    float* __restrict__ best_dist)
{
    static_assert(BN % 16 == 0, "BN must be a multiple of WMMA_M=16");
    static_assert(BK % 16 == 0, "BK must be a multiple of WMMA_N=16");
    static_assert(KTILE == 8, "TF32 WMMA k tile is 8");

    using namespace nvcuda;

    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WARPS_M = BN / WMMA_M;
    constexpr int WARPS_N = BK / WMMA_N;
    constexpr int WARPS_PER_BLOCK = WARPS_M * WARPS_N;

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id - warp_m * WARPS_N;
    const int row_base = warp_m * WMMA_M;
    const int col_base = warp_n * WMMA_N;
    const int nbase = blockIdx.x * BN;

    extern __shared__ float smem[];
    float* warp_cross = smem; // [WARPS_PER_BLOCK, 16, 16]
    float* partial_min = warp_cross + (size_t)WARPS_PER_BLOCK * WMMA_M * WMMA_N;
    float* best_tile = partial_min + (size_t)WARPS_PER_BLOCK * WMMA_M;
    int* best_idx_tile = reinterpret_cast<int*>(best_tile + BN);
    int* partial_idx = best_idx_tile + BN;

    for (int row = tid; row < BN; row += blockDim.x) {
        const int global_row = nbase + row;
        best_tile[row] = std::numeric_limits<float>::max();
        best_idx_tile[row] = -1;
        if (global_row >= n) {
            best_tile[row] = std::numeric_limits<float>::max();
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, KTILE, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, KTILE, wmma::precision::tf32, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, KTILE, float> acc_frag;

    for (int kbase = 0; kbase < k; kbase += BK) {
        if (warp_id < WARPS_PER_BLOCK) {
            wmma::fill_fragment(acc_frag, 0.0f);
            for (int dbase = 0; dbase < dim; dbase += KTILE) {
                const float* a_ptr =
                    data + (size_t)(nbase + row_base) * dim + dbase;
                const float* b_ptr =
                    centroids + (size_t)(kbase + col_base) * dim + dbase;
                wmma::load_matrix_sync(a_frag, a_ptr, dim);
                wmma::load_matrix_sync(b_frag, b_ptr, dim);
#pragma unroll
                for (int e = 0; e < a_frag.num_elements; ++e) {
                    a_frag.x[e] = wmma::__float_to_tf32(a_frag.x[e]);
                }
#pragma unroll
                for (int e = 0; e < b_frag.num_elements; ++e) {
                    b_frag.x[e] = wmma::__float_to_tf32(b_frag.x[e]);
                }
                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
            }
            wmma::store_matrix_sync(
                warp_cross + (size_t)warp_id * WMMA_M * WMMA_N,
                acc_frag,
                WMMA_N,
                wmma::mem_row_major);
        }
        __syncthreads();

        if (warp_id < WARPS_PER_BLOCK && lane < WMMA_M) {
            const int local_row = lane;
            const int row = row_base + local_row;
            const int global_row = nbase + row;
            float row_best = std::numeric_limits<float>::max();
            int row_idx = -1;
            if (global_row < n) {
                for (int local_col = 0; local_col < WMMA_N; ++local_col) {
                    const int col = col_base + local_col;
                    const int global_k = kbase + col;
                    if (global_k >= k) break;
                    float dist = x_sq[global_row] + c_sq[global_k] -
                        2.0f * warp_cross[(size_t)warp_id * WMMA_M * WMMA_N +
                                           local_row * WMMA_N + local_col];
                    dist = fmaxf(dist, 0.0f);
                    if (dist < row_best) {
                        row_best = dist;
                        row_idx = global_k;
                    }
                }
            }
            const int partial_slot = warp_id * WMMA_M + local_row;
            partial_min[partial_slot] = row_best;
            partial_idx[partial_slot] = row_idx;
        }
        __syncthreads();

        for (int row = tid; row < BN; row += blockDim.x) {
            const int global_row = nbase + row;
            if (global_row >= n) continue;
            const int warp_m_for_row = row / WMMA_M;
            const int local_row = row - warp_m_for_row * WMMA_M;
            float tile_best = std::numeric_limits<float>::max();
            int tile_idx = -1;
            for (int wn = 0; wn < WARPS_N; ++wn) {
                const int warp_for_partial = warp_m_for_row * WARPS_N + wn;
                const int partial_slot = warp_for_partial * WMMA_M + local_row;
                const float dist = partial_min[partial_slot];
                if (dist < tile_best) {
                    tile_best = dist;
                    tile_idx = partial_idx[partial_slot];
                }
            }
            if (tile_best < best_tile[row]) {
                best_tile[row] = tile_best;
                best_idx_tile[row] = tile_idx;
            }
        }
        __syncthreads();
    }

    for (int row = tid; row < BN; row += blockDim.x) {
        const int global_row = nbase + row;
        if (global_row < n) {
            best_idx[global_row] = (idx_t)best_idx_tile[row];
            best_dist[global_row] = best_tile[row];
        }
    }
}

}  // namespace kmeans
}  // namespace clustering
}  // namespace insituann

#endif  // INSITUANN_CUDA_CLUSTERING_KMEANS_FLASH_KMEANS_ASSIGN_V2_KERNEL_CUH
