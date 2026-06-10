#ifndef INSITUANN_CUDA_CLUSTERING_KMEANS_FLASH_KMEANS_ASSIGN_KERNEL_CUH
#define INSITUANN_CUDA_CLUSTERING_KMEANS_FLASH_KMEANS_ASSIGN_KERNEL_CUH

#include "utils/pch.h"

#include <limits>

namespace insituann {
namespace clustering {
namespace kmeans {

template <int BN, int BK>
__global__ void flash_assign_l2_tiled_kernel(
    const float* __restrict__ data,
    const float* __restrict__ centroids,
    int n,
    int k,
    int dim,
    idx_t* __restrict__ best_idx,
    float* __restrict__ best_dist)
{
    constexpr int kWarp = 32;
    const int local_point = threadIdx.y;
    const int lane = threadIdx.x;
    const int row = blockIdx.x * BN + local_point;

    extern __shared__ float centroid_tile[];

    float running_best = std::numeric_limits<float>::max();
    int running_idx = -1;

    for (int cbase = 0; cbase < k; cbase += BK) {
        const int curK = min(BK, k - cbase);

        for (int linear = threadIdx.y * blockDim.x + threadIdx.x;
             linear < curK * dim;
             linear += blockDim.x * blockDim.y) {
            const int c = linear / dim;
            const int d = linear - c * dim;
            centroid_tile[(size_t)c * dim + d] =
                centroids[(size_t)(cbase + c) * dim + d];
        }
        __syncthreads();

        if (row < n) {
            const float* x = data + (size_t)row * dim;
            for (int c = 0; c < curK; ++c) {
                float partial = 0.0f;
                const float* centroid = centroid_tile + (size_t)c * dim;
                for (int d = lane; d < dim; d += kWarp) {
                    const float diff = x[d] - centroid[d];
                    partial += diff * diff;
                }

                unsigned mask = 0xffffffffu;
                for (int offset = 16; offset > 0; offset >>= 1) {
                    partial += __shfl_down_sync(mask, partial, offset);
                }
                if (lane == 0 && partial < running_best) {
                    running_best = partial;
                    running_idx = cbase + c;
                }
            }
        }
        __syncthreads();
    }

    if (row < n && lane == 0) {
        best_idx[row] = (idx_t)running_idx;
        best_dist[row] = running_best;
    }
}

}  // namespace kmeans
}  // namespace clustering
}  // namespace insituann

#endif  // INSITUANN_CUDA_CLUSTERING_KMEANS_FLASH_KMEANS_ASSIGN_KERNEL_CUH
