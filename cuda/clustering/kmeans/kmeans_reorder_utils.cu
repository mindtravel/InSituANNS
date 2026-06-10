// kmeans_reorder_utils.cu
#include "kmeans_reorder_utils.cuh"

// ============================================================
// GPU Kernels Implementation
// ============================================================

// Pass1: count cluster sizes
__global__ void kernel_count_clusters(const int* __restrict__ assign,
                                      int* __restrict__ counts,
                                      int n, int k,
                                      unsigned int* __restrict__ invalid_counter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int c = assign[i];
        if (c >= 0 && c < k) {
            atomicAdd(&counts[c], 1);
        } else {
            if (invalid_counter) atomicAdd(invalid_counter, 1u);
        }
    }
}

// Pass2: compute output positions per element by atomicAdd on write_ptr (uint64)
__global__ void kernel_compute_positions_u64(const int* __restrict__ assign,
                                            unsigned long long* __restrict__ write_ptr,
                                            unsigned long long* __restrict__ out_pos,
                                            int n, int k,
                                            unsigned int* __restrict__ invalid_counter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int c = assign[i];
        if (c >= 0 && c < k) {
            unsigned long long p = atomicAdd(&write_ptr[c], 1ULL);
            out_pos[i] = p;
        } else {
            out_pos[i] = ~0ULL; // invalid
            if (invalid_counter) atomicAdd(invalid_counter, 1u);
        }
    }
}

// Pass3: scatter global indices into permutation array
__global__ void kernel_scatter_perm(const unsigned long long* __restrict__ pos,
                                   int* __restrict__ perm,
                                   int base, int curB, unsigned long long n,
                                   unsigned int* __restrict__ oob_counter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < curB) {
        unsigned long long p = pos[i];
        if (p < n) {
            perm[p] = base + i;
        } else {
            if (oob_counter) atomicAdd(oob_counter, 1u);
        }
    }
}
