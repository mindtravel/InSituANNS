#ifndef INSITUANN_CUDA_SCAN_CUH
#define INSITUANN_CUDA_SCAN_CUH

#include "utils/pch.h"

__global__ void inclusive_scan_block_kernel(
    const int* __restrict__ d_input,
    int* __restrict__ d_output,
    int* __restrict__ d_block_sums,
    int n);

__global__ void inclusive_scan_add_block_sums_kernel(
    int* __restrict__ d_output,
    const int* __restrict__ d_block_prefix_sums,
    int n);

__global__ void inclusive_scan_kernel(
    const int* __restrict__ d_input,
    int* __restrict__ d_output,
    int n);

void compute_prefix_sum(const idx_t* d_count, int* d_offset, int n, cudaStream_t stream = 0);
void compute_prefix_sum(const int* d_count, int* d_offset, int n, cudaStream_t stream = 0);

#endif  // INSITUANN_CUDA_SCAN_CUH
