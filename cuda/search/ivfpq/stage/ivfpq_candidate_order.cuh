#ifndef INSITUANN_IVFPQ_CANDIDATE_ORDER_CUH
#define INSITUANN_IVFPQ_CANDIDATE_ORDER_CUH

#include <cuda_runtime.h>

void ivfpq_order_candidates_by_local_idx_gpu(
    int* d_candidate_idx,
    float* d_candidate_dist,
    int batch_n,
    int candidate_k,
    cudaStream_t stream);

#endif  // INSITUANN_IVFPQ_CANDIDATE_ORDER_CUH
