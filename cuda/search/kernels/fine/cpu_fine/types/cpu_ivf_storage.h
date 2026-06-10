#ifndef INSITUANN_CPU_IVF_STORAGE_H
#define INSITUANN_CPU_IVF_STORAGE_H

#include "utils/pch.h"

namespace insituann {
namespace cpu_fine {

struct CpuIvfStorageView {
    CpuFineVectorLayout layout = CPU_FINE_LAYOUT_UNSPECIFIED;
    int dim = 0;
    int n_total_clusters = 0;
    int n_total_vectors = 0;

    const float* fp32_row_major = nullptr;
    const long long* row_major_offsets = nullptr;

    const float* fp32_aosoa = nullptr;
    const long long* aosoa_offsets = nullptr;
    int aosoa_tile = 0;

    const uint8_t* u8_row_major = nullptr;
    const long long* u8_row_major_offsets = nullptr;

    const int* cluster_counts = nullptr;
};

inline CpuIvfStorageView make_fp32_row_major_storage(
    const float* data,
    const long long* offsets,
    const int* counts,
    int dim,
    int n_total_clusters,
    int n_total_vectors)
{
    CpuIvfStorageView storage{};
    storage.layout = CPU_FINE_LAYOUT_FP32_ROW_MAJOR;
    storage.dim = dim;
    storage.n_total_clusters = n_total_clusters;
    storage.n_total_vectors = n_total_vectors;
    storage.fp32_row_major = data;
    storage.row_major_offsets = offsets;
    storage.cluster_counts = counts;
    return storage;
}

inline CpuIvfStorageView make_u8_row_major_storage(
    const uint8_t* data,
    const long long* offsets,
    const int* counts,
    int dim,
    int n_total_clusters,
    int n_total_vectors)
{
    CpuIvfStorageView storage{};
    storage.layout = CPU_FINE_LAYOUT_U8_ROW_MAJOR;
    storage.dim = dim;
    storage.n_total_clusters = n_total_clusters;
    storage.n_total_vectors = n_total_vectors;
    storage.u8_row_major = data;
    storage.u8_row_major_offsets = offsets;
    storage.cluster_counts = counts;
    return storage;
}

}  // namespace cpu_fine
}  // namespace insituann

#endif  // INSITUANN_CPU_IVF_STORAGE_H
