#include "heap_sort_select_k.cuh"

#include <cuda_runtime.h>
#include <stdint.h>
#include <limits>
#include <type_traits>
#include <algorithm>

#include "utils/pch.h"

namespace insituann {
namespace heap_sort_topk {

namespace {

constexpr int kBlockThreads = 128;
constexpr int kWarpSize_ = 32;
constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize_;
constexpr int kMinHeapK = 512;
constexpr int kMaxHeapK = 2048;

template <typename T>
__host__ __device__ inline T lower_bound_val() {
    return std::numeric_limits<T>::lowest();
}

template <typename T>
__host__ __device__ inline T upper_bound_val() {
    return std::numeric_limits<T>::max();
}

template <typename T>
__device__ inline bool lt_dev(T a, T b) {
    return a < b;
}

template <typename T>
__device__ inline bool gt_dev(T a, T b) {
    return a > b;
}

template <typename T, typename IdxT, bool Ascending>
__device__ inline bool better(T va, IdxT ia, T vb, IdxT ib) {
    if constexpr (Ascending) {
        if (lt_dev(va, vb)) return true;
        if (gt_dev(va, vb)) return false;
        return ia < ib;
    } else {
        if (gt_dev(va, vb)) return true;
        if (lt_dev(va, vb)) return false;
        return ia < ib;
    }
}

template <typename T, typename IdxT, bool Ascending>
__device__ inline bool worse(T va, IdxT ia, T vb, IdxT ib) {
    return better<T, IdxT, !Ascending>(va, ia, vb, ib);
}

template <typename T, typename IdxT>
__device__ inline void swap_pair(T* vals, IdxT* idx, int a, int b) {
    T tv = vals[a];
    vals[a] = vals[b];
    vals[b] = tv;

    IdxT ti = idx[a];
    idx[a] = idx[b];
    idx[b] = ti;
}

template <typename T, typename IdxT, bool Ascending>
__device__ inline void sift_down(T* vals, IdxT* idx, int n, int pos) {
    while (true) {
        int l = pos * 2 + 1;
        if (l >= n) break;
        int r = l + 1;
        int c = l;
        if (r < n && worse<T, IdxT, Ascending>(vals[r], idx[r], vals[l], idx[l])) {
            c = r;
        }
        if (!worse<T, IdxT, Ascending>(vals[c], idx[c], vals[pos], idx[pos])) break;
        swap_pair(vals, idx, pos, c);
        pos = c;
    }
}

template <typename T, typename IdxT, bool Ascending>
__device__ inline void build_heap(T* vals, IdxT* idx, int n) {
    for (int i = n / 2 - 1; i >= 0; --i) {
        sift_down<T, IdxT, Ascending>(vals, idx, n, i);
    }
}

template <typename T, typename IdxT, bool Ascending>
__device__ inline void consider(
    T* heap_vals,
    IdxT* heap_idx,
    int k,
    T v,
    IdxT i)
{
    if (better<T, IdxT, Ascending>(v, i, heap_vals[0], heap_idx[0])) {
        heap_vals[0] = v;
        heap_idx[0] = i;
        sift_down<T, IdxT, Ascending>(heap_vals, heap_idx, k, 0);
    }
}

template <typename T, typename IdxT, bool Ascending>
__device__ inline void heap_sort_selected(T* vals, IdxT* idx, int k) {
    for (int end = k - 1; end > 0; --end) {
        swap_pair(vals, idx, 0, end);
        sift_down<T, IdxT, Ascending>(vals, idx, end, 0);
    }
}

template<typename T, typename IdxT, bool Ascending>
__global__ void select_k_short_row_kernel(
    const T* __restrict__ input,
    int batch_size,
    int len,
    int k,
    T* __restrict__ output_vals,
    IdxT* __restrict__ output_idx)
{
    int row = blockIdx.x;
    if (row >= batch_size || threadIdx.x != 0) return;

    const T* row_in = input + static_cast<size_t>(row) * len;
    T* out_v = output_vals + static_cast<size_t>(row) * k;
    IdxT* out_i = output_idx + static_cast<size_t>(row) * k;

    for (int j = 0; j < len; ++j) {
        out_v[j] = row_in[j];
        out_i[j] = static_cast<IdxT>(j);
    }

    T pad = Ascending ? upper_bound_val<T>() : lower_bound_val<T>();
    for (int j = len; j < k; ++j) {
        out_v[j] = pad;
        out_i[j] = static_cast<IdxT>(-1);
    }
}

template<typename T, typename IdxT, bool Ascending>
__global__ void select_k_heap_kernel(
    const T* __restrict__ input,
    int batch_size,
    int len,
    int k,
    T* __restrict__ output_vals,
    IdxT* __restrict__ output_idx)
{
    int row = blockIdx.x;
    if (row >= batch_size) return;

    extern __shared__ unsigned char smem[];
    unsigned char* p = smem;

    T* warp_heap_vals = reinterpret_cast<T*>(p);
    p += sizeof(T) * kWarpsPerBlock * k;

    IdxT* warp_heap_idx = reinterpret_cast<IdxT*>(p);
    p += sizeof(IdxT) * kWarpsPerBlock * k;

    T* stage_vals = reinterpret_cast<T*>(p);
    p += sizeof(T) * kWarpsPerBlock * kWarpSize_;

    IdxT* stage_idx = reinterpret_cast<IdxT*>(p);

    int tid = threadIdx.x;
    int warp_id = tid / kWarpSize_;
    int lane = tid % kWarpSize_;

    T* my_heap_vals = warp_heap_vals + warp_id * k;
    IdxT* my_heap_idx = warp_heap_idx + warp_id * k;
    T* my_stage_vals = stage_vals + warp_id * kWarpSize_;
    IdxT* my_stage_idx = stage_idx + warp_id * kWarpSize_;

    const T* row_in = input + static_cast<size_t>(row) * len;

    int chunk = (len + kWarpsPerBlock - 1) / kWarpsPerBlock;
    int begin = warp_id * chunk;
    int end = begin + chunk;
    if (end > len) end = len;

    int local_len = max(0, end - begin);
    int init_count = min(k, local_len);

    T dummy = Ascending ? upper_bound_val<T>() : lower_bound_val<T>();

    for (int j = lane; j < k; j += kWarpSize_) {
        my_heap_vals[j] = dummy;
        my_heap_idx[j] = static_cast<IdxT>(-1);
    }
    __syncthreads();

    for (int j = lane; j < init_count; j += kWarpSize_) {
        int idx = begin + j;
        my_heap_vals[j] = row_in[idx];
        my_heap_idx[j] = static_cast<IdxT>(idx);
    }
    __syncwarp();

    if (lane == 0) {
        build_heap<T, IdxT, Ascending>(my_heap_vals, my_heap_idx, k);
    }
    __syncwarp();

    for (int base = begin + init_count; base < end; base += kWarpSize_) {
        int idx = base + lane;
        if (idx < end) {
            my_stage_vals[lane] = row_in[idx];
            my_stage_idx[lane] = static_cast<IdxT>(idx);
        }
        __syncwarp();

        unsigned mask = __ballot_sync(0xffffffffu, idx < end);

        if (lane == 0) {
            while (mask) {
                int src_lane = __ffs(mask) - 1;
                consider<T, IdxT, Ascending>(
                    my_heap_vals, my_heap_idx, k,
                    my_stage_vals[src_lane], my_stage_idx[src_lane]);
                mask &= (mask - 1);
            }
        }
        __syncwarp();
    }

    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        T* final_vals = warp_heap_vals;
        IdxT* final_idx = warp_heap_idx;

        for (int src_warp = 1; src_warp < kWarpsPerBlock; ++src_warp) {
            T* src_vals = warp_heap_vals + src_warp * k;
            IdxT* src_idx = warp_heap_idx + src_warp * k;
            for (int j = 0; j < k; ++j) {
                if (src_idx[j] != static_cast<IdxT>(-1)) {
                    consider<T, IdxT, Ascending>(
                        final_vals, final_idx, k, src_vals[j], src_idx[j]);
                }
            }
        }

        heap_sort_selected<T, IdxT, Ascending>(final_vals, final_idx, k);

        T* out_v = output_vals + static_cast<size_t>(row) * k;
        IdxT* out_i = output_idx + static_cast<size_t>(row) * k;
        for (int j = 0; j < k; ++j) {
            out_v[j] = final_vals[j];
            out_i[j] = final_idx[j];
        }
    }
}

template <typename T, typename IdxT, bool Ascending>
cudaError_t launch_heap_select(
    const T* input,
    int batch_size,
    int len,
    int k,
    T* output_vals,
    IdxT* output_idx,
    cudaStream_t stream)
{
    dim3 grid(batch_size);
    dim3 block(kBlockThreads);

    size_t smem_bytes =
        sizeof(T) * kWarpsPerBlock * k +
        sizeof(IdxT) * kWarpsPerBlock * k +
        sizeof(T) * kWarpsPerBlock * kWarpSize_ +
        sizeof(IdxT) * kWarpsPerBlock * kWarpSize_;

    cudaFuncSetAttribute(
        select_k_heap_kernel<T, IdxT, Ascending>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));

    select_k_heap_kernel<T, IdxT, Ascending>
        <<<grid, block, smem_bytes, stream>>>(
            input, batch_size, len, k, output_vals, output_idx);

    return cudaGetLastError();
}

} // anonymous namespace

template <typename T, typename IdxT>
cudaError_t select_k(
    const T* input,
    int batch_size,
    int len,
    int k,
    T* output_vals,
    IdxT* output_idx,
    bool select_min,
    cudaStream_t stream)
{
    if (input == nullptr || output_vals == nullptr || output_idx == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (batch_size <= 0 || len <= 0 || k <= 0) {
        return cudaErrorInvalidValue;
    }
    if (k < kMinHeapK || k > kMaxHeapK) {
        return cudaErrorInvalidValue;
    }

    if (len < k) {
        dim3 grid(batch_size);
        dim3 block(1);
        if (select_min) {
            select_k_short_row_kernel<T, IdxT, true>
                <<<grid, block, 0, stream>>>(input, batch_size, len, k, output_vals, output_idx);
        } else {
            select_k_short_row_kernel<T, IdxT, false>
                <<<grid, block, 0, stream>>>(input, batch_size, len, k, output_vals, output_idx);
        }
        return cudaGetLastError();
    }

    if (select_min) {
        return launch_heap_select<T, IdxT, true>(
            input, batch_size, len, k, output_vals, output_idx, stream);
    } else {
        return launch_heap_select<T, IdxT, false>(
            input, batch_size, len, k, output_vals, output_idx, stream);
    }
}

template cudaError_t select_k<float, int>(
    const float*, int, int, int, float*, int*, bool, cudaStream_t);

template cudaError_t select_k<float, uint32_t>(
    const float*, int, int, int, float*, uint32_t*, bool, cudaStream_t);

template cudaError_t select_k<float, idx_t>(
    const float*, int, int, int, float*, idx_t*, bool, cudaStream_t);

} // namespace heap_sort_topk
} // namespace insituann
