#ifndef INSITUANN_DATASET_ROWMAJOR_CUH
#define INSITUANN_DATASET_ROWMAJOR_CUH

#include "dataset_reordered_storage.cuh"
#include "dataset/ownership_helper.h"
#include "utils/pch.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <thread>
#include <vector>

namespace insituann {
namespace dataset {

inline void release_rowmajor_storage(ReorderedRowMajorStorage* storage) {
    if (!storage) return;
    if (storage->fp32) {
        insituann::ownership::free_raw(storage->fp32, storage->fp32_owner);
        storage->fp32 = nullptr;
    }
    if (storage->u8) {
        insituann::ownership::free_raw(storage->u8, storage->u8_owner);
        storage->u8 = nullptr;
    }
    storage->fp32_owner = insituann::ownership::BufferOwner::None;
    storage->u8_owner = insituann::ownership::BufferOwner::None;
}

inline void prepare_rowmajor_from_existing(
    ReorderedRowMajorStorage* storage,
    const float* h_raw_data,
    const idx_t* h_reordered_indices,
    int n_total_vectors,
    int vector_dim,
    bool data_already_reordered,
    bool own_data,
    insituann::ownership::BufferOwner own_data_owner)
{
    // 该入口同时服务三种初始化语义（目前都有调用方）：
    // 1) own_data=true:
    //    直接接管 h_raw_data 指针（零拷贝），不做重排/复制。
    // 2) own_data=false && data_already_reordered=true:
    //    输入已经是按 cluster 重排后的 row-major，仅做一次整块复制到自有缓冲。
    // 3) own_data=false && data_already_reordered=false:
    //    输入是原始顺序数据，按 h_reordered_indices 并行重排到自有缓冲。
    //
    // 保留这三条路径的原因：
    // - Python 绑定和缓存恢复路径会显式走不同模式；
    // - 统一入口能保证 row-major owner 规则一致（接管/复制/重排后都可统一释放）。

    if (!storage || !h_raw_data || !h_reordered_indices ||
        n_total_vectors <= 0 || vector_dim <= 0) {
        throw std::invalid_argument("prepare_rowmajor_from_existing: invalid arguments");
    }

    using Owner = insituann::ownership::BufferOwner;
    using Handle = insituann::ownership::BufferHandle;

    const size_t data_size = (size_t)n_total_vectors * (size_t)vector_dim;
    if (own_data) {
        // 语义1：接管外部指针。调用方需保证 own_data_owner 与真实分配方式一致。
        if (storage->fp32) {
            insituann::ownership::free_raw(storage->fp32, storage->fp32_owner);
            storage->fp32 = nullptr;
        }
        storage->fp32 = const_cast<float*>(h_raw_data);
        storage->fp32_owner = own_data_owner;
        return;
    }

    const size_t bytes = data_size * sizeof(float);
    Handle new_fp32(memalign(64, bytes), bytes, Owner::StdMalloc);
    if (!new_fp32.data) throw std::bad_alloc();

    if (data_already_reordered) {
        // 语义2：输入已经是目标顺序，整块 copy 即可。
        std::memcpy(new_fp32.data, h_raw_data, bytes);
        if (storage->fp32) {
            insituann::ownership::free_raw(storage->fp32, storage->fp32_owner);
        }
        insituann::ownership::take_to(new_fp32, storage->fp32, storage->fp32_owner);
        return;
    }

    const int num_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve((size_t)num_threads);
    // 语义3：输入是原始顺序，按重排索引并行搬运每一行。
    for (int t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (int i = t; i < n_total_vectors; i += num_threads) {
                const int src = h_reordered_indices[i];
                std::memcpy(
                    static_cast<float*>(new_fp32.data) + (size_t)i * (size_t)vector_dim,
                    h_raw_data + (size_t)src * (size_t)vector_dim,
                    (size_t)vector_dim * sizeof(float));
            }
        });
    }
    for (auto& w : workers) w.join();
    if (storage->fp32) {
        insituann::ownership::free_raw(storage->fp32, storage->fp32_owner);
    }
    insituann::ownership::take_to(new_fp32, storage->fp32, storage->fp32_owner);
}

}  // namespace dataset
}  // namespace insituann

#endif  // INSITUANN_DATASET_ROWMAJOR_CUH
