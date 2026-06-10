#pragma once

#include <cstddef>
#include <cstdlib>
#include <utility>
#include <cuda_runtime.h>

namespace insituann {
namespace ownership {

// 统一描述一块原始缓冲区的释放责任。
// - None/Borrowed: 当前对象不负责释放
// - StdMalloc: 通过 std::free 释放（如 memalign/malloc 分配）
// - CudaHost: 通过 cudaFreeHost 释放（如 cudaMallocHost 分配）
// - Custom: 调用 free_fn(data, free_ctx) 释放
enum class BufferOwner : unsigned char {
    None = 0,
    StdMalloc = 1,
    CudaHost = 2,
    Borrowed = 3,
    Custom = 4
};

// 自定义释放函数签名（配合 BufferOwner::Custom）
using FreeFn = void (*)(void*, void*);

// move-only 的所有权句柄，用于把“分配/失败清理/成功转移”统一成同一种模式。
// 推荐用法：
// 1) 先创建 BufferHandle 托管新分配内存；
// 2) 对缓冲区写入/构建；
// 3) 构建成功后调用 detach() 把裸指针转移到目标字段。
// 这样在异常或早返回时会自动回收，避免泄漏和手写清理分支。
struct BufferHandle {
    void* data = nullptr;
    std::size_t bytes = 0;
    BufferOwner owner = BufferOwner::None;
    FreeFn free_fn = nullptr;
    void* free_ctx = nullptr;

    BufferHandle() = default;
    BufferHandle(void* p, std::size_t n, BufferOwner o,
                 FreeFn fn = nullptr, void* ctx = nullptr)
        : data(p), bytes(n), owner(o), free_fn(fn), free_ctx(ctx) {}

    BufferHandle(const BufferHandle&) = delete;
    BufferHandle& operator=(const BufferHandle&) = delete;

    BufferHandle(BufferHandle&& other) noexcept { *this = std::move(other); }
    BufferHandle& operator=(BufferHandle&& other) noexcept {
        if (this != &other) {
            reset();
            data = other.data;
            bytes = other.bytes;
            owner = other.owner;
            free_fn = other.free_fn;
            free_ctx = other.free_ctx;
            other.data = nullptr;
            other.bytes = 0;
            other.owner = BufferOwner::None;
            other.free_fn = nullptr;
            other.free_ctx = nullptr;
        }
        return *this;
    }

    ~BufferHandle() { reset(); }

    template <typename T>
    T* as() const {
        return static_cast<T*>(data);
    }

    // 转移裸指针所有权到外部对象，并把当前句柄清空为 None。
    // 调用后当前 BufferHandle 不再负责释放。
    void* detach() {
        void* p = data;
        data = nullptr;
        bytes = 0;
        owner = BufferOwner::None;
        free_fn = nullptr;
        free_ctx = nullptr;
        return p;
    }

    // 主动释放当前持有的缓冲区（若有）。
    // 析构时会自动调用。
    void reset() {
        if (!data) return;
        switch (owner) {
            case BufferOwner::StdMalloc:
                std::free(data);
                break;
            case BufferOwner::CudaHost:
                cudaFreeHost(data);
                break;
            case BufferOwner::Custom:
                if (free_fn) free_fn(data, free_ctx);
                break;
            case BufferOwner::Borrowed:
            case BufferOwner::None:
            default:
                break;
        }
        data = nullptr;
        bytes = 0;
        owner = BufferOwner::None;
        free_fn = nullptr;
        free_ctx = nullptr;
    }
};

// 以指定类型取走句柄中的裸指针所有权（句柄会被清空）。
template <typename T>
inline T* take(BufferHandle& h) {
    return static_cast<T*>(h.detach());
}

// 一行把句柄所有权转接到目标裸指针。
template <typename T>
inline void take_to(BufferHandle& h, T*& out) {
    out = take<T>(h);
}

// 一行把句柄所有权转接到目标裸指针，并同步导出 owner。
template <typename T>
inline void take_to(BufferHandle& h, T*& out, BufferOwner& out_owner) {
    const BufferOwner owner = h.owner;
    out = take<T>(h);
    out_owner = owner;
}

// 运行时检测 host 指针是否来自 cudaMallocHost。
// 检测失败或不可判断时回退到 fallback。
inline BufferOwner detect_owner(
    const void* ptr,
    BufferOwner fallback = BufferOwner::StdMalloc) {
#if defined(CUDART_VERSION)
    if (!ptr) return fallback;
    cudaPointerAttributes attr{};
    cudaError_t st = cudaPointerGetAttributes(&attr, ptr);
    if (st == cudaSuccess) {
#if CUDART_VERSION >= 10000
        if (attr.type == cudaMemoryTypeHost) return BufferOwner::CudaHost;
#else
        if (attr.memoryType == cudaMemoryTypeHost) return BufferOwner::CudaHost;
#endif
    } else {
        cudaGetLastError();
    }
#endif
    return fallback;
}

// 按 owner 语义释放裸指针；适用于历史代码或非 RAII 场景。
inline void free_raw(
    void* ptr,
    BufferOwner owner,
    FreeFn free_fn = nullptr,
    void* free_ctx = nullptr) {
    if (!ptr) return;
    switch (owner) {
        case BufferOwner::StdMalloc:
            std::free(ptr);
            break;
        case BufferOwner::CudaHost:
            cudaFreeHost(ptr);
            break;
        case BufferOwner::Custom:
            if (free_fn) free_fn(ptr, free_ctx);
            break;
        case BufferOwner::Borrowed:
        case BufferOwner::None:
        default:
            break;
    }
}

}  // namespace ownership
}  // namespace insituann
