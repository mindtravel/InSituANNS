/**
 * CPU L2 范数预计算
 *
 * 功能：为 CPU 精筛预计算向量 L2 范数，支持多线程和 AVX2 SIMD 优化
 * 绑定物理 CPU 核（而非虚拟核/超线程），避免 AVX/FPU 资源争用
 */

#ifndef INSITUANN_CPU_L2NORM_PRECOMPUTE_H
#define INSITUANN_CPU_L2NORM_PRECOMPUTE_H

#include <cstddef>
#include <cstdlib>
#include <cstring>

// OpenMP 支持
#ifdef _OPENMP
#include <omp.h>
#endif

// AVX2 支持（x86_64 平台）
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define INSITUANN_CPU_HAS_AVX2
#endif

// Linux 绑核支持
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace insituann {
namespace cpu {

/**
 * 获取物理 CPU 核心数（排除超线程）
 */
inline int get_physical_cores() {
    unsigned int logical_cores = 0;

    #ifdef _OPENMP
    logical_cores = omp_get_max_threads();
    #else
    // 尝试从 sysconf 获取
    #ifdef _SC_NPROCESSORS_ONLN
    logical_cores = sysconf(_SC_NPROCESSORS_ONLN);
    #endif
    #endif

    if (logical_cores == 0) {
        logical_cores = 4; // 默认值
    }

    // 启发式：假设 2 个逻辑核对应 1 个物理核（超线程）
    return logical_cores > 1 ? logical_cores / 2 : 1;
}

/**
 * 绑定当前线程到指定的物理 CPU 核
 *
 * @param physical_core_id 物理核 ID（0, 1, 2, ...）
 * @param smt_threads_per_core 每个物理核的超线程数（通常为 2）
 */
inline void pin_to_physical_core(int physical_core_id, int smt_threads_per_core = 2) {
#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);

    // 绑定到物理核的第一个逻辑核
    // 例如：物理核 0 对应逻辑核 0, 1；物理核 1 对应逻辑核 2, 3
    int logical_core_id = physical_core_id * smt_threads_per_core;
    CPU_SET(logical_core_id, &cpuset);

    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
}

/**
 * 使用 AVX2 计算单个向量的 L2 范数平方
 */
#ifdef INSITUANN_CPU_HAS_AVX2
__attribute__((target("avx2,fma")))
inline float norm2_avx2(const float* vec, int dim) {
    __m256 sum = _mm256_setzero_ps();
    int i = 0;

    // 每次处理 8 个 float
    for (; i <= dim - 8; i += 8) {
        __m256 v = _mm256_loadu_ps(vec + i);
        sum = _mm256_fmadd_ps(v, v, sum);
    }

    // 水平累加
    __m128 vlow = _mm256_castps256_ps128(sum);
    __m128 vhigh = _mm256_extractf128_ps(sum, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 vshuf = _mm_movehl_ps(vlow, vlow);
    vlow = _mm_add_ps(vlow, vshuf);
    __m128 vshuf2 = _mm_shuffle_ps(vlow, vlow, _MM_SHUFFLE(1, 1, 1, 1));
    vlow = _mm_add_ss(vlow, vshuf2);
    float result = _mm_cvtss_f32(vlow);

    // 处理剩余元素
    for (; i < dim; ++i) {
        result += vec[i] * vec[i];
    }

    return result;
}
#endif

/**
 * 标量版本计算 L2 范数平方
 */
inline float norm2_scalar(const float* vec, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        sum += vec[i] * vec[i];
    }
    return sum;
}

/**
 * 预计算所有向量的 L2 范数
 *
 * @param vectors 向量数据 [n_vectors, dim]，row-major
 * @param n_vectors 向量数量
 * @param dim 向量维度
 * @param out_norms 输出范数数组 [n_vectors]，需要预先分配内存
 * @param bind_cores 是否绑定物理核（默认 true）
 */
inline void precompute_l2_norms(
    const float* vectors,
    int n_vectors,
    int dim,
    float* out_norms,
    bool bind_cores = true
) {
    if (!vectors || !out_norms || n_vectors <= 0 || dim <= 0) {
        return;
    }

    #ifdef _OPENMP
    #pragma omp parallel
    {
        // 如果需要绑核，每个线程绑定到不同的物理核
        if (bind_cores) {
            int thread_id = omp_get_thread_num();
            pin_to_physical_core(thread_id);
        }

        #pragma omp for schedule(dynamic, 1024)
        for (int i = 0; i < n_vectors; ++i) {
            const float* vec = vectors + (size_t)i * dim;

            #ifdef INSITUANN_CPU_HAS_AVX2
            out_norms[i] = norm2_avx2(vec, dim);
            #else
            out_norms[i] = norm2_scalar(vec, dim);
            #endif
        }
    }
    #else
    // 无 OpenMP 支持，单线程执行
    for (int i = 0; i < n_vectors; ++i) {
        const float* vec = vectors + (size_t)i * dim;

        #ifdef INSITUANN_CPU_HAS_AVX2
        out_norms[i] = norm2_avx2(vec, dim);
        #else
        out_norms[i] = norm2_scalar(vec, dim);
        #endif
    }
    #endif
}

/**
 * 分配并预计算 L2 范数
 *
 * @param vectors 向量数据 [n_vectors, dim]
 * @param n_vectors 向量数量
 * @param dim 向量维度
 * @param bind_cores 是否绑定物理核
 * @return 分配的范数数组指针，需要调用者使用 free() 释放
 */
inline float* allocate_and_precompute_l2_norms(
    const float* vectors,
    int n_vectors,
    int dim,
    bool bind_cores = true
) {
    if (!vectors || n_vectors <= 0 || dim <= 0) {
        return nullptr;
    }

    float* norms = (float*)std::malloc((size_t)n_vectors * sizeof(float));
    if (!norms) {
        return nullptr;
    }

    precompute_l2_norms(vectors, n_vectors, dim, norms, bind_cores);
    return norms;
}

} // namespace cpu
} // namespace insituann

#endif // INSITUANN_CPU_L2NORM_PRECOMPUTE_H
