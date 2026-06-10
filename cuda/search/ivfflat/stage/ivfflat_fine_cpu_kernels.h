/**
 * Stage3 CPU 搜索内核头文件
 *
 * 包含 SIMD 算子和 TopK10 结构体的完整定义（inline，供多个编译单元使用）
 */

#pragma once

#include "utils/pch.h"
#include <cfloat>
#include <immintrin.h>

// ---------------------------------------------------------------------------
// SIMD 向量化算子（inline，可在多个编译单元中定义）
// ---------------------------------------------------------------------------
namespace cpu_simd {

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 vlow  = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

/** 计算两个向量的内积 (Dot Product) */
__attribute__((target("avx2,fma")))
static inline float dot_product_avx2(const float* a, const float* b, int n) {
    __m256 sum = _mm256_setzero_ps();
    int i = 0;

    for (; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        sum = _mm256_fmadd_ps(va, vb, sum);
    }

    float res = hsum256_ps(sum);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

/** 计算向量的 L2 范数平方 */
__attribute__((target("avx2,fma")))
static inline float norm2_avx2(const float* a, int n) {
    return dot_product_avx2(a, a, n);
}

/**
 * L2 精确距离（无 early abandon，用于候选数量很少的情况）
 */
__attribute__((target("avx2,fma")))
static inline float l2_sqr_avx2(const float* a, const float* b, int n) {
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
    }
    float res = hsum256_ps(sum);
    for (; i < n; ++i) {
        float d = a[i] - b[i];
        res += d * d;
    }
    return res;
}

/**
 * L2 精确距离 + Early Abandon
 */
__attribute__((target("avx2,fma")))
static inline float l2_sqr_early_abandon_avx2(
    const float* a,
    const float* b,
    int n,
    float upper_bound)
{
    // 尚未形成 top10 时，不需要早停
    if (upper_bound == FLT_MAX) {
        return l2_sqr_avx2(a, b, n);
    }

    float partial = 0.0f;
    int i = 0;

    // 每次处理 32 维，然后做一次 early-check
    for (; i <= n - 32; i += 32) {
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        __m256 sum2 = _mm256_setzero_ps();
        __m256 sum3 = _mm256_setzero_ps();

        __m256 a0 = _mm256_loadu_ps(a + i);
        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 d0 = _mm256_sub_ps(a0, b0);
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);

        __m256 a1 = _mm256_loadu_ps(a + i + 8);
        __m256 b1 = _mm256_loadu_ps(b + i + 8);
        __m256 d1 = _mm256_sub_ps(a1, b1);
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);

        __m256 a2 = _mm256_loadu_ps(a + i + 16);
        __m256 b2 = _mm256_loadu_ps(b + i + 16);
        __m256 d2 = _mm256_sub_ps(a2, b2);
        sum2 = _mm256_fmadd_ps(d2, d2, sum2);

        __m256 a3 = _mm256_loadu_ps(a + i + 24);
        __m256 b3 = _mm256_loadu_ps(b + i + 24);
        __m256 d3 = _mm256_sub_ps(a3, b3);
        sum3 = _mm256_fmadd_ps(d3, d3, sum3);

        __m256 sum01 = _mm256_add_ps(sum0, sum1);
        __m256 sum23 = _mm256_add_ps(sum2, sum3);
        __m256 sum   = _mm256_add_ps(sum01, sum23);

        partial += hsum256_ps(sum);
        if (partial > upper_bound) return partial;
    }

    for (; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
        __m256 sum = _mm256_mul_ps(diff, diff);
        partial += hsum256_ps(sum);
        if (partial > upper_bound) return partial;
    }

    for (; i < n; ++i) {
        float d = a[i] - b[i];
        partial += d * d;
        if (partial > upper_bound) return partial;
    }

    return partial;
}

} // namespace cpu_simd

// ---------------------------------------------------------------------------
// Top10 无堆结构（inline，可在多个编译单元中定义）
// ---------------------------------------------------------------------------
struct TopK10 {
    static constexpr int K = 10;

    float dist[K];
    idx_t id[K];
    int size;
    float worst_dist;
    int worst_pos;

    inline void reset() {
        size = 0;
        worst_dist = FLT_MAX;
        worst_pos = -1;
    }

    inline bool full() const {
        return size == K;
    }

    inline float threshold() const {
        return full() ? worst_dist : FLT_MAX;
    }

    inline void recompute_worst() {
        worst_pos = 0;
        worst_dist = dist[0];
        for (int i = 1; i < size; ++i) {
            if (dist[i] > worst_dist) {
                worst_dist = dist[i];
                worst_pos = i;
            }
        }
    }

    inline void push(float d, idx_t idx) {
        if (size < K) {
            dist[size] = d;
            id[size] = idx;
            ++size;
            if (size == K) recompute_worst();
            return;
        }

        if (d >= worst_dist) return;

        dist[worst_pos] = d;
        id[worst_pos] = idx;
        recompute_worst();
    }

    inline void sort_ascending() {
        for (int i = 1; i < size; ++i) {
            float key_d = dist[i];
            idx_t key_id = id[i];
            int j = i - 1;
            while (j >= 0 && dist[j] > key_d) {
                dist[j + 1] = dist[j];
                id[j + 1] = id[j];
                --j;
            }
            dist[j + 1] = key_d;
            id[j + 1] = key_id;
        }
    }
};
