#ifndef INSITUANN_KERNEL_U8_H
#define INSITUANN_KERNEL_U8_H

#include <cstdint>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define INSITUANN_U8_HAS_AVX512BW 1
#else
#define INSITUANN_U8_HAS_AVX512BW 0
#endif

namespace insituann {
namespace cpu_fine {

#if defined(__GNUC__) || defined(__clang__)
#define INSITUANN_U8_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define INSITUANN_U8_ALWAYS_INLINE inline
#endif

struct U8V3Kernel {
    static INSITUANN_U8_ALWAYS_INLINE void prefetch_candidate(const uint8_t* p, int dim) {
        for (int i = 0; i < dim; i += 32) {
            __builtin_prefetch(p + i, 0, 3);
        }
    }

    static INSITUANN_U8_ALWAYS_INLINE void distance_q4(
        const uint8_t* q0,
        const uint8_t* q1,
        const uint8_t* q2,
        const uint8_t* q3,
        const uint8_t* v,
        int dim,
        int32_t& out0,
        int32_t& out1,
        int32_t& out2,
        int32_t& out3) {
#if INSITUANN_U8_HAS_AVX512BW
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        __m512i acc3 = _mm512_setzero_si512();
        int i = 0;
        for (; i + 32 <= dim; i += 32) {
            __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i));
            __m256i q08 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + i));
            __m256i q18 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + i));
            __m256i q28 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + i));
            __m256i q38 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + i));
            __m512i bi = _mm512_cvtepu8_epi16(b8);
            __m512i q0i = _mm512_cvtepu8_epi16(q08);
            __m512i q1i = _mm512_cvtepu8_epi16(q18);
            __m512i q2i = _mm512_cvtepu8_epi16(q28);
            __m512i q3i = _mm512_cvtepu8_epi16(q38);
            __m512i d0 = _mm512_sub_epi16(q0i, bi);
            __m512i d1 = _mm512_sub_epi16(q1i, bi);
            __m512i d2 = _mm512_sub_epi16(q2i, bi);
            __m512i d3 = _mm512_sub_epi16(q3i, bi);
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(d0, d0));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(d1, d1));
            acc2 = _mm512_add_epi32(acc2, _mm512_madd_epi16(d2, d2));
            acc3 = _mm512_add_epi32(acc3, _mm512_madd_epi16(d3, d3));
        }
        out0 = _mm512_reduce_add_epi32(acc0);
        out1 = _mm512_reduce_add_epi32(acc1);
        out2 = _mm512_reduce_add_epi32(acc2);
        out3 = _mm512_reduce_add_epi32(acc3);
        for (; i < dim; ++i) {
            int s0 = static_cast<int>(q0[i]) - static_cast<int>(v[i]); out0 += s0 * s0;
            int s1 = static_cast<int>(q1[i]) - static_cast<int>(v[i]); out1 += s1 * s1;
            int s2 = static_cast<int>(q2[i]) - static_cast<int>(v[i]); out2 += s2 * s2;
            int s3 = static_cast<int>(q3[i]) - static_cast<int>(v[i]); out3 += s3 * s3;
        }
#else
        out0 = out1 = out2 = out3 = 0;
        for (int i = 0; i < dim; ++i) {
            int s0 = static_cast<int>(q0[i]) - static_cast<int>(v[i]); out0 += s0 * s0;
            int s1 = static_cast<int>(q1[i]) - static_cast<int>(v[i]); out1 += s1 * s1;
            int s2 = static_cast<int>(q2[i]) - static_cast<int>(v[i]); out2 += s2 * s2;
            int s3 = static_cast<int>(q3[i]) - static_cast<int>(v[i]); out3 += s3 * s3;
        }
#endif
    }

    static INSITUANN_U8_ALWAYS_INLINE int32_t distance_q1(
        const uint8_t* q, const uint8_t* v, int dim) {
#if INSITUANN_U8_HAS_AVX512BW
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        int i = 0;
        for (; i + 64 <= dim; i += 64) {
            __m256i b8a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i + 0));
            __m256i b8b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i + 32));
            __m256i q8a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i + 0));
            __m256i q8b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i + 32));
            __m512i da = _mm512_sub_epi16(_mm512_cvtepu8_epi16(q8a), _mm512_cvtepu8_epi16(b8a));
            __m512i db = _mm512_sub_epi16(_mm512_cvtepu8_epi16(q8b), _mm512_cvtepu8_epi16(b8b));
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(da, da));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(db, db));
        }
        for (; i + 32 <= dim; i += 32) {
            __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i));
            __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
            __m512i dd = _mm512_sub_epi16(_mm512_cvtepu8_epi16(q8), _mm512_cvtepu8_epi16(b8));
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(dd, dd));
        }
        int32_t s = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
        for (; i < dim; ++i) {
            int d = static_cast<int>(q[i]) - static_cast<int>(v[i]);
            s += d * d;
        }
        return s;
#else
        int32_t s = 0;
        for (int i = 0; i < dim; ++i) {
            int d = static_cast<int>(q[i]) - static_cast<int>(v[i]);
            s += d * d;
        }
        return s;
#endif
    }
};

#undef INSITUANN_U8_ALWAYS_INLINE

}  // namespace cpu_fine
}  // namespace insituann

#endif  // INSITUANN_KERNEL_U8_H
