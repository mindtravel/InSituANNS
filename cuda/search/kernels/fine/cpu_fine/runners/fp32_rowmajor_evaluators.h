#ifndef INSITUANN_FP32_ROWMAJOR_EVALUATORS_H
#define INSITUANN_FP32_ROWMAJOR_EVALUATORS_H

#include "search/kernels/fine/cpu_fine/kernels/kernel_avx.h"
#include "search/kernels/fine/cpu_fine/kernels/kernel_naive.h"
#include "search/kernels/fine/cpu_fine/kernels/kernel_scalar.h"

namespace insituann {
namespace cpu_fine {

struct Fp32RowMajorAvxEvaluator {
    static inline void prefetch_candidate(const float* v, int dim) {
        avx_kernel_prefetch_vec_T0(v, dim);
    }

    static inline void distance_q4(
        const float* q0,
        const float* q1,
        const float* q2,
        const float* q3,
        const float* v,
        int dim,
        float& d0,
        float& d1,
        float& d2,
        float& d3) {
        avx_kernel_l2_q4(q0, q1, q2, q3, v, dim, d0, d1, d2, d3);
    }

    static inline float distance_q1(const float* q, const float* v, int dim) {
        return avx_kernel_l2_q1(q, v, dim);
    }
};

struct Fp32RowMajorScalarEvaluator {
    static inline void prefetch_candidate(const float* v, int dim) {
        scalar_kernel_prefetch_vec_T0(v, dim);
    }

    static inline void distance_q4(
        const float* q0,
        const float* q1,
        const float* q2,
        const float* q3,
        const float* v,
        int dim,
        float& d0,
        float& d1,
        float& d2,
        float& d3) {
        scalar_kernel_l2_q4(q0, q1, q2, q3, v, dim, d0, d1, d2, d3);
    }

    static inline float distance_q1(const float* q, const float* v, int dim) {
        return scalar_kernel_l2_q1(q, v, dim);
    }
};

struct Fp32RowMajorNaiveEvaluator {
    static inline void prefetch_candidate(const float* v, int dim) {
        naive_kernel_prefetch_vec_T0(v, dim);
    }

    static inline void distance_q4(
        const float* q0,
        const float* q1,
        const float* q2,
        const float* q3,
        const float* v,
        int dim,
        float& d0,
        float& d1,
        float& d2,
        float& d3) {
        naive_kernel_l2_q4(q0, q1, q2, q3, v, dim, d0, d1, d2, d3);
    }

    static inline float distance_q1(const float* q, const float* v, int dim) {
        return naive_kernel_l2_q1(q, v, dim);
    }
};

}  // namespace cpu_fine
}  // namespace insituann

#endif  // INSITUANN_FP32_ROWMAJOR_EVALUATORS_H
