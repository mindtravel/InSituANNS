#include "search/kernels/fine/cpu_fine/kernels/kernel_naive.h"

namespace insituann {
namespace cpu_fine {

void naive_kernel_l2_q4(
    const float* q0,
    const float* q1,
    const float* q2,
    const float* q3,
    const float* v,
    int dim,
    float& out0,
    float& out1,
    float& out2,
    float& out3) {
    out0 = out1 = out2 = out3 = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float a0 = q0[i] - v[i]; out0 += a0 * a0;
        float a1 = q1[i] - v[i]; out1 += a1 * a1;
        float a2 = q2[i] - v[i]; out2 += a2 * a2;
        float a3 = q3[i] - v[i]; out3 += a3 * a3;
    }
}

float naive_kernel_l2_q1(const float* q, const float* v, int dim) {
    float out = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float d = q[i] - v[i];
        out += d * d;
    }
    return out;
}

}  // namespace cpu_fine
}  // namespace insituann

