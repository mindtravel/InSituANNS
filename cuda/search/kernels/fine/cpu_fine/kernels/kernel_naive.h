#ifndef INSITUANN_NAIVE_KERNEL_H
#define INSITUANN_NAIVE_KERNEL_H

namespace insituann {
namespace cpu_fine {

inline void naive_kernel_prefetch_vec_T0(const float*, int) {}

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
    float& out3);

float naive_kernel_l2_q1(const float* q, const float* v, int dim);

}  // namespace cpu_fine
}  // namespace insituann

#endif  // INSITUANN_NAIVE_KERNEL_H

