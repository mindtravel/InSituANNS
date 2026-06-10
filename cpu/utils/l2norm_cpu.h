/**
 * @file l2norm_cpu.h
 *
 * Host（CPU）侧 L2 范数，与 `l2norm.cu` / `l2norm_interleaved.cu` 的 GPU 版本语义对齐，供单测与校验使用。
 */

#ifndef INSITUANN_L2NORM_CPU_H
#define INSITUANN_L2NORM_CPU_H

namespace insituann {

/**
 * 单条向量 L2 范数：sqrt(sum_d x[d]^2)
 */
float l2norm_cpu_vector(const float* x, int n_dim);

/**
 * row-major [n_batch, n_dim]：逐行 L2 范数写入 norms[n_batch]
 */
void compute_l2_norm_cpu_rowmajor(
    const float* row_major,
    float* norms,
    int n_batch,
    int n_dim);

/**
 * interleaved 布局 [block][dim][lane]（与 ivf_interleaved_layout / GPU interleaved l2norm 一致）：
 * 前 n_batch 条向量的 L2 范数写入 norms[n_batch]
 */
void compute_l2_norm_cpu_interleaved(
    const float* interleaved,
    float* norms,
    int n_batch,
    int n_dim);

}  // namespace insituann

#endif  // INSITUANN_L2NORM_CPU_H
