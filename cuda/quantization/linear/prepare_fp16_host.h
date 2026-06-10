#ifndef PREPARE_FP16_HOST_H
#define PREPARE_FP16_HOST_H

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>

namespace ivf {

/**
 * Host 侧将 fp32 转为 fp16 并上传到 device（量化在 host 进行）。
 * 用于构建索引或准备 query 时得到 d_*_fp16 指针，供 ivf_search fp16 路径使用。
 * 调用方负责 cudaFree(d_fp16_out)。
 */
void convert_fp32_to_fp16_upload(
    const float* h_fp32,
    int n,
    int dim,
    __half** d_fp16_out
);

/**
 * 复用已有 device buffer，原地将 fp32 转为 fp16 并上传。
 * d_fp16_buf 必须已分配且大小 >= n * dim * sizeof(__half)。
 */
void convert_fp32_to_fp16_inplace(
    const float* h_fp32,
    int n,
    int dim,
    __half* d_fp16_buf
);

} // namespace ivf

#endif
