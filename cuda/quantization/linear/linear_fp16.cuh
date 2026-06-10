#ifndef IVF_LINEAR_FP16_CUH
#define IVF_LINEAR_FP16_CUH

#include "quantization/quantizer.cuh"
#include <cstddef>

namespace ivf {

/**
 * 线性 fp16 量化（GPU）：fp32 -> fp16，device 指针，用于管线内或数据已在 GPU 时。
 */
class LinearQuantizerFP16GPU : public QuantizerInterface {
public:
    explicit LinearQuantizerFP16GPU(float scale = 1.0f, float zero_point = 0.0f);
    void train(const float* h_data, int n, int dim) override;
    void encode(const float* d_data, int n, int dim, void* d_codes) override;
    void decode(const void* d_codes, int n, int dim, float* d_data) override;
    int code_size_bytes(int n, int dim) const override;

    float get_scale() const { return scale_; }
    float get_zero_point() const { return zero_point_; }

private:
    float scale_;
    float zero_point_;
};

/**
 * 线性 fp16 量化（CPU）：fp32 -> fp16，host 指针，先量化再上传可减传输。
 */
class LinearQuantizerFP16CPU : public QuantizerInterfaceCPU {
public:
    explicit LinearQuantizerFP16CPU(float scale = 1.0f, float zero_point = 0.0f);
    void train(const float* h_data, int n, int dim) override;
    void encode(const float* h_data, int n, int dim, void* h_codes) override;
    void decode(const void* h_codes, int n, int dim, float* h_data) override;
    int code_size_bytes(int n, int dim) const override;

    float get_scale() const { return scale_; }
    float get_zero_point() const { return zero_point_; }

private:
    float scale_;
    float zero_point_;
};

/** Host 侧：将一段 fp16 数据转为 fp32（按需上传时 block 从 h_fp16 转 fp32 再上传用） */
void decode_fp16_block_to_fp32_host(const void* h_fp16, float* h_fp32, size_t n);

} // namespace ivf

#endif
