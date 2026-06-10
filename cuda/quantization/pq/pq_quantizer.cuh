#ifndef IVF_PQ_QUANTIZER_CUH
#define IVF_PQ_QUANTIZER_CUH

#include "quantization/quantizer.cuh"
#include <cstddef>
#include <vector>

namespace ivf {

/**
 * PQ 量化（CPU）：子空间 KMeans 码本训练 + 编码/解码，host 指针，规范同 linear_fp16。
 */
class PQQuantizerCPU : public QuantizerInterfaceCPU {
public:
    /**
     * @param n_subspace 子空间数 M，dim 必须能被 M 整除
     * @param n_codes 每子空间码本大小 K（通常 256），编码为 1 字节
     */
    PQQuantizerCPU(int n_subspace, int n_codes);
    void train(const float* h_data, int n, int dim) override;
    void encode(const float* h_data, int n, int dim, void* h_codes) override;
    void decode(const void* h_codes, int n, int dim, float* h_data) override;
    int code_size_bytes(int n, int dim) const override;

    int get_n_subspace() const { return n_subspace_; }
    int get_n_codes() const { return n_codes_; }
    /** 训练后的子维度 dim/M，未训练为 0 */
    int get_sub_dim() const { return sub_dim_; }
    /** 码本只读访问：[M, K, d_sub] */
    const std::vector<float>& get_codebooks() const { return codebooks_; }

private:
    int n_subspace_;
    int n_codes_;
    int sub_dim_;
    /** 码本：M 段，每段 n_codes * sub_dim，按 [m][k][d] 存 */
    std::vector<float> codebooks_;
};

/**
 * PQ 量化（GPU）：码本在 device，encode/decode 为 device 指针，规范同 linear_fp16。
 */
class PQQuantizerGPU : public QuantizerInterface {
public:
    PQQuantizerGPU(int n_subspace, int n_codes);
    ~PQQuantizerGPU() override;
    void train(const float* h_data, int n, int dim) override;
    void encode(const float* d_data, int n, int dim, void* d_codes) override;
    void decode(const void* d_codes, int n, int dim, float* d_data) override;
    int code_size_bytes(int n, int dim) const override;

    int get_n_subspace() const { return n_subspace_; }
    int get_n_codes() const { return n_codes_; }
    int get_sub_dim() const { return sub_dim_; }

private:
    int n_subspace_;
    int n_codes_;
    int sub_dim_;
    float* d_codebooks_;
};

} // namespace ivf

#endif
