/**
 * 粗筛 fp16（设计约定）：
 *  - 内积：half query/centers 走 cublasGemmEx，CUDA_R_16F 输入、CUBLAS_COMPUTE_32F 累加、输出 float 矩阵；
 *    优先 CUBLAS_GEMM_DEFAULT_TENSOR_OP 走 Tensor Core；内积结果不再压 half 再参与 L2/cos。
 *  - 范数：fusion 前一律升为 float。支持 query/中心分别为 fp32 或 fp16 范数缓冲的四种组合；
 *    fp16_coarse 默认路径为 query fp32 + 中心 fp16（与 half 中心 Gemm 输入一致）。
 */
#include "coarse_fp16.cuh"
#include "search/kernels/coarse/fusion/fusion_dist_topk.cuh"
#include "utils/pch.h"
#include "utils/utils.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>

namespace {

__global__ void fp16_norm_to_fp32_kernel(const __half* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __half2float(src[i]);
    }
}

} // namespace

void coarse_stage_fp16(
    const __half* d_query_fp16,
    const __half* d_centers_fp16,
    const __half* d_query_norm_fp16,
    const __half* d_centers_norm_fp16,
    int n_query,
    int n_dim,
    int n_total_clusters,
    int n_probes,
    float* d_top_nprobe_dist,
    idx_t* d_top_nprobe_index,
    int distance_mode,
    const float* d_query_norm_f32,
    const float* d_centers_norm_f32,
    float* d_inner_product_f32,
    cublasHandle_t cublas_handle,
    cudaStream_t stream)
{
    const size_t ip_elems = static_cast<size_t>(n_query) * static_cast<size_t>(n_total_clusters);
    cublasSetStream(cublas_handle, stream);
    const float alpha = 1.f;
    const float beta = 0.f;

    // cudaDeviceSynchronize(); // 强行同步
    // CHECK_CUDA_ERRORS;

    const cublasStatus_t gemm_st = cublasGemmEx(
        cublas_handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n_total_clusters,
        n_query,
        n_dim,
        &alpha,
        d_centers_fp16,
        CUDA_R_16F,
        n_dim,
        d_query_fp16,
        CUDA_R_16F,
        n_dim,
        &beta,
        d_inner_product_f32,
        CUDA_R_32F,
        n_total_clusters,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (gemm_st != CUBLAS_STATUS_SUCCESS) {
        cudaFree(d_inner_product_f32);
        return;
    }

    cudaDeviceSynchronize(); // 强行同步
    CHECK_CUDA_ERRORS;
    // fprintf(stderr,
    //     "[Stage1 DEBUG] coarse fp16 gemm finished\n");
    // fflush(stderr);

    float* d_qnorm_tmp = nullptr;
    float* d_cnorm_tmp = nullptr;
    const float* qnorm_for_fusion = nullptr;
    const float* cnorm_for_fusion = nullptr;

    const bool q_f32 = (d_query_norm_f32 != nullptr);
    const bool c_f32 = (d_centers_norm_f32 != nullptr);
    const bool q_f16 = (d_query_norm_fp16 != nullptr);
    const bool c_f16 = (d_centers_norm_fp16 != nullptr);

    dim3 conv_block(256);
    dim3 conv_q_grid((n_query + conv_block.x - 1) / conv_block.x);
    dim3 conv_c_grid((n_total_clusters + conv_block.x - 1) / conv_block.x);

    if (q_f32 && c_f32) {
        qnorm_for_fusion = d_query_norm_f32;
        cnorm_for_fusion = d_centers_norm_f32;
    } else if (q_f32 && c_f16) {
        if (cudaMalloc(&d_cnorm_tmp, (size_t)n_total_clusters * sizeof(float)) != cudaSuccess) {
            cudaFree(d_inner_product_f32);
            return;
        }
        fp16_norm_to_fp32_kernel<<<conv_c_grid, conv_block, 0, stream>>>(d_centers_norm_fp16, d_cnorm_tmp, n_total_clusters);
        qnorm_for_fusion = d_query_norm_f32;
        cnorm_for_fusion = d_cnorm_tmp;
    } else if (q_f16 && c_f32) {
        if (cudaMalloc(&d_qnorm_tmp, (size_t)n_query * sizeof(float)) != cudaSuccess) {
            cudaFree(d_inner_product_f32);
            return;
        }
        fp16_norm_to_fp32_kernel<<<conv_q_grid, conv_block, 0, stream>>>(d_query_norm_fp16, d_qnorm_tmp, n_query);
        qnorm_for_fusion = d_qnorm_tmp;
        cnorm_for_fusion = d_centers_norm_f32;
    } else if (q_f16 && c_f16) {
        if (cudaMalloc(&d_qnorm_tmp, (size_t)n_query * sizeof(float)) != cudaSuccess) {
            cudaFree(d_inner_product_f32);
            return;
        }
        if (cudaMalloc(&d_cnorm_tmp, (size_t)n_total_clusters * sizeof(float)) != cudaSuccess) {
            cudaFree(d_inner_product_f32);
            cudaFree(d_qnorm_tmp);
            return;
        }
        fp16_norm_to_fp32_kernel<<<conv_q_grid, conv_block, 0, stream>>>(d_query_norm_fp16, d_qnorm_tmp, n_query);
        fp16_norm_to_fp32_kernel<<<conv_c_grid, conv_block, 0, stream>>>(d_centers_norm_fp16, d_cnorm_tmp, n_total_clusters);
        qnorm_for_fusion = d_qnorm_tmp;
        cnorm_for_fusion = d_cnorm_tmp;
    } else {
        cudaFree(d_inner_product_f32);
        return;
    }
    cudaDeviceSynchronize(); // 强行同步
    CHECK_CUDA_ERRORS;

    dim3 fill_block(256);
    dim3 fill_grid((n_query * n_probes + fill_block.x - 1) / fill_block.x);
    fill_kernel<<<fill_grid, fill_block, 0, stream>>>(d_top_nprobe_dist, FLT_MAX, n_query * n_probes);

    if (distance_mode == COSINE_DISTANCE) {
        insituann::fusion_dist_topk_warpsort::fusion_cos_topk_warpsort<float, idx_t>(
            qnorm_for_fusion,
            cnorm_for_fusion,
            d_inner_product_f32,
            n_query,
            n_total_clusters,
            n_probes,
            d_top_nprobe_dist,
            d_top_nprobe_index,
            true,
            stream);
    } else {
        insituann::fusion_dist_topk_warpsort::fusion_l2_topk_warpsort<float, idx_t>(
            qnorm_for_fusion,
            cnorm_for_fusion,
            d_inner_product_f32,
            n_query,
            n_total_clusters,
            n_probes,
            d_top_nprobe_dist,
            d_top_nprobe_index,
            true,
            stream);
    }

    if (stream) {
        cudaStreamSynchronize(stream);
    } else {
        cudaDeviceSynchronize();
    }
    if (d_qnorm_tmp) cudaFree(d_qnorm_tmp);
    if (d_cnorm_tmp) cudaFree(d_cnorm_tmp);
}
