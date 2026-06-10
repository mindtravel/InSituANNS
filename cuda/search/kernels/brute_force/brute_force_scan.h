#ifndef BRUTE_FORCE_SCAN_H
#define BRUTE_FORCE_SCAN_H

#include "utils/pch.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>

/**
 * Brute force scan 主函数（设备端）- 数据已在设备端
 *
 * @param d_query_fp16 查询向量 [n_query, n_dim] (FP16)
 * @param d_data_fp16 数据向量 [n_data, n_dim] (FP16)
 * @param d_query_norm_f32 查询向量的 L2 范数 [n_query] (FP32)
 * @param d_data_norm_f32 数据向量的 L2 范数 [n_data] (FP32)
 * @param n_query 查询数量
 * @param n_data 数据数量
 * @param n_dim 维度
 * @param k 要选择的 topk 数量
 * @param distance_mode 距离类型 (L2_DISTANCE 或 COSINE_DISTANCE)
 * @param d_topk_dist 输出：topk 距离 [n_query, k] (FP32)
 * @param d_topk_index 输出：topk 索引 [n_query, k]
 * @param stream CUDA 流
 */
void brute_force_scan_gemmex_topk(
    const __half* d_query_fp16,
    const __half* d_data_fp16,
    const float* d_query_norm_f32,
    const float* d_data_norm_f32,
    int n_query,
    int n_data,
    int n_dim,
    int k,
    int distance_mode,
    float* d_topk_dist,
    idx_t* d_topk_index,
    cudaStream_t stream);

/**
 * 简化的暴力扫描接口（包含内存分配和 FP32->FP16 转换）
 *
 * @param h_query 主机端查询向量 [n_query, n_dim] (FP32)
 * @param h_data 主机端数据向量 [n_data, n_dim] (FP32)
 * @param n_query 查询数量
 * @param n_data 数据数量
 * @param n_dim 维度
 * @param k 要选择的 topk 数量
 * @param distance_mode 距离类型 (L2_DISTANCE 或 COSINE_DISTANCE)
 * @param h_topk_dist 输出：主机端 topk 距离 [n_query, k] (FP32)
 * @param h_topk_index 输出：主机端 topk 索引 [n_query, k]
 */
void brute_force_scan(
    const float* h_query,
    const float* h_data,
    int n_query,
    int n_data,
    int n_dim,
    int k,
    int distance_mode,
    float* h_topk_dist,
    idx_t* h_topk_index);

/**
 * 暴力扫描接口（数据已在设备端）- 数据集常驻显存场景
 *
 * @param d_query_f32 设备端查询向量 [n_query, n_dim] (FP32)
 * @param d_data_f32 设备端数据向量 [n_data, n_dim] (FP32)
 * @param n_query 查询数量
 * @param n_data 数据数量
 * @param n_dim 维度
 * @param k 要选择的 topk 数量
 * @param distance_mode 距离类型 (L2_DISTANCE 或 COSINE_DISTANCE)
 * @param d_topk_dist 输出：设备端 topk 距离 [n_query, k] (FP32)
 * @param d_topk_index 输出：设备端 topk 索引 [n_query, k]
 * @param enable_timing 是否启用 CUDATimer 计时
 */
void brute_force_scan_device_data(
    const float* d_query_f32,
    const float* d_data_f32,
    int n_query,
    int n_data,
    int n_dim,
    int k,
    int distance_mode,
    float* d_topk_dist,
    idx_t* d_topk_index,
    bool enable_timing = true);

/**
 * 分块暴力扫描接口 - 支持数据集大于显存
 * 将数据集分成多个chunks，逐个加载到显存计算
 *
 * @param h_query 主机端查询向量 [n_query, n_dim] (FP32)
 * @param h_data 主机端数据向量 [n_data, n_dim] (FP32)
 * @param n_query 查询数量
 * @param n_data 数据数量
 * @param n_dim 维度
 * @param k 要选择的 topk 数量
 * @param distance_mode 距离类型 (L2_DISTANCE 或 COSINE_DISTANCE)
 * @param h_topk_dist 输出：主机端 topk 距离 [n_query, k] (FP32)
 * @param h_topk_index 输出：主机端 topk 索引 [n_query, k]
 * @param max_chunk_size_mb 每个数据块的最大大小(MB)，0表示自动计算
 * @param enable_timing 是否启用计时
 */
void brute_force_scan_chunked(
    const float* h_query,
    const float* h_data,
    int n_query,
    int n_data,
    int n_dim,
    int k,
    int distance_mode,
    float* h_topk_dist,
    idx_t* h_topk_index,
    size_t max_chunk_size_mb = 0,
    bool enable_timing = true);

#endif // BRUTE_FORCE_SCAN_H
