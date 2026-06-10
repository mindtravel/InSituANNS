#include "kmeans.cuh"
#include "utils/utils.cuh"
#include "clustering/utils.cuh"
#include "l2norm/l2norm.cuh"
#include <cublas_v2.h>
#include <cub/cub.cuh>
#include <cstdio>
#include <cstdlib>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/transform.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

// ============================================================
// StreamEnv Implementation
// ============================================================

void StreamEnv::allocate(int B, int Ktile, int dot_B) {
    if (dot_B <= 0) {
        dot_B = B;
    }
    cudaMalloc(&d_xnorm2,    sizeof(float) * (size_t)B);
    cudaMalloc(&d_best_dist2, sizeof(float) * (size_t)B);
    cudaMalloc(&d_best_idx,   sizeof(idx_t)   * (size_t)B);
    cudaMalloc(&d_dot,        sizeof(float) * (size_t)dot_B * (size_t)Ktile);
}

void StreamEnv::allocate_accum_sort(int B, int k) {
    cudaMalloc(&d_sorted_keys, sizeof(idx_t) * (size_t)B);
    cudaMalloc(&d_sorted_vals, sizeof(idx_t) * (size_t)B);
    cudaMalloc(&d_sample_idx,  sizeof(idx_t) * (size_t)B);
    cudaMalloc(&d_unique_ids,  sizeof(int) * (size_t)B);
    cudaMalloc(&d_run_counts,  sizeof(int) * (size_t)B);
    cudaMalloc(&d_run_offsets, sizeof(int) * ((size_t)B + 1));
    cudaMalloc(&d_num_runs,    sizeof(int));
    cudaMallocHost(&h_num_runs, sizeof(int));

    // 预查询 CUB 所需临时存储大小（取三个操作的最大值）
    size_t bytes_sort = 0, bytes_rle = 0, bytes_scan = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, bytes_sort,
        d_best_idx, d_sorted_keys,   // key: assign
        d_sample_idx, d_sorted_vals, // val: sample index
        B, 0, static_cast<int>(std::ceil(std::log2(static_cast<double>(k) + 1))));
    cub::DeviceRunLengthEncode::Encode(
        nullptr, bytes_rle,
        d_sorted_keys, d_unique_ids, d_run_counts, d_num_runs, B);
    cub::DeviceScan::ExclusiveSum(
        nullptr, bytes_scan,
        d_run_counts, d_run_offsets, B);

    cub_tmp_bytes = std::max({bytes_sort, bytes_rle, bytes_scan});
    cudaMalloc(&d_cub_tmp, cub_tmp_bytes);
}

void StreamEnv::free() {
    if (d_xnorm2)    { cudaFree(d_xnorm2);    d_xnorm2 = nullptr; }
    if (d_best_dist2) { cudaFree(d_best_dist2); d_best_dist2 = nullptr; }
    if (d_best_idx)   { cudaFree(d_best_idx);   d_best_idx = nullptr; }
    if (d_dot)        { cudaFree(d_dot);        d_dot = nullptr; }
    if (d_sorted_keys) { cudaFree(d_sorted_keys); d_sorted_keys = nullptr; }
    if (d_sorted_vals) { cudaFree(d_sorted_vals); d_sorted_vals = nullptr; }
    if (d_sample_idx)  { cudaFree(d_sample_idx);  d_sample_idx = nullptr; }
    if (d_unique_ids)  { cudaFree(d_unique_ids);  d_unique_ids = nullptr; }
    if (d_run_counts)  { cudaFree(d_run_counts);  d_run_counts = nullptr; }
    if (d_run_offsets) { cudaFree(d_run_offsets); d_run_offsets = nullptr; }
    if (d_num_runs)    { cudaFree(d_num_runs);    d_num_runs = nullptr; }
    if (h_num_runs)    { cudaFreeHost(h_num_runs); h_num_runs = nullptr; }
    if (d_cub_tmp)     { cudaFree(d_cub_tmp);     d_cub_tmp = nullptr; }
    cub_tmp_bytes = 0;
}

// ============================================================
// perform_assignment_only Implementation
// ============================================================

void perform_assignment_only(
    const KMeansCase& cfg,
    const float* h_data,
    idx_t* d_assign,
    const float* d_centroids,
    float* d_cnorm2,
    StreamEnv& env,
    float* d_data_buffer,
    cudaStream_t stream,
    cublasHandle_t handle,
    int B,
    int Ktile,
    int n,
    int dim,
    int k,
    float* d_objective_sum
) {
    const float alpha = 1.f;
    const float beta = 0.f;

    // 计算 centroid 范数（如果还没有计算）
    compute_l2_squared_gpu(d_centroids, d_cnorm2, k, dim, L2NORM_AUTO, stream);
    if (d_objective_sum) {
        cudaMemsetAsync(d_objective_sum, 0, sizeof(float), stream);
    }

    // 分块处理数据点
    for (int base = 0; base < n; base += B) {
        int curB = std::min(B, n - base);

        // 使用传入的数据缓冲区（复用外部已分配的显存，避免循环内分配/释放）
        float* d_data_cur = d_data_buffer;

        // H2D 传输当前 batch 数据
        cudaMemcpyAsync(d_data_cur, h_data + (size_t)base * dim,
                       sizeof(float) * (size_t)curB * dim,
                       cudaMemcpyHostToDevice, stream);

        // xnorm2 for this batch
        compute_l2_squared_gpu(d_data_cur, env.d_xnorm2, curB, dim, L2NORM_AUTO, stream);

        // init best_dist2 = +inf, best_idx = 0
        {
            int threads = 256;
            int blocks = (curB + threads - 1) / threads;
            kernel_init_best<<<blocks, threads, 0, stream>>>(env.d_best_dist2, env.d_best_idx, curB);
        }

        // centroid 分块 Ktile
        for (int cbase = 0; cbase < k; cbase += Ktile) {
            int curK = std::min(Ktile, k - cbase);

            const float* A = d_centroids + (size_t)cbase * dim;
            const float* Bm = d_data_cur;
            float* Cc = env.d_dot;

            // 设置cuBLAS流
            cublas_check(cublasSetStream(handle, stream), "cublasSetStream");

            // GEMM: dotT[curB,curK] (col-major) = Xcm^T[curB,dim] * Ccm[dim,curK]
            cublas_check(
                cublasSgemm(
                    handle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    curB, curK, dim,
                    &alpha,
                    Bm, dim,
                    A, dim,
                    &beta,
                    Cc, curB
                ),
                "cublasSgemm(Xcm^T * Ccm)"
            );

            // 更新best
            {
                int threads = 256;
                int blocks = (curB + threads - 1) / threads;
                kernel_update_best_from_dotT<<<blocks, threads, 0, stream>>>(
                    env.d_dot, env.d_xnorm2, d_cnorm2,
                    curB, curK, cbase,
                    env.d_best_idx, env.d_best_dist2
                );
            }
        }

        // 写回assign
        cudaMemcpyAsync(d_assign + base, env.d_best_idx, sizeof(idx_t) * (size_t)curB,
                       cudaMemcpyDeviceToDevice, stream);

        if (d_objective_sum) {
            const int reduce_threads = 256;
            const int reduce_blocks = (curB + reduce_threads - 1) / reduce_threads;
            const int reduce_shmem = reduce_threads * sizeof(float);
            kernel_reduce_sum<<<reduce_blocks, reduce_threads, reduce_shmem, stream>>>(
                env.d_best_dist2,
                d_objective_sum,
                curB);
        }
    }

    cudaStreamSynchronize(stream);
}

// ============================================================
// GPU Kernels Implementation
// ============================================================

/**
 * Kernel: 对 best_dist2 数组求和（block reduce）
 * 使用共享内存进行 block 内规约，然后原子加到一个全局累加器
 */
 __global__ void kernel_reduce_sum(
    const float* __restrict__ data,
    float* __restrict__ output,  // 单个 float 的累加器
    int n
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // 每个线程加载一个元素
    float val = (i < n) ? data[i] : 0.0f;

    // Block 内规约
    sdata[tid] = val;
    __syncthreads();

    // 规约：使用 warp shuffle + shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Block 0 的第一个线程原子加
    if (tid == 0) {
        atomicAdd(output, sdata[0]);
    }
}

__global__ void kernel_update_centroids(
    float* __restrict__ centroids,   // [k, dim]
    const float* __restrict__ accum, // [k, dim]
    const int* __restrict__ counts,  // [k]
    int k, int dim
) {
    int c = blockIdx.x;
    int j = threadIdx.x;
    if (c >= k) return;

    int cnt = counts[c];
    if (cnt <= 0) return;  // keep old centroid
    float inv = 1.0f / (float)cnt;

    for (int col = j; col < dim; col += blockDim.x) {
        centroids[(size_t)c * dim + col] = accum[(size_t)c * dim + col] * inv;
    }
}

/**
 * Kernel: Minibatch更新聚类中心（使用自适应学习率）
 * 学习率公式：lr = 1 / (total_count + 1)
 * 更新公式：centroid_new = (1 - lr) * centroid_old + lr * (accum / count)
 */
__global__ void kernel_update_centroids_minibatch(
    float* __restrict__ centroids,      // [k, dim] (in/out)
    const float* __restrict__ accum,     // [k, dim]
    const int* __restrict__ counts,      // [k]
    int* __restrict__ total_counts,      // [k] (in/out)
    int k, int dim
) {
    int c = blockIdx.x;
    int j = threadIdx.x;
    if (c >= k) return;

    int count = counts[c];
    if (count <= 0) return;  // 如果minibatch中没有分配到点，不更新

    // 修复：先读取更新前的total_count（用于计算学习率）
    // 注意：由于每个block只处理一个centroid，且所有线程同步执行，这里不需要原子操作
    // 但为了线程安全，第一个线程读取，其他线程等待
    __shared__ int old_total;
    __shared__ float lr_shared;
    if (j == 0) {
        old_total = total_counts[c];
        // 计算自适应学习率：lr = 1 / (old_total + 1)
        // 注意：old_total是累计分配到的点的总数
        // 使用更新前的值，因为学习率应该反映"当前对旧centroid的信任程度"
        // 学习率会随着分配到的点增多而减小，确保收敛
        lr_shared = 1.0f / ((float)old_total + 1.0f);
        // 更新total_counts（在计算完学习率后）
        total_counts[c] = old_total + count;
    }
    __syncthreads();

    float lr = lr_shared;
    float inv_count = 1.0f / (float)count;

    // 每个线程处理dim的一部分
    for (int col = j; col < dim; col += blockDim.x) {
        size_t idx = (size_t)c * dim + col;
        float avg = accum[idx] * inv_count;  // minibatch中该centroid的平均值
        float old_val = centroids[idx];
        centroids[idx] = (1.0f - lr) * old_val + lr * avg;
    }
}

// ============================================================
// GEMM-based KMeans Kernels
// ============================================================

/**
 * Kernel: 初始化最佳匹配（best_dist2 = INF, best_idx = 0）
 */
__global__ void kernel_init_best(
    float* __restrict__ best_dist2,
    idx_t* __restrict__ best_idx,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        best_dist2[i] = 3.402823e38f;  // FLT_MAX
        best_idx[i] = 0;
    }
}

/**
 * Kernel: 从 GEMM 结果（col-major dotT [curB, curK]）更新最佳匹配
 *
 * dotT: [curB, curK] col-major，即 dotT(i, t) = dotT[i + t*curB] = dot(data[i], centroid[cbase+t])
 * 相邻线程 i, i+1 读 dotT[i + t*curB] 和 dotT[i+1 + t*curB]，地址连续 → coalesced
 */
__global__ void kernel_update_best_from_dotT(
    const float* __restrict__ dotT,      // [curB, curK] col-major
    const float* __restrict__ xnorm2,     // [curB]
    const float* __restrict__ cnorm2_global,  // [k] 全局centroid范数
    int curB,
    int curK,
    int cbase,                            // centroid起始偏移
    idx_t* __restrict__ best_idx,          // [curB]
    float* __restrict__ best_dist2        // [curB]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= curB) return;

    const float xn = xnorm2[i];
    float bestd = best_dist2[i];
    idx_t bestc = best_idx[i];

    const int unroll_factor = 4;
    int t = 0;

    for (; t + unroll_factor <= curK; t += unroll_factor) {
        #pragma unroll
        for (int u = 0; u < unroll_factor; ++u) {
            int tidx = t + u;
            float dot = dotT[i + (size_t)tidx * curB];
            float cn = cnorm2_global[cbase + tidx];
            float d2 = xn + cn - 2.f * dot;
            if (d2 < bestd) {
                bestd = d2;
                bestc = cbase + tidx;
            }
        }
    }

    for (; t < curK; ++t) {
        float dot = dotT[i + (size_t)t * curB];
        float cn = cnorm2_global[cbase + t];
        float d2 = xn + cn - 2.f * dot;
        if (d2 < bestd) {
            bestd = d2;
            bestc = cbase + t;
        }
    }

    best_dist2[i] = bestd;
    best_idx[i] = bestc;
}

/**
 * Kernel: 从 GEMM 结果（col-major dotT [curB, curK]）更新最佳匹配（Warp规约版本）
 *
 * 每个 warp 协作处理一个数据点，在 warp 内进行 min 规约
 */
__global__ void kernel_update_best_from_dotT_warp_reduce(
    const float* __restrict__ dotT,      // [curB, curK] col-major
    const float* __restrict__ xnorm2,     // [curB]
    const float* __restrict__ cnorm2_global,  // [k] 全局centroid范数
    int curB,
    int curK,
    int cbase,                            // centroid起始偏移
    int* __restrict__ best_idx,          // [curB]
    float* __restrict__ best_dist2        // [curB]
) {
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    const int warp_count = (blockDim.x + 31) / 32;
    const int data_idx = blockIdx.x * warp_count + warp_id;

    if (data_idx >= curB) return;

    const float xn = xnorm2[data_idx];
    float bestd = (lane_id == 0) ? best_dist2[data_idx] : 3.402823e38f;
    int bestc = (lane_id == 0) ? best_idx[data_idx] : -1;

    // 每个 lane 以 stride-32 遍历 centroid，相邻 lane 读连续地址 → coalesced
    for (int t = lane_id; t < curK; t += 32) {
        float dot = dotT[data_idx + (size_t)t * curB];
        float cn = cnorm2_global[cbase + t];
        float d2 = xn + cn - 2.f * dot;
        if (d2 < bestd) {
            bestd = d2;
            bestc = cbase + t;
        }
    }

    // Warp shuffle 规约：找到 warp 内的最小值
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_d = __shfl_down_sync(0xffffffff, bestd, offset);
        int other_c = __shfl_down_sync(0xffffffff, bestc, offset);
        if (other_d < bestd) {
            bestd = other_d;
            bestc = other_c;
        }
    }

    // Lane 0 写入结果
    if (lane_id == 0) {
        best_dist2[data_idx] = bestd;
        best_idx[data_idx] = bestc;
    }
}

/**
 * Kernel: 从分配结果累加（用于 GEMM 版本）- 优化版本
 * 优化策略：
 * 1. 循环展开以减少循环开销
 * 2. 使用更高效的内存访问模式
 * 3. 对小维度完全展开
 */
__global__ void kernel_accum_from_assign(
    const float* __restrict__ data,   // [n, dim]
    int n, int dim,
    const idx_t* __restrict__ assign, // [n]
    float* __restrict__ accum,    // [k, dim]
    int* __restrict__ counts      // [k]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    idx_t c = assign[i];
    int base = i * dim;

    // 更新 counts
    atomicAdd(&counts[c], 1);

    // 更新 accum，使用循环展开优化
    float* acc = accum + (size_t)c * dim;

    // 根据维度大小选择不同的展开策略
    if (dim <= 4) {
        // 极小维度：完全展开
        if (dim >= 1) atomicAdd(&acc[0], data[base + 0]);
        if (dim >= 2) atomicAdd(&acc[1], data[base + 1]);
        if (dim >= 3) atomicAdd(&acc[2], data[base + 2]);
        if (dim >= 4) atomicAdd(&acc[3], data[base + 3]);
    } else if (dim <= 16) {
        // 小维度：部分展开（每次4个）
        int j = 0;
        #pragma unroll 4
        for (; j + 4 <= dim; j += 4) {
            atomicAdd(&acc[j], data[base + j]);
            atomicAdd(&acc[j+1], data[base + j+1]);
            atomicAdd(&acc[j+2], data[base + j+2]);
            atomicAdd(&acc[j+3], data[base + j+3]);
        }
        // 处理剩余元素
        for (; j < dim; ++j) {
            atomicAdd(&acc[j], data[base + j]);
        }
    } else {
        // 大维度：使用更大的展开因子
        int j = 0;
        #pragma unroll 8
        for (; j + 8 <= dim; j += 8) {
            atomicAdd(&acc[j], data[base + j]);
            atomicAdd(&acc[j+1], data[base + j+1]);
            atomicAdd(&acc[j+2], data[base + j+2]);
            atomicAdd(&acc[j+3], data[base + j+3]);
            atomicAdd(&acc[j+4], data[base + j+4]);
            atomicAdd(&acc[j+5], data[base + j+5]);
            atomicAdd(&acc[j+6], data[base + j+6]);
            atomicAdd(&acc[j+7], data[base + j+7]);
        }
        // 处理剩余元素
        for (; j < dim; ++j) {
            atomicAdd(&acc[j], data[base + j]);
        }
    }
}


/**
 * Kernel: Sort-by-cluster 分段累加（无 atomic 竞争版本）
 *
 * 每个 Block 处理一个活跃 cluster 的所有样本。
 * 线程以 stride=blockDim.x 遍历 dim_v4 个 float4 分量，对该 cluster 内所有样本做局部累加，
 * 最后用单次 atomicAdd 写回全局 accum（每个 Block 对同一地址只写一次，竞争极低）。
 */
__global__ void kernel_segmented_accum_v2(
    const float4* __restrict__ data4,
    const idx_t*   __restrict__ sorted_indices,
    const int*   __restrict__ cluster_offsets,
    const int*   __restrict__ active_clusters,
    float*       __restrict__ accum,
    int*         __restrict__ counts,
    int num_active, int dim_v4
) {
    const int idx = blockIdx.x;
    if (idx >= num_active) return;

    const int cluster_id = active_clusters[idx];
    const int seg_start  = cluster_offsets[idx];
    const int seg_end    = cluster_offsets[idx + 1];
    const int seg_len    = seg_end - seg_start;

    // 只让 thread 0 更新 count（一次 atomicAdd，无竞争）
    if (threadIdx.x == 0)
        atomicAdd(&counts[cluster_id], seg_len);

    // 每个线程负责 dim_v4 中的若干 float4 分量
    for (int d = threadIdx.x; d < dim_v4; d += blockDim.x) {
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int i = seg_start; i < seg_end; ++i) {
            const float4 v = data4[(size_t)sorted_indices[i] * dim_v4 + d];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        // 同一 Block 内不同线程写不同地址，不同 Block 写不同 cluster → 无竞争
        float* out = accum + (size_t)cluster_id * (dim_v4 * 4) + (size_t)d * 4;
        atomicAdd(out + 0, sum.x);
        atomicAdd(out + 1, sum.y);
        atomicAdd(out + 2, sum.z);
        atomicAdd(out + 3, sum.w);
    }
}

// ============================================================
// Vector Reordering Kernels
// ============================================================

/**
 * Kernel: 计算每个cluster内的索引位置
 * 对于每个向量，计算它在所属cluster内的位置
 */
__global__ void kernel_compute_cluster_indices(
    const int* __restrict__ assign,      // [n]
    int* __restrict__ cluster_indices,   // [n] 输出：每个向量在其cluster内的索引
    int* __restrict__ cluster_counts,    // [k] 输入输出：每个cluster的计数（需要原子操作）
    int n, int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int cluster_id = assign[idx];
    if (cluster_id >= 0 && cluster_id < k) {
        // 原子增加计数，并获取该向量在cluster内的位置
        int pos = atomicAdd(&cluster_counts[cluster_id], 1);
        cluster_indices[idx] = pos;
    } else {
        cluster_indices[idx] = -1;  // 无效的cluster ID
    }
}

/**
 * Kernel: Exclusive scan (前缀和)
 * 计算 offsets[i] = sum(counts[0..i-1])
 * 例如：counts = [2, 3, 1]，则offsets = [0, 2, 5]
 *
 * 注意：这个kernel使用单个线程串行计算，确保正确性
 */
__global__ void kernel_exclusive_scan(
    const int* __restrict__ counts,   // [k]
    int* __restrict__ offsets,        // [k]
    int k
) {
    // 只让第一个线程执行，确保串行计算
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int sum = 0;
        for (int i = 0; i < k; ++i) {
            offsets[i] = sum;
            sum += counts[i];
        }
    }
}

/**
 * Kernel: 根据cluster和cluster内索引重排向量
 */
__global__ void kernel_reorder_vectors_by_cluster(
    const float* __restrict__ data_in,   // [n, dim]
    const int* __restrict__ assign,      // [n]
    const int* __restrict__ cluster_offsets,  // [k]
    const int* __restrict__ cluster_indices,   // [n]
    float* __restrict__ data_out,        // [n, dim]
    int n, int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int cluster_id = assign[idx];
    int cluster_idx = cluster_indices[idx];

    if (cluster_id >= 0 && cluster_idx >= 0) {
        // 计算重排后的位置
        int out_pos = cluster_offsets[cluster_id] + cluster_idx;

        // 复制向量
        for (int d = 0; d < dim; ++d) {
            data_out[(size_t)out_pos * dim + d] = data_in[(size_t)idx * dim + d];
        }
    }
}
