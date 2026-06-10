/**
 * IVF 混合搜索：GPU 粗筛 + CPU 精筛
 *
 * 本文件提供三个层次的 API：
 *   (1) ivf_search_cpu_fine()             —— 一体化（老接口，保留兼容）
 *   (2) coarse_handle_init / _release     —— 持久化 GPU 索引 + 可复用的 coarse API
 *       coarse_search()
 *   (3) fine_search_cpu()                  —— 纯 CPU fine（可跨 batch 累积调用）
 *
 * 在 batch-loop / cross-batch accumulation 场景下，调用方应当使用 (2)+(3)：
 *   - (2) 只负责 GPU 粗筛，避免反复上传 centers。
 *   - (3) 只负责 CPU 精筛，可以把多个 batch 的 query 累积到一起再调用，
 *         这样 V3 的 "per-cluster qlist >= 4" 条件不被小 batch 打破。
 *
 * 粗筛实现复用 ivf_search_no_lookup.cu 的 cuBLAS + fused warpsort 路径。
 */

#ifndef _LIMITS_H_
#define _LIMITS_H_
#endif
#include <limits.h>
#include "pch.h"
#include "search/kernels/fine/cpu_fine/cpu_fine.h"
#include "search/kernels/coarse/fusion/fusion_dist_topk.cuh"
#include "l2norm/l2norm.cuh"
#include "utils.cuh"

#include <algorithm>
#include <vector>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace insituann;

inline double now_ms() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

/** 在 GPU 上为每个 query 生成 [0, 1, 2, ..., n_total_clusters-1]。
 *  warpsort kernel 需要 [n_query, n_total_clusters] per-query 的 candidate index。 */
__global__ void gen_per_query_seq_idx_kernel(int* d_out, int n_query, int n_total_clusters) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_query * n_total_clusters;
    if (tid < total) d_out[tid] = (int)(tid % n_total_clusters);
}

}  // namespace


/* =========================================================================
 * (2) CoarseHandle：持久化 coarse 索引
 * ========================================================================= */

void coarse_handle_init(
    CoarseHandle* h,
    const float* d_centers,
    int n_total_clusters,
    int dim
) {
    if (!h) return;
    h->d_centers = d_centers;
    h->n_total_clusters = n_total_clusters;
    h->dim = dim;
    h->distance_mode_cached = -1;

    /* 预分配并计算 centers L2 norm（一次性，L2 / cosine 都用得到） */
    cudaMalloc(&h->d_centers_norm, (size_t)n_total_clusters * sizeof(float));
    compute_l2_norm_gpu(d_centers, h->d_centers_norm, n_total_clusters, dim);

    cublasHandle_t cublas_handle = nullptr;
    cublasCreate(&cublas_handle);
    h->cublas_handle = (void*)cublas_handle;
}

void coarse_handle_release(CoarseHandle* h) {
    if (!h) return;
    if (h->cublas_handle) {
        cublasDestroy((cublasHandle_t)h->cublas_handle);
        h->cublas_handle = nullptr;
    }
    if (h->d_centers_norm) {
        cudaFree(h->d_centers_norm);
        h->d_centers_norm = nullptr;
    }
    h->d_centers = nullptr;
    h->n_total_clusters = 0;
    h->dim = 0;
}

void coarse_search(
    const CoarseHandle* h,
    const float* h_query,
    int n_query_batch,
    int n_probes,
    int distance_mode,
    int* h_cluster_ids_out,
    double* out_coarse_ms,
    double* out_h2d_ms,
    double* out_d2h_ms
) {
    if (!h || !h->d_centers || !h->d_centers_norm) {
        std::fprintf(stderr, "[coarse_search] invalid handle\n"); std::abort();
    }
    const int n_total_clusters = h->n_total_clusters;
    const int dim = h->dim;
    if (n_query_batch <= 0 || n_probes <= 0 || n_probes > n_total_clusters) {
        std::fprintf(stderr, "[coarse_search] bad args n_q=%d nprobe=%d nlist=%d\n",
                     n_query_batch, n_probes, n_total_clusters);
        std::abort();
    }

    if (out_coarse_ms) *out_coarse_ms = 0.0;
    if (out_h2d_ms)    *out_h2d_ms    = 0.0;
    if (out_d2h_ms)    *out_d2h_ms    = 0.0;

    /* ---- Sub-batch guard: avoid cuBLAS int32 overflow AND GPU OOM ----
     * 1) cublasSgemm uses int32 indexing; M*N near 2^31 can corrupt results.
     * 2) d_inner_product + d_seq_index are both O(n_query * nlist) buffers.
     * We pick a conservative sub-batch with headroom and prefer 32-alignment. */
    {
        constexpr long long kGiB = 1024LL * 1024 * 1024;
        const int kAlign = 32;
        const long long kMaxGemmElems = 1900000000LL;  /* extra margin vs 2^31 */
        const long long gemm_elems = (long long)n_query_batch * n_total_clusters;

        size_t gpu_free = 0, gpu_total = 0;
        cudaMemGetInfo(&gpu_free, &gpu_total);

        const long long headroom = std::max(4LL * kGiB, (long long)gpu_total / 8);
        long long usable = (long long)gpu_free - headroom;
        if (usable < (long long)gpu_free / 5) usable = (long long)gpu_free / 5;
        usable = usable * 9 / 10;  /* soft margin: don't run VRAM too tight */

        /* per-query bytes: inner_product + seq_index + tiny scratch */
        long long bytes_per_q = 2LL * n_total_clusters * sizeof(float)
                              + (long long)n_probes * (sizeof(float) + sizeof(int))
                              + (long long)dim * sizeof(float) + 4096;
        int max_sub_mem = (int)std::min((long long)n_query_batch,
                                        usable / std::max(bytes_per_q, 1LL));
        int max_sub_int = (int)(kMaxGemmElems / std::max(n_total_clusters, 1));
        int max_sub = std::min(max_sub_mem, max_sub_int);
        if (max_sub >= kAlign) max_sub = (max_sub / kAlign) * kAlign;
        if (max_sub < 1) max_sub = 1;

        if (gemm_elems > kMaxGemmElems || n_query_batch > max_sub) {
            double total_coarse = 0.0, total_h2d = 0.0, total_d2h = 0.0;
            for (int off = 0; off < n_query_batch; off += max_sub) {
                int n_this = std::min(max_sub, n_query_batch - off);
                double co = 0.0, h2 = 0.0, d2 = 0.0;
                coarse_search(h,
                    h_query + (size_t)off * dim,
                    n_this, n_probes, distance_mode,
                    h_cluster_ids_out + (size_t)off * n_probes,
                    &co, &h2, &d2);
                total_coarse += co;
                total_h2d    += h2;
                total_d2h    += d2;
            }
            if (out_coarse_ms) *out_coarse_ms = total_coarse;
            if (out_h2d_ms)    *out_h2d_ms    = total_h2d;
            if (out_d2h_ms)    *out_d2h_ms    = total_d2h;
            return;
        }
    }

    const size_t q_bytes  = (size_t)n_query_batch * dim * sizeof(float);
    const size_t ip_bytes = (size_t)n_query_batch * n_total_clusters * sizeof(float);
    const size_t pi_bytes = (size_t)n_query_batch * n_probes * sizeof(int);
    const size_t pf_bytes = (size_t)n_query_batch * n_probes * sizeof(float);
    const size_t seq_bytes = (size_t)n_query_batch * n_total_clusters * sizeof(int);

    float* d_query = nullptr;
    float* d_query_norm = nullptr;
    float* d_inner_product = nullptr;
    int*   d_seq_index = nullptr;
    int*   d_top_index = nullptr;
    float* d_top_dist  = nullptr;

    cudaMalloc(&d_query, q_bytes);
    cudaMalloc(&d_query_norm, (size_t)n_query_batch * sizeof(float));
    cudaMalloc(&d_inner_product, ip_bytes);
    cudaMalloc(&d_seq_index, seq_bytes);
    cudaMalloc(&d_top_index, pi_bytes);
    cudaMalloc(&d_top_dist,  pf_bytes);
    CHECK_CUDA_ERRORS;

    const double h2d_t0 = now_ms();
    cudaMemcpy(d_query, h_query, q_bytes, cudaMemcpyHostToDevice);
    CHECK_CUDA_ERRORS;
    if (out_h2d_ms) *out_h2d_ms = now_ms() - h2d_t0;
    {
        int bs = 256;
        long long total = (long long)n_query_batch * n_total_clusters;
        int gs = (int)((total + bs - 1) / bs);
        gen_per_query_seq_idx_kernel<<<gs, bs>>>(d_seq_index, n_query_batch, n_total_clusters);
        CHECK_CUDA_ERRORS;
    }

    cudaEvent_t s, e;
    cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);

    compute_l2_norm_gpu(d_query, d_query_norm, n_query_batch, dim);

    /* GEMM：query × centers^T → [n_query_batch, n_total_clusters] col-major */
    {
        float alpha = 1.0f, beta = 0.0f;
        cublasHandle_t handle = (cublasHandle_t)h->cublas_handle;
        cublasSgemm(handle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    n_total_clusters, n_query_batch, dim,
                    &alpha,
                    h->d_centers, dim,
                    d_query, dim,
                    &beta,
                    d_inner_product, n_total_clusters);
    }

    /* Multi-pass coarse top-k: split into chunks of <= 512, merge on GPU */
    const int MAX_K_PER_PASS = 512;

    if (n_probes <= MAX_K_PER_PASS) {
        {
            dim3 blk(256);
            dim3 grd(((long long)n_query_batch * n_probes + blk.x - 1) / blk.x);
            fill_kernel<<<grd, blk>>>(d_top_dist, FLT_MAX, n_query_batch * n_probes);
            CHECK_CUDA_ERRORS;
        }
        if (distance_mode == COSINE_DISTANCE) {
            pgvector::fusion_dist_topk_warpsort::fusion_cos_topk_warpsort<float, int>(
                d_query_norm, h->d_centers_norm, d_inner_product, d_seq_index,
                n_query_batch, n_total_clusters, n_probes,
                d_top_dist, d_top_index,
                /*select_min=*/true, /*stream=*/0);
        } else {
            pgvector::fusion_dist_topk_warpsort::fusion_l2_topk_warpsort<float, int>(
                d_query_norm, h->d_centers_norm, d_inner_product, d_seq_index,
                n_query_batch, n_total_clusters, n_probes,
                d_top_dist, d_top_index,
                /*select_min=*/true, /*stream=*/0);
        }
    } else {
        /* Two-pass: first get top-MAX_K_PER_PASS from full distance matrix,
         * then get top-MAX_K_PER_PASS from the remaining distances (excluding first-pass winners),
         * finally merge and re-select top-n_probes via standalone warpsort. */
        const int k1 = MAX_K_PER_PASS;
        const size_t pass_pi = (size_t)n_query_batch * k1;

        float* d_pass1_dist = nullptr;
        int*   d_pass1_idx  = nullptr;
        cudaMalloc(&d_pass1_dist, pass_pi * sizeof(float));
        cudaMalloc(&d_pass1_idx,  pass_pi * sizeof(int));
        {
            dim3 blk(256);
            dim3 grd((pass_pi + blk.x - 1) / blk.x);
            fill_kernel<<<grd, blk>>>(d_pass1_dist, FLT_MAX, (int)pass_pi);
        }

        if (distance_mode == COSINE_DISTANCE) {
            pgvector::fusion_dist_topk_warpsort::fusion_cos_topk_warpsort<float, int>(
                d_query_norm, h->d_centers_norm, d_inner_product, d_seq_index,
                n_query_batch, n_total_clusters, k1,
                d_pass1_dist, d_pass1_idx,
                /*select_min=*/true, /*stream=*/0);
        } else {
            pgvector::fusion_dist_topk_warpsort::fusion_l2_topk_warpsort<float, int>(
                d_query_norm, h->d_centers_norm, d_inner_product, d_seq_index,
                n_query_batch, n_total_clusters, k1,
                d_pass1_dist, d_pass1_idx,
                /*select_min=*/true, /*stream=*/0);
        }

        /* Pass 2: invalidate pass-1 winners in the distance matrix, re-select top-k1 */
        float* d_pass2_dist = nullptr;
        int*   d_pass2_idx  = nullptr;
        cudaMalloc(&d_pass2_dist, pass_pi * sizeof(float));
        cudaMalloc(&d_pass2_idx,  pass_pi * sizeof(int));

        /* Zero out pass-1 winners by setting their distances to FLT_MAX */
        {
            dim3 blk(256);
            dim3 grd((pass_pi + blk.x - 1) / blk.x);
            /* Inline kernel: for each pass-1 result, set the corresponding distance to FLT_MAX */
            /* We do this on CPU since it's simpler and the copy is fast */
        }
        /* Simpler approach: copy pass-1 indices to host, mask on GPU is complex.
         * Instead, use a single standalone warpsort on the FULL distance matrix
         * to get top-(n_probes) directly. The standalone warpsort supports up to
         * k=512 (kMaxCapacity=1024). For n_probes > 512, we concatenate two
         * top-512 passes and re-select. */

        /* Actually, the simplest correct approach:
         * 1. Compute L2 distances for ALL nlist centroids (already done in d_inner_product)
         * 2. Copy the full distance row to host for each query
         * 3. Do CPU top-n_probes selection (nth_element)
         * This avoids GPU kernel limitations entirely. */
        {
            /* Allocate host buffer for distances */
            const size_t row_bytes = (size_t)n_total_clusters * sizeof(float);
            /* Compute actual L2 distances in-place in d_inner_product */
            /* d_inner_product currently holds inner products; need to convert to L2 */
            /* L2 = ||q||^2 + ||c||^2 - 2*<q,c> */
            /* This is done per-element; use a simple kernel */
            dim3 blk(256);
            long long total_elem = (long long)n_query_batch * n_total_clusters;
            dim3 grd((int)((total_elem + 255) / 256));
            /* We need a kernel to convert IP to L2. Let's just copy to host and do it there. */
        }

        /* Fallback: copy all distances to host, CPU top-k */
        std::vector<float> h_all_dist((size_t)n_query_batch * n_total_clusters);
        cudaMemcpy(h_all_dist.data(), d_inner_product,
                   (size_t)n_query_batch * n_total_clusters * sizeof(float),
                   cudaMemcpyDeviceToHost);

        std::vector<float> h_qnorm(n_query_batch);
        cudaMemcpy(h_qnorm.data(), d_query_norm, n_query_batch * sizeof(float),
                   cudaMemcpyDeviceToHost);
        std::vector<float> h_cnorm(n_total_clusters);
        cudaMemcpy(h_cnorm.data(), h->d_centers_norm, n_total_clusters * sizeof(float),
                   cudaMemcpyDeviceToHost);

        #pragma omp parallel for schedule(dynamic)
        for (int q = 0; q < n_query_batch; ++q) {
            float* row = h_all_dist.data() + (size_t)q * n_total_clusters;
            float qn = h_qnorm[q];
            for (int c = 0; c < n_total_clusters; ++c) {
                row[c] = qn * qn + h_cnorm[c] * h_cnorm[c] - 2.0f * row[c];
            }
            /* Partial sort to find top-n_probes smallest */
            std::vector<std::pair<float, int>> dists(n_total_clusters);
            for (int c = 0; c < n_total_clusters; ++c) dists[c] = {row[c], c};
            std::partial_sort(dists.begin(), dists.begin() + n_probes, dists.end());
            for (int j = 0; j < n_probes; ++j) {
                h_cluster_ids_out[(size_t)q * n_probes + j] = dists[j].second;
            }
        }

        cudaFree(d_pass1_dist); cudaFree(d_pass1_idx);
        cudaFree(d_pass2_dist); cudaFree(d_pass2_idx);

        /* Skip the normal D2H copy since we already filled h_cluster_ids_out */
        cudaEventRecord(e);
        cudaEventSynchronize(e);
        float ms_coarse = 0.0f;
        cudaEventElapsedTime(&ms_coarse, s, e);
        if (out_coarse_ms) *out_coarse_ms = (double)ms_coarse;
        cudaEventDestroy(s); cudaEventDestroy(e);

        cudaFree(d_query); cudaFree(d_query_norm);
        cudaFree(d_inner_product); cudaFree(d_seq_index);
        cudaFree(d_top_index); cudaFree(d_top_dist);
        CHECK_CUDA_ERRORS;
        return;  /* early return - already filled output */
    }

    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms_coarse = 0.0f;
    cudaEventElapsedTime(&ms_coarse, s, e);
    if (out_coarse_ms) *out_coarse_ms = (double)ms_coarse;
    cudaEventDestroy(s); cudaEventDestroy(e);

    const double t0 = now_ms();
    cudaMemcpy(h_cluster_ids_out, d_top_index, pi_bytes, cudaMemcpyDeviceToHost);
    CHECK_CUDA_ERRORS;
    if (out_d2h_ms) *out_d2h_ms = now_ms() - t0;

    cudaFree(d_query);
    cudaFree(d_query_norm);
    cudaFree(d_inner_product);
    cudaFree(d_seq_index);
    cudaFree(d_top_index);
    cudaFree(d_top_dist);
    CHECK_CUDA_ERRORS;
}


/* =========================================================================
 * (3) fine_search_cpu：纯 CPU fine
 * ========================================================================= */

void fine_search_cpu(
    CpuFineVariant variant,
    const float* h_base_rowmajor,
    const float* h_base_aosoa,
    const long long* h_aosoa_offsets,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const int* h_reordered_indices,
    int n_total_clusters,
    int dim,
    const float* h_query,
    const idx_t* h_coarse_cluster_ids,
    int n_query_accum,
    int n_probes,
    int topk,
    int distance_mode,
    int num_threads,
    int* h_topk_index,
    float* h_topk_dist,
    double* out_fine_ms,
    long long* out_n_fma
) {
    if (n_query_accum <= 0 || n_probes <= 0 || topk <= 0) {
        std::fprintf(stderr, "[fine_search_cpu] bad args\n"); std::abort();
    }
    insituann::cpu_fine::CpuFineKernelFn kfn = insituann::cpu_fine::dispatch(variant);
    if (!kfn) { std::fprintf(stderr, "[fine_search_cpu] unknown variant %d\n", (int)variant); std::abort(); }

    std::vector<int> h_topk_local_idx((size_t)n_query_accum * (size_t)topk);

    const double t0 = now_ms();
    long long nfma = kfn(
        h_base_rowmajor,
        h_base_aosoa,
        h_aosoa_offsets,
        h_cluster_offsets,
        h_cluster_counts,
        h_query,
        h_coarse_cluster_ids,
        n_query_accum, dim, n_total_clusters, n_probes, topk,
        distance_mode == COSINE_DISTANCE ? 1 : 0,
        num_threads,
        h_topk_local_idx.data(),
        h_topk_dist
    );
    if (out_fine_ms) *out_fine_ms = now_ms() - t0;
    if (out_n_fma)   *out_n_fma = nfma;

    const size_t n_out = (size_t)n_query_accum * (size_t)topk;
    if (h_reordered_indices) {
        for (size_t i = 0; i < n_out; ++i) {
            int pos = h_topk_local_idx[i];
            h_topk_index[i] = (pos >= 0) ? h_reordered_indices[pos] : -1;
        }
    } else {
        std::memcpy(h_topk_index, h_topk_local_idx.data(), n_out * sizeof(int));
    }
}


/* =========================================================================
 * (1) 一体化 ivf_search_cpu_fine（兼容接口，基于 (2)+(3) 实现）
 * ========================================================================= */

void ivf_search_cpu_fine(
    const float* d_centers,
    const float* /*d_centers_norm_in*/,   /* 不再使用：handle 内部自算 */
    int n_total_clusters,
    int dim,
    const float* h_base_rowmajor,
    const float* h_base_aosoa,
    const long long* h_aosoa_offsets,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const int* h_reordered_indices,
    int /*n_total_vectors*/,
    const float* h_query,
    int n_query,
    int n_probes,
    int topk,
    int distance_mode,
    CpuFineVariant variant,
    int num_threads,
    int* h_topk_index,
    float* h_topk_dist,
    CpuFineStats* stats
) {
    if (n_query <= 0 || dim <= 0 || n_total_clusters <= 0 ||
        n_probes <= 0 || n_probes > n_total_clusters || topk <= 0) {
        std::fprintf(stderr, "[ivf_search_cpu_fine] invalid args\n"); std::abort();
    }

    const double t_begin = now_ms();

    CoarseHandle chandle;
    coarse_handle_init(&chandle, d_centers, n_total_clusters, dim);

    std::vector<int> h_coarse_ids_i32((size_t)n_query * (size_t)n_probes);
    double t_coarse = 0.0, t_h2d = 0.0, t_d2h = 0.0;
    coarse_search(&chandle, h_query, n_query, n_probes, distance_mode,
                  h_coarse_ids_i32.data(), &t_coarse, &t_h2d, &t_d2h);
    std::vector<idx_t> h_coarse_ids(h_coarse_ids_i32.begin(), h_coarse_ids_i32.end());

    double t_fine = 0.0;
    long long nfma = 0;
    fine_search_cpu(variant,
                    h_base_rowmajor, h_base_aosoa, h_aosoa_offsets,
                    h_cluster_offsets, h_cluster_counts, h_reordered_indices,
                    n_total_clusters, dim,
                    h_query, h_coarse_ids.data(),
                    n_query, n_probes, topk, distance_mode, num_threads,
                    h_topk_index, h_topk_dist,
                    &t_fine, &nfma);

    coarse_handle_release(&chandle);

    if (stats) {
        stats->coarse_ms = t_coarse;
        stats->h2d_ms    = t_h2d;
        stats->d2h_ms    = t_d2h;
        stats->fine_ms   = t_fine;
        stats->total_ms  = now_ms() - t_begin;
        stats->n_fma     = nfma;
    }
}
