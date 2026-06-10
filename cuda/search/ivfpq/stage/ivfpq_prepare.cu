#ifndef _LIMITS_H_
#define _LIMITS_H_
#endif
#include <limits.h>

#include "search/ivfpq/ivfpq_search_ctx.h"
#include "search/ivfpq/stage/ivfpq_stages.cuh"
#include "search/ivfpq/stage/residual_pq_gpu_combos.h"
#include "search/kernels/coarse/topk/coarse_l2_topk_policy.h"
#include "search/kernels/coarse/topk/coarse_l2_tile_topk.cuh"
#include "l2norm/l2norm.cuh"
#include "l2norm/l2norm_fp16.cuh"
#include "quantization/linear/prepare_fp16_host.h"
#include "cpu/utils/cpu_affinity.h"
#include "utils/check_cuda_error.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>
#include <cub/cub.cuh>

namespace {

static int normalize_query_batch_size(int requested_batch_size, int n_query) {
    if (requested_batch_size <= 0 || requested_batch_size >= n_query) {
        return n_query;
    }
    return requested_batch_size;
}

static long long coarse_budget_usable_bytes(
    size_t gpu_free,
    size_t gpu_total,
    size_t reserved_after_coarse_bytes)
{
    constexpr long long kGiB = 1024LL * 1024 * 1024;
    const long long headroom = std::max(4LL * kGiB, (long long)gpu_total / 8);
    if (reserved_after_coarse_bytes == 0) {
        long long usable = (long long)gpu_free - headroom;
        if (usable < (long long)gpu_free / 5) usable = (long long)gpu_free / 5;
        return usable * 9 / 10;
    }

    const long long reserved = (long long)std::min(
        reserved_after_coarse_bytes,
        (size_t)std::numeric_limits<long long>::max());
    long long usable = (long long)gpu_free - reserved - headroom;
    if (usable <= 0) {
        // Keep coarse buffers minimal; later large RPQ allocations should get priority.
        usable = std::max(16LL * 1024 * 1024, (long long)gpu_free / 64);
    }
    return usable * 9 / 10;
}

static int choose_coarse_sub_batch_size(
    int query_batch_size,
    int n_total_clusters,
    int n_probes,
    int dim,
    size_t reserved_after_coarse_bytes)
{
    if (query_batch_size <= 0) return query_batch_size;

    constexpr long long kMaxGemmElems = 1900000000LL;
    constexpr int kAlign = 32;

    size_t gpu_free = 0, gpu_total = 0;
    if (cudaMemGetInfo(&gpu_free, &gpu_total) != cudaSuccess) {
        return query_batch_size;
    }

    long long usable = coarse_budget_usable_bytes(
        gpu_free, gpu_total, reserved_after_coarse_bytes);

    const long long bytes_per_query =
        (long long)n_total_clusters * sizeof(float) +
        (long long)n_probes * (sizeof(float) + sizeof(idx_t)) +
        (long long)dim * sizeof(float) +
        (long long)dim * sizeof(__half) +
        4096;
    int max_sub_mem = (int)std::min(
        (long long)query_batch_size,
        usable / std::max(bytes_per_query, 1LL));
    int max_sub_int = (int)(kMaxGemmElems / std::max(n_total_clusters, 1));
    int max_sub = std::min(max_sub_mem, max_sub_int);
    if (max_sub < 1) max_sub = 1;
    if (max_sub >= kAlign) max_sub = (max_sub / kAlign) * kAlign;
    if (max_sub < 1) max_sub = 1;

    if (max_sub < query_batch_size) {
        std::fprintf(stderr,
                     "[ivfpq_prepare] coarse auto-tiling enabled: "
                     "coarse_sub_batch_size=%d (query_batch_size=%d, nlist=%d, nprobe=%d)\n",
                     max_sub, query_batch_size, n_total_clusters, n_probes);
    }
    return max_sub;
}

static int choose_coarse_cluster_tile_size(
    int coarse_batch_size,
    int n_total_clusters,
    int n_probes,
    size_t reserved_after_coarse_bytes)
{
    if (coarse_batch_size <= 0 || n_total_clusters <= 0) return n_total_clusters;

    constexpr long long kMaxGemmElems = 1900000000LL;
    constexpr int kAlign = 256;

    size_t gpu_free = 0, gpu_total = 0;
    if (cudaMemGetInfo(&gpu_free, &gpu_total) != cudaSuccess) {
        return n_total_clusters;
    }

    long long usable = coarse_budget_usable_bytes(
        gpu_free, gpu_total, reserved_after_coarse_bytes);

    const long long bytes_per_cluster =
        (long long)coarse_batch_size * (sizeof(float) + sizeof(idx_t));
    int max_tile_mem = (int)std::min(
        (long long)n_total_clusters,
        usable / std::max(bytes_per_cluster, 1LL));
    int max_tile_int = (int)(kMaxGemmElems / std::max(coarse_batch_size, 1));
    int max_tile = std::min(max_tile_mem, max_tile_int);
    max_tile = std::max(max_tile, std::min(n_total_clusters, n_probes));
    if (max_tile >= kAlign) max_tile = (max_tile / kAlign) * kAlign;
    if (max_tile < n_probes) max_tile = n_probes;
    if (max_tile > n_total_clusters) max_tile = n_total_clusters;

    if (max_tile < n_total_clusters) {
        std::fprintf(stderr,
                     "[ivfpq_prepare] coarse cluster tiling enabled: "
                     "coarse_cluster_tile_size=%d (nlist=%d, nprobe=%d)\n",
                     max_tile, n_total_clusters, n_probes);
    }
    return max_tile;
}

static uint8_t quantize_u8_sat(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= 255.0f) return 255;
    return static_cast<uint8_t>(x + 0.5f);
}

static void validate_ivfpq_arg(const IVFPQSearchArg* arg) {
    if (!arg) throw std::invalid_argument("ivfpq_search: arg is null");
    if (!arg->h_queries_fp32) throw std::invalid_argument("ivfpq_search: h_queries_fp32 is null");
    if (!arg->h_cluster_sizes) throw std::invalid_argument("ivfpq_search: h_cluster_sizes is null");
    if (arg->pq_use_float_rerank != 0) {
        if (!arg->h_cluster_vectors_fp32) {
            throw std::invalid_argument("ivfpq_search: float rerank requires h_cluster_vectors_fp32");
        }
    } else if (!arg->h_cluster_vectors_u8 && !arg->h_cluster_vectors_fp32) {
        throw std::invalid_argument(
            "ivfpq_search: u8 rerank requires h_cluster_vectors_u8 or h_cluster_vectors_fp32");
    }
    if (!arg->h_cluster_centers) throw std::invalid_argument("ivfpq_search: h_cluster_centers is null");
    if (!arg->h_reordered_indices) throw std::invalid_argument("ivfpq_search: h_reordered_indices is null");
    if (!arg->h_pq_codes) throw std::invalid_argument("ivfpq_search: h_pq_codes is null");
    if (!arg->h_pq_codebook) throw std::invalid_argument("ivfpq_search: h_pq_codebook is null");
    if (!arg->h_topk_index_out || !arg->h_topk_dist_out) {
        throw std::invalid_argument("ivfpq_search: output buffers are null");
    }
    if (arg->n_query <= 0 || arg->n_dim <= 0 || arg->n_total_cluster <= 0 ||
        arg->n_total_vectors <= 0 || arg->n_probes <= 0 || arg->k <= 0) {
        throw std::invalid_argument("ivfpq_search: invalid shape");
    }
    if (arg->n_probes > arg->n_total_cluster) {
        throw std::invalid_argument("ivfpq_search: n_probes exceeds n_total_cluster");
    }
    if (arg->k > arg->n_total_vectors) {
        throw std::invalid_argument("ivfpq_search: k exceeds n_total_vectors");
    }
    if (arg->pq_M <= 0 || arg->pq_K <= 0 || arg->pq_K > 256) {
        throw std::invalid_argument("ivfpq_search: invalid PQ shape");
    }
    if ((arg->n_dim % arg->pq_M) != 0) {
        throw std::invalid_argument("ivfpq_search: n_dim must be divisible by pq_M");
    }
    if (arg->distance_mode != (int)L2_DISTANCE) {
        throw std::invalid_argument("ivfpq_search: residual PQ path currently supports L2 only");
    }
}

static void fill_owned_query_u8(IVFPQSearchCtx* ctx) {
    const IVFPQSearchArg& arg = ctx->arg;
    if (arg.h_queries_u8) {
        ctx->fine.h_queries_u8 = arg.h_queries_u8;
        return;
    }
    ctx->owned_query_u8.resize((size_t)arg.n_query * (size_t)arg.n_dim);
    for (size_t i = 0; i < ctx->owned_query_u8.size(); ++i) {
        ctx->owned_query_u8[i] = quantize_u8_sat(arg.h_queries_fp32[i]);
    }
    ctx->fine.h_queries_u8 = ctx->owned_query_u8.data();
}

static void fill_owned_base_u8(IVFPQSearchCtx* ctx) {
    const IVFPQSearchArg& arg = ctx->arg;
    if (arg.h_cluster_vectors_u8) {
        ctx->fine.h_base_u8 = arg.h_cluster_vectors_u8;
        return;
    }
    ctx->owned_base_u8.resize((size_t)arg.n_total_vectors * (size_t)arg.n_dim);
    for (size_t i = 0; i < ctx->owned_base_u8.size(); ++i) {
        ctx->owned_base_u8[i] = quantize_u8_sat(arg.h_cluster_vectors_fp32[i]);
    }
    ctx->fine.h_base_u8 = ctx->owned_base_u8.data();
}

static void build_cluster_offsets(IVFPQSearchCtx* ctx) {
    const IVFPQSearchArg& arg = ctx->arg;
    ctx->fine.h_cluster_offsets = static_cast<long long*>(
        std::malloc((size_t)(arg.n_total_cluster + 1) * sizeof(long long)));
    if (!ctx->fine.h_cluster_offsets) throw std::bad_alloc();

    long long offset = 0;
    ctx->fine.h_cluster_offsets[0] = 0;
    for (int c = 0; c < arg.n_total_cluster; ++c) {
        if (arg.h_cluster_sizes[c] < 0) {
            throw std::invalid_argument("ivfpq_search: negative cluster size");
        }
        offset += (long long)arg.h_cluster_sizes[c];
        ctx->fine.h_cluster_offsets[c + 1] = offset;
    }
    if (offset != (long long)arg.n_total_vectors) {
        throw std::invalid_argument("ivfpq_search: cluster sizes do not sum to n_total_vectors");
    }
}

static void upload_coarse_centers(IVFPQSearchCtx* ctx) {
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQCoarseCtx& coarse = ctx->coarse;
    const int dim = arg.n_dim;
    const int nlist = arg.n_total_cluster;

    if (arg.fp16_coarse) {
        ivf::convert_fp32_to_fp16_upload(
            arg.h_cluster_centers, nlist, dim, &coarse.d_cluster_centers_fp16);
        CUDA_CHECK(cudaMalloc(&coarse.d_cluster_centers_norm_fp16, (size_t)nlist * sizeof(__half)));
        compute_l2_norm_fp16_gpu(
            coarse.d_cluster_centers_fp16,
            coarse.d_cluster_centers_norm_fp16,
            nlist,
            dim,
            coarse.stream);
    } else {
        CUDA_CHECK(cudaMalloc(&coarse.d_cluster_centers, (size_t)nlist * dim * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(
            coarse.d_cluster_centers,
            arg.h_cluster_centers,
            (size_t)nlist * dim * sizeof(float),
            cudaMemcpyHostToDevice,
            coarse.stream));
        CUDA_CHECK(cudaMalloc(&coarse.d_cluster_centers_norm, (size_t)nlist * sizeof(float)));
        compute_l2_norm_gpu(
            coarse.d_cluster_centers,
            coarse.d_cluster_centers_norm,
            nlist,
            dim,
            L2NORM_AUTO,
            coarse.stream);
    }
    CUDA_SYNC_CHECK(coarse.stream, "ivfpq upload coarse centers");
}

static bool ivfpq_gpu_lut_enabled(const IVFPQSearchArg& arg) {
    if (arg.pq_M != 16 || arg.pq_K != 256 || arg.n_dim != 128) return false;
    const char* env = std::getenv("INSITUANN_IVFPQ_GPU_LUT");
    return env && std::strcmp(env, "1") == 0;
}

static int pad_residual_pq_d_sub(int d_sub) {
    if (d_sub <= 0 || d_sub > 8) return 0;
    if (d_sub <= 2) return 2;
    return d_sub <= 4 ? 4 : 8;
}

static bool residual_pq_gpu_enabled(const IVFPQSearchArg& arg) {
    if (arg.pq_K != 256 || arg.pq_M <= 0 || arg.n_dim % arg.pq_M != 0) return false;
    if (pad_residual_pq_d_sub(arg.n_dim / arg.pq_M) == 0) return false;
    const char* env = std::getenv("INSITUANN_RESIDUAL_PQ_GPU");
    if (env && *env) return std::strcmp(env, "0") != 0;
    return true;
}

static int env_int_clamped(const char* name, int fallback, int lo, int hi) {
    int value = fallback;
    if (const char* env = std::getenv(name)) {
        if (*env) value = std::atoi(env);
    }
    value = std::max(lo, std::min(value, hi));
    return value;
}


static bool env_enabled_default_on(const char* name) {
    const char* env = std::getenv(name);
    return !env || std::strcmp(env, "0") != 0;
}

static bool env_enabled_default_off(const char* name) {
    const char* env = std::getenv(name);
    return env && std::strcmp(env, "1") == 0;
}

static bool phase_log_enabled_prepare() {
    const char* env = std::getenv("INSITUANN_PHASE_LOG");
    return env && *env && std::strcmp(env, "0") != 0;
}

static bool rpq_kernel_breakdown_enabled_prepare() {
    return env_enabled_default_off("INSITUANN_RPQ_KERNEL_BREAKDOWN") ||
           env_enabled_default_off("INSITUANN_PQ_BREAKDOWN");
}

static bool ivfpq_fine_needs_u8(const IVFPQSearchArg& arg, const IVFPQStandaloneFineCtx& fine) {
    const bool has_float_rerank_data = fine.h_base_fp32 && fine.h_queries_fp32;
    return fine.pq_use_float_rerank == 0 || !has_float_rerank_data ||
           !arg.h_cluster_vectors_fp32 || !arg.h_queries_fp32;
}

static insituann::cpu_fine::CpuPqCodeStorageView prepare_pq_code_storage(
    const IVFPQSearchArg& arg,
    const IVFPQStandaloneFineCtx& fine)
{
    if (arg.h_pq_storage) {
        return *arg.h_pq_storage;
    }
    return insituann::cpu_fine::make_pq_row_major_storage(
        arg.h_pq_codes,
        fine.h_cluster_offsets,
        arg.h_cluster_sizes,
        arg.pq_M,
        arg.n_total_cluster,
        arg.n_total_vectors);
}

static std::vector<float> make_padded_pq_codebook(
    const float* codebook,
    int pq_m,
    int pq_k,
    int d_sub,
    int d_sub_padded)
{
    std::vector<float> padded((size_t)pq_m * (size_t)pq_k * (size_t)d_sub_padded, 0.0f);
    for (int m = 0; m < pq_m; ++m) {
        for (int k = 0; k < pq_k; ++k) {
            const float* src = codebook + ((size_t)m * pq_k + k) * d_sub;
            float* dst = padded.data() + ((size_t)m * pq_k + k) * d_sub_padded;
            std::memcpy(dst, src, (size_t)d_sub * sizeof(float));
        }
    }
    return padded;
}

static std::vector<float> make_padded_rowmajor_vectors(
    const float* vectors,
    int n,
    int pq_m,
    int d_sub,
    int d_sub_padded)
{
    std::vector<float> padded((size_t)n * (size_t)pq_m * (size_t)d_sub_padded, 0.0f);
    const int dim = pq_m * d_sub;
    const int padded_dim = pq_m * d_sub_padded;
    for (int row = 0; row < n; ++row) {
        for (int m = 0; m < pq_m; ++m) {
            const float* src = vectors + (size_t)row * dim + (size_t)m * d_sub;
            float* dst = padded.data() + (size_t)row * padded_dim + (size_t)m * d_sub_padded;
            std::memcpy(dst, src, (size_t)d_sub * sizeof(float));
        }
    }
    return padded;
}

static insituann::search::ResidualPQGpuSearchSpec make_residual_pq_gpu_spec(
    const IVFPQSearchArg& arg,
    int topk)
{
    const int pq_d_sub = arg.n_dim / arg.pq_M;
    const insituann::search::ResidualPQGpuCombo* combo =
        insituann::search::resolve_residual_pq_gpu_combo_ptr_or_throw(
            arg.rpq_gpu_combo_name, arg.dataset_name);
    const char* sweep = std::getenv("INSITUANN_RPQ_SWEEP");
    const bool allow_override = sweep && std::strcmp(sweep, "1") == 0;
    insituann::search::ResidualPQGpuSearchSpec spec =
        insituann::search::make_residual_pq_gpu_spec_from_combo_with_overrides(
            *combo,
            topk,
            arg.pq_M,
            arg.pq_K,
            allow_override,
            env_int_clamped("INSITUANN_RPQ_THREAD_K", -1, -1, 16),
            env_int_clamped("INSITUANN_RPQ_LOCAL_K", -1, -1, 32),
            env_int_clamped(
                "INSITUANN_RPQ_RERANK_N",
                env_int_clamped("INSITUANN_RPQ_GLOBAL_K", -1, -1, 512),
                -1,
                512),
            -1,
            -1);
    spec.pq_d_sub = pq_d_sub;
    spec.scan_mode = spec.pq_d_sub <= 2
        ? insituann::search::ResidualPQGpuScanMode::DirectCodebook
        : insituann::search::ResidualPQGpuScanMode::SharedLut;
    spec.pq_d_sub_padded = pad_residual_pq_d_sub(spec.pq_d_sub);
    spec.pq_dim_padded = arg.pq_M * spec.pq_d_sub_padded;
    return spec;
}

static int residual_pq_candidate_source_count(
    int nprobe,
    const insituann::search::ResidualPQGpuSearchSpec& spec)
{
    if (insituann::search::residual_pq_gpu_impl_uses_probe_chunks(spec.impl)) {
        return (nprobe + spec.probes_per_chunk - 1) / spec.probes_per_chunk;
    }
    if (insituann::search::residual_pq_gpu_impl_uses_vector_chunks(spec.impl)) {
        return nprobe * std::max(1, spec.max_vector_chunks_per_probe);
    }
    if (insituann::search::residual_pq_gpu_impl_uses_grouped_vector_chunks(spec.impl)) {
        return std::max(1, nprobe * std::max(1, spec.max_vector_chunks_per_probe));
    }
    return nprobe;
}

static int residual_pq_max_vector_chunks_per_probe(
    const IVFPQSearchArg& arg,
    const insituann::search::ResidualPQGpuSearchSpec& spec)
{
    if (!insituann::search::residual_pq_gpu_impl_uses_vector_chunks(spec.impl) &&
        !insituann::search::residual_pq_gpu_impl_uses_grouped_vector_chunks(spec.impl)) {
        return 1;
    }
    if (spec.vector_chunk_size <= 0) {
        throw std::invalid_argument(
            "ivfpq_prepare: residual PQ vector chunk size must be positive");
    }
    int max_count = 0;
    for (int cid = 0; cid < arg.n_total_cluster; ++cid) {
        max_count = std::max(max_count, arg.h_cluster_sizes[cid]);
    }
    return std::max(1, (max_count + spec.vector_chunk_size - 1) / spec.vector_chunk_size);
}

static size_t clamp_i64_to_size_t(long long value) {
    if (value <= 0) return 0;
    return (size_t)value;
}

static size_t estimate_grouped_rpq_workspace_bytes(
    int query_batch_size,
    int nprobe,
    const insituann::search::ResidualPQGpuSearchSpec& spec)
{
    const long long q = std::max(0, query_batch_size);
    const long long p = std::max(0, nprobe);
    const long long pair_cap = q * p;

    size_t bytes = 0;
    bytes += clamp_i64_to_size_t(pair_cap) * 2 * sizeof(int);
    bytes += clamp_i64_to_size_t(q) * 4 * sizeof(int);
    bytes += 256ULL * 1024ULL * 1024ULL;
    (void)spec;
    return bytes;
}

static size_t estimate_residual_pq_gpu_reserved_after_coarse_bytes(
    const IVFPQSearchArg& arg,
    int query_batch_size,
    const insituann::search::ResidualPQGpuSearchSpec& spec)
{
    size_t bytes = 0;
    const int dim = arg.n_dim;
    const int nlist = arg.n_total_cluster;
    const int nprobe = arg.n_probes;

    bytes += (size_t)arg.n_total_vectors * (size_t)arg.pq_M * sizeof(uint8_t);
    bytes += (size_t)arg.pq_M * (size_t)arg.pq_K *
             (size_t)spec.pq_d_sub_padded * sizeof(float);
    bytes += (size_t)query_batch_size * (size_t)nprobe * sizeof(idx_t);
    bytes += (size_t)query_batch_size * (size_t)spec.pq_dim_padded * sizeof(float);
    if (spec.pq_dim_padded != dim) {
        bytes += (size_t)nlist * (size_t)spec.pq_dim_padded * sizeof(float);
    }
    bytes += (size_t)(arg.n_total_cluster + 1) * sizeof(long long);
    bytes += (size_t)arg.n_total_cluster * sizeof(int);

    const int candidate_sources = residual_pq_candidate_source_count(nprobe, spec);
    if (!insituann::search::residual_pq_gpu_impl_uses_grouped_vector_chunks(spec.impl)) {
        const size_t candidate_count =
            (size_t)query_batch_size * (size_t)candidate_sources * (size_t)spec.local_k;
        bytes += candidate_count * (sizeof(int) + sizeof(float));
    } else {
        bytes += estimate_grouped_rpq_workspace_bytes(query_batch_size, nprobe, spec);
    }

    const size_t rerank_candidate_count =
        (size_t)query_batch_size * (size_t)spec.global_k;
    bytes += rerank_candidate_count * sizeof(int);
    if (spec.global_k > 256) {
        bytes += rerank_candidate_count * sizeof(float);
    }

    bytes += 1024ULL * 1024ULL * 1024ULL;  // allocator/runtime safety margin
    if (arg.cpu_batch_pipeline_overlap) {
        bytes += 512ULL * 1024ULL * 1024ULL;
    }
    return bytes;
}

static void validate_residual_pq_gpu_query_spec(
    const IVFPQSearchArg& arg,
    const insituann::search::ResidualPQGpuSearchSpec& spec)
{
    if (arg.n_probes * spec.local_k < arg.k) {
        throw std::invalid_argument(
            "ivfpq_prepare: residual PQ GPU nprobe * local_k is smaller than topk");
    }
    const int block_threads = insituann::search::residual_pq_gpu_probe_block_threads(spec.local_k);
    if (spec.thread_k * block_threads < spec.local_k) {
        throw std::invalid_argument(
            "ivfpq_prepare: residual PQ GPU thread_k * block_threads is smaller than local_k");
    }
}

}  // namespace

void ivfpq_search_ctx_release(IVFPQSearchCtx* ctx) {
    if (!ctx) return;
    IVFPQCoarseCtx& coarse = ctx->coarse;
    IVFPQStandaloneFineCtx& fine = ctx->fine;

#define FREE_DEVICE(p) do { if ((p)) { cudaFree((p)); (p) = nullptr; } } while (0)
    FREE_DEVICE(coarse.d_cluster_centers);
    FREE_DEVICE(coarse.d_cluster_centers_fp16);
    FREE_DEVICE(coarse.d_cluster_centers_norm);
    FREE_DEVICE(coarse.d_cluster_centers_norm_fp16);
    FREE_DEVICE(coarse.d_query_batch);
    FREE_DEVICE(coarse.d_query_fp16);
    FREE_DEVICE(coarse.d_query_norm);
    FREE_DEVICE(coarse.d_query_norm_fp16);
    FREE_DEVICE(coarse.d_inner_product);
    FREE_DEVICE(coarse.d_top_nprobe_dist);
    FREE_DEVICE(coarse.d_top_nprobe_index);
    FREE_DEVICE(coarse.d_tile_top_nprobe_dist);
    FREE_DEVICE(coarse.d_tile_top_nprobe_index);
    FREE_DEVICE(coarse.d_coarse_l2_tile_topk_scratch_dist);
    FREE_DEVICE(coarse.d_coarse_l2_tile_topk_scratch_index);
    FREE_DEVICE(fine.d_pq_codebook);
    FREE_DEVICE(fine.d_pq_lut_batch);
    FREE_DEVICE(fine.d_query_padded);
    FREE_DEVICE(fine.d_cluster_centers_padded);
    FREE_DEVICE(fine.d_top_nprobe_batch);
    FREE_DEVICE(fine.d_pq_codes);
    FREE_DEVICE(fine.d_cluster_offsets);
    FREE_DEVICE(fine.d_cluster_counts);
    FREE_DEVICE(fine.d_probe_candidate_idx);
    FREE_DEVICE(fine.d_probe_candidate_dist);
    FREE_DEVICE(fine.d_rerank_candidate_idx);
    FREE_DEVICE(fine.d_rerank_candidate_dist);
#undef FREE_DEVICE
    insituann::search::residual_pq_grouped_workspace_release(&fine.rpq_grouped_workspace);

#define DESTROY_EVENT(e) do { if ((e)) { cudaEventDestroy((e)); (e) = nullptr; } } while (0)
    DESTROY_EVENT(fine.ev_rpq_gpu_start);
    DESTROY_EVENT(fine.ev_rpq_gpu_stop);
    DESTROY_EVENT(fine.ev_rpq_d2h_start);
    DESTROY_EVENT(fine.ev_rpq_d2h_stop);
#undef DESTROY_EVENT

    if (coarse.cublas_handle) {
        cublasDestroy(coarse.cublas_handle);
        coarse.cublas_handle = nullptr;
    }
    if (coarse.stream) {
        cudaStreamDestroy(coarse.stream);
        coarse.stream = 0;
    }
    if (fine.h_cluster_offsets) {
        std::free(fine.h_cluster_offsets);
        fine.h_cluster_offsets = nullptr;
    }
    if (fine.h_top_nprobe_batch) {
        cudaFreeHost(fine.h_top_nprobe_batch);
        fine.h_top_nprobe_batch = nullptr;
    }
    if (fine.h_topk_local_idx_batch) {
        std::free(fine.h_topk_local_idx_batch);
        fine.h_topk_local_idx_batch = nullptr;
    }
    if (fine.h_pq_lut_batch) {
        std::free(fine.h_pq_lut_batch);
        fine.h_pq_lut_batch = nullptr;
    }
    if (fine.h_rerank_candidate_idx) {
        cudaFreeHost(fine.h_rerank_candidate_idx);
        fine.h_rerank_candidate_idx = nullptr;
    }
}

void ivfpq_prepare(IVFPQSearchCtx* ctx, const IVFPQSearchArg* user_arg) {
    validate_ivfpq_arg(user_arg);
    ctx->arg = *user_arg;

    IVFPQSearchArg& arg = ctx->arg;
    IVFPQCoarseCtx& coarse = ctx->coarse;
    IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int dim = arg.n_dim;
    const int nlist = arg.n_total_cluster;
    const int nprobe = arg.n_probes;
    const int topk = arg.k;

    coarse.h_cluster_sizes = arg.h_cluster_sizes;
    coarse.h_cluster_centers = arg.h_cluster_centers;
    coarse.query_batch_size = normalize_query_batch_size(arg.query_batch_size, arg.n_query);

    const bool residual_pq_gpu_is_enabled = residual_pq_gpu_enabled(arg);
    insituann::search::ResidualPQGpuSearchSpec planned_rpq_spec = {};
    size_t reserved_after_coarse_bytes = 0;
    if (residual_pq_gpu_is_enabled) {
        planned_rpq_spec = make_residual_pq_gpu_spec(arg, topk);
        planned_rpq_spec.max_vector_chunks_per_probe =
            residual_pq_max_vector_chunks_per_probe(arg, planned_rpq_spec);
        validate_residual_pq_gpu_query_spec(arg, planned_rpq_spec);
        const int rpq_candidate_sources =
            residual_pq_candidate_source_count(arg.n_probes, planned_rpq_spec);
        if (!insituann::search::residual_pq_gpu_impl_uses_grouped_vector_chunks(
                planned_rpq_spec.impl)) {
            planned_rpq_spec.global_k = std::min(
                planned_rpq_spec.global_k,
                rpq_candidate_sources * planned_rpq_spec.local_k);
        }
        reserved_after_coarse_bytes = estimate_residual_pq_gpu_reserved_after_coarse_bytes(
            arg, coarse.query_batch_size, planned_rpq_spec);
    }

    coarse.coarse_sub_batch_size = choose_coarse_sub_batch_size(
        coarse.query_batch_size, nlist, nprobe, dim, reserved_after_coarse_bytes);
    coarse.coarse_cluster_tile_size = arg.fp16_coarse
        ? nlist
        : choose_coarse_cluster_tile_size(
              coarse.coarse_sub_batch_size, nlist, nprobe, reserved_after_coarse_bytes);
    coarse.coarse_l2_topk_policy =
        insituann::coarse::choose_l2_topk_policy(coarse.coarse_sub_batch_size, nprobe);
    arg.query_batch_size = coarse.query_batch_size;

    fine.h_pq_codes = arg.h_pq_codes;
    fine.h_pq_codebook = arg.h_pq_codebook;
    fine.h_base_fp32 = arg.h_cluster_vectors_fp32;
    fine.h_queries_fp32 = arg.h_queries_fp32;
    fine.h_reordered_indices = arg.h_reordered_indices;
    fine.h_cluster_sizes = arg.h_cluster_sizes;
    fine.h_cluster_centers = arg.h_cluster_centers;
    fine.pq_M = arg.pq_M;
    fine.pq_K = arg.pq_K;
    fine.pq_rerank_n = (arg.pq_rerank_n > 0) ? arg.pq_rerank_n : std::max(topk, topk * 8);
    fine.pq_local_k = topk;
    fine.rpq_gpu_combo = nullptr;
    fine.residual_pq_gpu_spec = {};
    fine.pq_use_float_rerank = arg.pq_use_float_rerank;
    fine.use_residual_pq_gpu = residual_pq_gpu_is_enabled ? 1 : 0;
    if (fine.use_residual_pq_gpu) {
        fine.residual_pq_gpu_spec = planned_rpq_spec;
        fine.rpq_gpu_combo =
            insituann::search::resolve_residual_pq_gpu_combo_ptr_or_throw(
                arg.rpq_gpu_combo_name, arg.dataset_name);
        fine.pq_local_k = fine.residual_pq_gpu_spec.local_k;
    }
    fine.use_gpu_lut = (!fine.use_residual_pq_gpu && ivfpq_gpu_lut_enabled(arg)) ? 1 : 0;
    fine.fine_runner = fine.use_residual_pq_gpu
        ? ivfpq_fine_residual_pq_gpu
        : (fine.use_gpu_lut ? ivfpq_fine_gpu_lut_cpu_scan : ivfpq_fine_cpu_lut);
    const bool fine_needs_u8 = ivfpq_fine_needs_u8(arg, fine);
    fine.consume_probe_on_gpu = fine.use_residual_pq_gpu && arg.h_coarse_cluster_ids_out == nullptr;
    fine.reuse_query_on_gpu = fine.consume_probe_on_gpu && !arg.fp16_coarse;
    fine.cpu_fine_num_threads = insituann::resolve_cpu_fine_thread_count();
    fine.phase_log_enabled = phase_log_enabled_prepare() ? 1 : 0;
    fine.rpq_kernel_breakdown = rpq_kernel_breakdown_enabled_prepare() ? 1 : 0;

    if (fine_needs_u8) {
        fill_owned_query_u8(ctx);
        fill_owned_base_u8(ctx);
    } else {
        fine.h_queries_u8 = arg.h_queries_u8;
        fine.h_base_u8 = arg.h_cluster_vectors_u8;
    }
    build_cluster_offsets(ctx);
    fine.pq_storage = prepare_pq_code_storage(arg, fine);

    if (!fine.consume_probe_on_gpu) {
        CUDA_CHECK(cudaMallocHost(
            reinterpret_cast<void**>(&fine.h_top_nprobe_batch),
            (size_t)coarse.query_batch_size * nprobe * sizeof(idx_t)));
    }
    fine.h_topk_local_idx_batch = static_cast<int*>(
        std::malloc((size_t)coarse.query_batch_size * topk * sizeof(int)));
    if ((!fine.consume_probe_on_gpu && !fine.h_top_nprobe_batch) || !fine.h_topk_local_idx_batch) {
        throw std::bad_alloc();
    }

    CUDA_CHECK(cudaStreamCreate(&coarse.stream));
    cublasStatus_t blas_status = cublasCreate(&coarse.cublas_handle);
    if (blas_status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("ivfpq_prepare: cublasCreate failed");
    }
    cublasSetStream(coarse.cublas_handle, coarse.stream);
    CUDA_CHECK(cudaMalloc(&coarse.d_query_batch,
                          (size_t)coarse.query_batch_size * dim * sizeof(float)));
    const int query_workspace_n = fine.use_residual_pq_gpu
        ? coarse.query_batch_size
        : coarse.coarse_sub_batch_size;
    CUDA_CHECK(cudaMalloc(&coarse.d_query_norm,
                          (size_t)query_workspace_n * sizeof(float)));
    if (arg.fp16_coarse) {
        CUDA_CHECK(cudaMalloc(&coarse.d_query_fp16,
                              (size_t)query_workspace_n * dim * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&coarse.d_query_norm_fp16,
                              (size_t)query_workspace_n * sizeof(__half)));
    }
    CUDA_CHECK(cudaMalloc(&coarse.d_top_nprobe_dist,
                          (size_t)coarse.coarse_sub_batch_size * nprobe * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&coarse.d_top_nprobe_index,
                          (size_t)coarse.coarse_sub_batch_size * nprobe * sizeof(idx_t)));
    CUDA_CHECK(cudaMalloc(&coarse.d_inner_product,
                          (size_t)coarse.coarse_sub_batch_size *
                          coarse.coarse_cluster_tile_size * sizeof(float)));
    if (!arg.fp16_coarse) {
        CUDA_CHECK(cudaMalloc(&coarse.d_tile_top_nprobe_dist,
                              (size_t)coarse.coarse_sub_batch_size * nprobe * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&coarse.d_tile_top_nprobe_index,
                              (size_t)coarse.coarse_sub_batch_size * nprobe * sizeof(idx_t)));
        size_t l2_tile_topk_scratch = 0;
        if (coarse.coarse_l2_topk_policy == IVF_COARSE_L2_TOPK_TILE) {
            l2_tile_topk_scratch = insituann::coarse::l2_tile_topk_heap_scratch_elements(
                coarse.coarse_sub_batch_size, nlist, nprobe);
        } else if (coarse.coarse_l2_topk_policy == IVF_COARSE_L2_TOPK_CUB_TILE) {
            l2_tile_topk_scratch = insituann::coarse::l2_tile_topk_cub_scratch_elements(
                coarse.coarse_sub_batch_size, nlist, nprobe);
        }
        if (l2_tile_topk_scratch > 0) {
            CUDA_CHECK(cudaMalloc(&coarse.d_coarse_l2_tile_topk_scratch_dist,
                                  l2_tile_topk_scratch * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&coarse.d_coarse_l2_tile_topk_scratch_index,
                                  l2_tile_topk_scratch * sizeof(idx_t)));
        }
    }

    upload_coarse_centers(ctx);

    if (fine.use_gpu_lut || fine.use_residual_pq_gpu) {
        const int d_sub = dim / arg.pq_M;
        const int gpu_d_sub = fine.use_residual_pq_gpu
            ? fine.residual_pq_gpu_spec.pq_d_sub_padded
            : d_sub;
        const size_t codebook_elems = (size_t)arg.pq_M * (size_t)arg.pq_K * (size_t)gpu_d_sub;
        if (fine.use_gpu_lut) {
            fine.pq_lut_batch_capacity =
                (size_t)coarse.query_batch_size * (size_t)nprobe *
                (size_t)arg.pq_M * (size_t)arg.pq_K;
        } else {
            fine.pq_lut_batch_capacity = 0;
        }
        CUDA_CHECK(cudaMalloc(&fine.d_pq_codebook, codebook_elems * sizeof(float)));
        if (fine.use_residual_pq_gpu && gpu_d_sub != d_sub) {
            const std::vector<float> padded_codebook = make_padded_pq_codebook(
                arg.h_pq_codebook, arg.pq_M, arg.pq_K, d_sub, gpu_d_sub);
            CUDA_CHECK(cudaMemcpy(
                fine.d_pq_codebook,
                padded_codebook.data(),
                codebook_elems * sizeof(float),
                cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(
                fine.d_pq_codebook,
                arg.h_pq_codebook,
                codebook_elems * sizeof(float),
                cudaMemcpyHostToDevice,
                coarse.stream));
        }
        if (fine.use_gpu_lut) {
            CUDA_CHECK(cudaMalloc(&fine.d_pq_lut_batch, fine.pq_lut_batch_capacity * sizeof(float)));
        }
        CUDA_CHECK(cudaMalloc(
            &fine.d_top_nprobe_batch,
            (size_t)coarse.query_batch_size * (size_t)nprobe * sizeof(idx_t)));
    }
    if (fine.use_gpu_lut) {
        fine.h_pq_lut_batch = static_cast<float*>(
            std::aligned_alloc(64, fine.pq_lut_batch_capacity * sizeof(float)));
        if (!fine.h_pq_lut_batch) throw std::bad_alloc();
        CUDA_SYNC_CHECK(coarse.stream, "ivfpq upload pq codebook");
    }
    if (fine.use_residual_pq_gpu) {
        CUDA_CHECK(cudaMalloc(
            &fine.d_query_padded,
            (size_t)coarse.query_batch_size *
                (size_t)fine.residual_pq_gpu_spec.pq_dim_padded * sizeof(float)));
        if (fine.residual_pq_gpu_spec.pq_dim_padded != dim) {
            const std::vector<float> padded_centers = make_padded_rowmajor_vectors(
                arg.h_cluster_centers,
                nlist,
                arg.pq_M,
                fine.residual_pq_gpu_spec.pq_d_sub,
                fine.residual_pq_gpu_spec.pq_d_sub_padded);
            CUDA_CHECK(cudaMalloc(
                &fine.d_cluster_centers_padded,
                (size_t)nlist *
                    (size_t)fine.residual_pq_gpu_spec.pq_dim_padded * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(
                fine.d_cluster_centers_padded,
                padded_centers.data(),
                padded_centers.size() * sizeof(float),
                cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(
            &fine.d_pq_codes,
            (size_t)arg.n_total_vectors * (size_t)arg.pq_M * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpyAsync(
            fine.d_pq_codes,
            arg.h_pq_codes,
            (size_t)arg.n_total_vectors * (size_t)arg.pq_M * sizeof(uint8_t),
            cudaMemcpyHostToDevice,
            coarse.stream));
        CUDA_CHECK(cudaMalloc(
            &fine.d_cluster_offsets,
            (size_t)(arg.n_total_cluster + 1) * sizeof(long long)));
        CUDA_CHECK(cudaMemcpyAsync(
            fine.d_cluster_offsets,
            fine.h_cluster_offsets,
            (size_t)(arg.n_total_cluster + 1) * sizeof(long long),
            cudaMemcpyHostToDevice,
            coarse.stream));
        CUDA_CHECK(cudaMalloc(&fine.d_cluster_counts, (size_t)arg.n_total_cluster * sizeof(int)));
        CUDA_CHECK(cudaMemcpyAsync(
            fine.d_cluster_counts,
            arg.h_cluster_sizes,
            (size_t)arg.n_total_cluster * sizeof(int),
            cudaMemcpyHostToDevice,
            coarse.stream));
        const auto& rpq = fine.residual_pq_gpu_spec;
        const int candidate_sources = residual_pq_candidate_source_count(nprobe, rpq);
        if (insituann::search::residual_pq_gpu_impl_uses_grouped_vector_chunks(rpq.impl)) {
            insituann::search::residual_pq_grouped_workspace_reserve(
                &fine.rpq_grouped_workspace,
                coarse.query_batch_size,
                nprobe,
                rpq.max_vector_chunks_per_probe,
                rpq.group_chunks,
                rpq.global_k);
        } else {
            const size_t candidate_count =
                ((size_t)coarse.query_batch_size * (size_t)candidate_sources *
                 (size_t)rpq.local_k);
            CUDA_CHECK(cudaMalloc(&fine.d_probe_candidate_idx, candidate_count * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&fine.d_probe_candidate_dist, candidate_count * sizeof(float)));
        }
        const size_t rerank_candidate_count =
            (size_t)coarse.query_batch_size * (size_t)rpq.global_k;
        CUDA_CHECK(cudaMalloc(&fine.d_rerank_candidate_idx, rerank_candidate_count * sizeof(int)));
        if (rpq.global_k > 256) {
            CUDA_CHECK(cudaMalloc(&fine.d_rerank_candidate_dist, rerank_candidate_count * sizeof(float)));
        }
        CUDA_CHECK(cudaMallocHost(
            reinterpret_cast<void**>(&fine.h_rerank_candidate_idx),
            rerank_candidate_count * sizeof(int)));
        CUDA_CHECK(cudaEventCreate(&fine.ev_rpq_gpu_start));
        CUDA_CHECK(cudaEventCreate(&fine.ev_rpq_gpu_stop));
        CUDA_CHECK(cudaEventCreate(&fine.ev_rpq_d2h_start));
        CUDA_CHECK(cudaEventCreate(&fine.ev_rpq_d2h_stop));
        CUDA_SYNC_CHECK(coarse.stream, "ivfpq upload residual pq gpu data");
    }
}
