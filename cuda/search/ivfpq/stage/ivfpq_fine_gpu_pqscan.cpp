#include "search/ivfpq/ivfpq_search_ctx.h"
#include "search/ivfpq/stage/ivfpq_stages.cuh"
#include "search/ivfpq/stage/ivfpq_cpu_rerank.h"
#include "search/ivfpq/stage/ivfpq_candidate_order.cuh"
#include "search/ivfpq/stage/ivfpq_gpu_lut.cuh"
#include "search/ivfpq/stage/residual_pq_gpu.cuh"
#include "search/kernels/fine/cpu_fine/kernels/kernel_u8_v3.h"
#include "cpu/utils/adaptive_thread_count.h"
#include "cpu/utils/cpu_affinity.h"
#include "cpu/utils/persistent_thread_pool.h"
#include "utils/check_cuda_error.cuh"
#include "benchmark/search_benchmark.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <thread>
#include <vector>
#include <omp.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#define IVFPQ_STAGE2_HAS_AVX512F 1
#else
#define IVFPQ_STAGE2_HAS_AVX512F 0
#endif

namespace {

static bool cpu_rerank_pin_enabled() {
    const char* env = std::getenv("INSITUANN_RPQ_CPU_RERANK_PIN");
    return !env || std::strcmp(env, "0") != 0;
}

static int cpu_rerank_prefetch_ahead() {
    const char* env = std::getenv("INSITUANN_RPQ_CPU_RERANK_PREFETCH");
    if (!env || !*env) return 8;
    return std::max(0, std::atoi(env));
}

static inline void prefetch_read_range(const void* ptr, size_t bytes) {
#if defined(__GNUC__) || defined(__clang__)
    const char* p = static_cast<const char*>(ptr);
    for (size_t off = 0; off < bytes; off += 64) {
        __builtin_prefetch(p + off, 0, 1);
    }
#else
    (void)ptr;
    (void)bytes;
#endif
}

static bool adc_threshold_recall_enabled() {
    const char* method = std::getenv("INSITUANN_RECALL_METHOD");
    return method && (
        std::strcmp(method, "adc_threshold") == 0 ||
        std::strcmp(method, "adc") == 0 ||
        std::strcmp(method, "3") == 0);
}

#include "search/ivfpq/stage/ivfpq_debug.cuh"

static void insert_topk_cpu(float d, int idx, int k, float* dists, int* idxs, int& size) {
    if (size < k) {
        dists[size] = d;
        idxs[size] = idx;
        int pos = size++;
        while (pos > 0) {
            const int parent = (pos - 1) >> 1;
            if (dists[parent] >= dists[pos]) break;
            std::swap(dists[parent], dists[pos]);
            std::swap(idxs[parent], idxs[pos]);
            pos = parent;
        }
        return;
    }
    if (d >= dists[0]) return;
    dists[0] = d;
    idxs[0] = idx;
    int pos = 0;
    while (true) {
        const int l = pos * 2 + 1;
        const int r = l + 1;
        int largest = pos;
        if (l < size && dists[l] > dists[largest]) largest = l;
        if (r < size && dists[r] > dists[largest]) largest = r;
        if (largest == pos) break;
        std::swap(dists[pos], dists[largest]);
        std::swap(idxs[pos], idxs[largest]);
        pos = largest;
    }
}

static void finalize_topk_cpu(float* dists, int* idxs, int size, int k) {
    for (int end = size - 1; end > 0; --end) {
        std::swap(dists[0], dists[end]);
        std::swap(idxs[0], idxs[end]);
        int pos = 0;
        while (true) {
            const int l = pos * 2 + 1;
            const int r = l + 1;
            int largest = pos;
            if (l < end && dists[l] > dists[largest]) largest = l;
            if (r < end && dists[r] > dists[largest]) largest = r;
            if (largest == pos) break;
            std::swap(dists[pos], dists[largest]);
            std::swap(idxs[pos], idxs[largest]);
            pos = largest;
        }
    }
    const int valid = std::min(size, k);
    for (int i = valid; i < k; ++i) {
        dists[i] = std::numeric_limits<float>::max();
        idxs[i] = -1;
    }
}

static inline float l2_sq_fp32_cpu(const float* q, const float* v, int dim) {
    float s = 0.0f;
#if IVFPQ_STAGE2_HAS_AVX512F
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m512 qv = _mm512_loadu_ps(q + i);
        const __m512 bv = _mm512_loadu_ps(v + i);
        const __m512 d = _mm512_sub_ps(qv, bv);
        acc = _mm512_fmadd_ps(d, d, acc);
    }
    s = _mm512_reduce_add_ps(acc);
    for (; i < dim; ++i) {
        const float d = q[i] - v[i];
        s += d * d;
    }
#else
    for (int i = 0; i < dim; ++i) {
        const float d = q[i] - v[i];
        s += d * d;
    }
#endif
    return s;
}

static void debug_print_candidate_distance_compare(
    const char* tag,
    int batch_start,
    int batch_n,
    int global_k,
    int dim,
    const int* candidate_idx,
    const float* pq_dist,
    const uint8_t* base_u8,
    const uint8_t* query_u8,
    const float* base_fp32,
    const float* query_fp32,
    bool use_float_rerank)
{
    if (!candidate_idx || !pq_dist) return;
    std::cerr << "[IVFPQ_DEBUG_SPACEV] " << tag
              << " batch_start=" << batch_start
              << " batch_n=" << batch_n
              << " cols=" << global_k
              << " use_float_rerank=" << (use_float_rerank ? 1 : 0)
              << "\n";
    const int rows = std::min(batch_n, 2);
    const int cols = std::min(global_k, 16);
    for (int q = 0; q < rows; ++q) {
        std::cerr << "[IVFPQ_DEBUG_SPACEV] " << tag << " q=" << q << " entries=";
        for (int k = 0; k < cols; ++k) {
            const int idx = candidate_idx[(size_t)q * global_k + k];
            const float pd = pq_dist[(size_t)q * global_k + k];
            float rd = std::numeric_limits<float>::max();
            if (idx >= 0) {
                if (use_float_rerank && base_fp32 && query_fp32) {
                    rd = l2_sq_fp32_cpu(query_fp32 + (size_t)q * dim, base_fp32 + (size_t)idx * dim, dim);
                } else if (base_u8 && query_u8) {
                    rd = (float)insituann::cpu_fine::U8V3Kernel::distance_q1(
                        query_u8 + (size_t)q * dim,
                        base_u8 + (size_t)idx * dim,
                        dim);
                }
            }
            if (k) std::cerr << ";";
            std::cerr << idx << ":pq=" << pd << ":rerank=" << rd;
        }
        std::cerr << "\n";
    }
}

struct RerankJob {
    const uint8_t* base_u8 = nullptr;
    const uint8_t* query_u8 = nullptr;
    const float* base_fp32 = nullptr;
    const float* query_fp32 = nullptr;
    bool use_float_rerank = false;
    const int* cand_idx = nullptr;
    int batch_n = 0;
    int dim = 0;
    int nprobe = 0;
    int local_k = 0;
    int topk = 0;
    int* out_idx = nullptr;
    float* out_dist = nullptr;
    int prefetch_ahead = 0;
    RerankDebugStats* debug_stats = nullptr;
};

struct RerankThreadLocal {
    std::vector<int> candidates;
    std::vector<float> heap_d;
    std::vector<int> heap_i;
};

struct RerankPartialStats {
    double dist_heap_ms = 0.0;
    long long valid_total = 0;
    long long gap_count_total = 0;
    long long gap_sum_total = 0;
    long long gap_max = 0;
};

static void rerank_query_range(
    const RerankJob& job,
    int q_begin,
    int q_end,
    RerankThreadLocal& tls,
    RerankPartialStats& stats)
{
    const size_t candidate_cap = (size_t)job.nprobe * (size_t)job.local_k;
    if (tls.candidates.capacity() < candidate_cap) {
        tls.candidates.reserve(candidate_cap);
    }
    if (tls.heap_d.size() < (size_t)job.topk) {
        tls.heap_d.resize((size_t)job.topk);
    }
    if (tls.heap_i.size() < (size_t)job.topk) {
        tls.heap_i.resize((size_t)job.topk);
    }

    for (int q = q_begin; q < q_end; ++q) {
        tls.candidates.clear();
        const int* q_cands = job.cand_idx + (size_t)q * job.nprobe * job.local_k;
        for (int i = 0; i < job.nprobe * job.local_k; ++i) {
            const int idx = q_cands[i];
            if (idx >= 0) tls.candidates.push_back(idx);
        }
        if (job.debug_stats) {
            stats.valid_total += (long long)tls.candidates.size();
            for (size_t i = 1; i < tls.candidates.size(); ++i) {
                const long long gap =
                    (long long)tls.candidates[i] - (long long)tls.candidates[i - 1];
                stats.gap_sum_total += gap;
                stats.gap_count_total += 1;
                stats.gap_max = std::max(stats.gap_max, gap);
            }
        }

        int heap_size = 0;
        const uint8_t* qv = job.query_u8 + (size_t)q * job.dim;
        const float* qf = job.query_fp32 ? job.query_fp32 + (size_t)q * job.dim : nullptr;
        const auto dist_t0 = job.debug_stats ? std::chrono::high_resolution_clock::now()
                                             : std::chrono::high_resolution_clock::time_point{};
        for (size_t cand_pos = 0; cand_pos < tls.candidates.size(); ++cand_pos) {
            if (job.prefetch_ahead > 0) {
                const size_t pf_pos = cand_pos + (size_t)job.prefetch_ahead;
                if (pf_pos < tls.candidates.size()) {
                    const int pf_idx = tls.candidates[pf_pos];
                    if (job.use_float_rerank && job.base_fp32 && qf) {
                        prefetch_read_range(
                            job.base_fp32 + (size_t)pf_idx * job.dim,
                            (size_t)job.dim * sizeof(float));
                    } else {
                        insituann::cpu_fine::U8V3Kernel::prefetch_candidate(
                            job.base_u8 + (size_t)pf_idx * job.dim,
                            job.dim);
                    }
                }
            }

            const int idx = tls.candidates[cand_pos];
            float dist = 0.0f;
            if (job.use_float_rerank && job.base_fp32 && qf) {
                const float* bv = job.base_fp32 + (size_t)idx * job.dim;
                dist = l2_sq_fp32_cpu(qf, bv, job.dim);
            } else {
                const uint8_t* bv = job.base_u8 + (size_t)idx * job.dim;
                dist = (float)insituann::cpu_fine::U8V3Kernel::distance_q1(qv, bv, job.dim);
            }
            insert_topk_cpu(dist, idx, job.topk, tls.heap_d.data(), tls.heap_i.data(), heap_size);
        }
        finalize_topk_cpu(tls.heap_d.data(), tls.heap_i.data(), heap_size, job.topk);
        std::copy(tls.heap_i.begin(), tls.heap_i.end(), job.out_idx + (size_t)q * job.topk);
        std::copy(tls.heap_d.begin(), tls.heap_d.end(), job.out_dist + (size_t)q * job.topk);
        if (job.debug_stats) {
            const auto dist_t1 = std::chrono::high_resolution_clock::now();
            stats.dist_heap_ms += std::chrono::duration<double, std::milli>(dist_t1 - dist_t0).count();
        }
    }
}

struct RerankPoolState {
    std::vector<RerankThreadLocal> tls;
    std::vector<RerankPartialStats> partials;
    std::vector<uint8_t> pinned;
};

static RerankPoolState& rerank_pool_state_for_threads(int threads) {
    static RerankPoolState state;
    if ((int)state.tls.size() != threads) {
        state.tls.resize((size_t)threads);
        state.partials.resize((size_t)threads);
        state.pinned.assign((size_t)threads, 0);
    }
    return state;
}

static std::mutex& rerank_pool_run_mutex() {
    static std::mutex mu;
    return mu;
}

static void rerank_probe_candidates_cpu(
    const uint8_t* base_u8,
    const uint8_t* query_u8,
    const float* base_fp32,
    const float* query_fp32,
    bool use_float_rerank,
    const int* cand_idx,
    int batch_n,
    int dim,
    int nprobe,
    int local_k,
    int topk,
    int* out_idx,
    float* out_dist,
    int num_threads,
    int adaptive_task_count,
    RerankDebugStats* debug_stats = nullptr)
{
    const int max_threads = std::max(1, num_threads > 0 ? num_threads : omp_get_max_threads());
    const int T = insituann::resolve_adaptive_thread_count(
        max_threads, std::max(batch_n, adaptive_task_count));
    const bool pin_threads = cpu_rerank_pin_enabled();
    RerankJob job;
    job.base_u8 = base_u8;
    job.query_u8 = query_u8;
    job.base_fp32 = base_fp32;
    job.query_fp32 = query_fp32;
    job.use_float_rerank = use_float_rerank;
    job.cand_idx = cand_idx;
    job.batch_n = batch_n;
    job.dim = dim;
    job.nprobe = nprobe;
    job.local_k = local_k;
    job.topk = topk;
    job.out_idx = out_idx;
    job.out_dist = out_dist;
    job.prefetch_ahead = cpu_rerank_prefetch_ahead();
    job.debug_stats = debug_stats;

    std::lock_guard<std::mutex> run_lock(rerank_pool_run_mutex());
    RerankPoolState& state = rerank_pool_state_for_threads(T);
    for (RerankPartialStats& s : state.partials) s = RerankPartialStats{};

    insituann::PersistentThreadPool& pool = insituann::persistent_thread_pool_for_threads(T);
    pool.run([&](int tid) {
        if (pin_threads && !state.pinned[(size_t)tid]) {
            insituann::pin_thread_to_physical_core(tid);
            state.pinned[(size_t)tid] = 1;
        }
        const int q_begin = (job.batch_n * tid) / T;
        const int q_end = (job.batch_n * (tid + 1)) / T;
        RerankPartialStats local_stats;
        if (q_begin < q_end) {
            rerank_query_range(job, q_begin, q_end, state.tls[(size_t)tid], local_stats);
        }
        state.partials[(size_t)tid] = local_stats;
    });

    if (debug_stats) {
        double dist_heap_max_ms = 0.0;
        long long valid_total = 0;
        long long gap_count_total = 0;
        long long gap_sum_total = 0;
        long long gap_max_global = 0;
        for (const RerankPartialStats& s : state.partials) {
            dist_heap_max_ms = std::max(dist_heap_max_ms, s.dist_heap_ms);
            valid_total += s.valid_total;
            gap_count_total += s.gap_count_total;
            gap_sum_total += s.gap_sum_total;
            gap_max_global = std::max(gap_max_global, s.gap_max);
        }
        debug_stats->sort_ms = 0.0;
        debug_stats->dist_heap_ms = dist_heap_max_ms;
        debug_stats->avg_valid_candidates = batch_n > 0 ? (double)valid_total / (double)batch_n : 0.0;
        debug_stats->avg_adjacent_gap =
            gap_count_total > 0 ? (double)gap_sum_total / (double)gap_count_total : 0.0;
        debug_stats->max_adjacent_gap = (double)gap_max_global;
        debug_stats->omp_threads = T;
        debug_stats->pinned = pin_threads ? 1 : 0;
        debug_stats->persistent = 1;
    }
}


}  // namespace

static const uint8_t* batch_query_u8_or_null(
    const IVFPQStandaloneFineCtx& fine,
    int batch_start,
    int dim)
{
    return fine.h_queries_u8 ? fine.h_queries_u8 + (size_t)batch_start * dim : nullptr;
}

static void fill_stage2_outputs(
    IVFPQStandaloneFineCtx& fine,
    int batch_local_offset,
    int batch_n,
    int topk)
{
    int* begin = fine.h_topk_local_idx_batch + (size_t)batch_local_offset * topk;
    std::fill(begin, begin + (size_t)batch_n * topk, -1);
}

static int resolve_special_m_fine_query_tile(int batch_n) {
    int tile = 512;
    if (const char* env = std::getenv("INSITUANN_RPQ_FINE_QUERY_TILE")) {
        if (*env) tile = std::atoi(env);
    }
    if (tile <= 0 || tile > batch_n) return batch_n;
    return std::max(1, tile);
}

static void ivfpq_fine_residual_pq_gpu_tile(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n,
    int batch_local_offset,
    bool run_cpu_rerank)
{
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int dim = arg.n_dim;
    const int topk = arg.k;
    const int nprobe = arg.n_probes;
    const float* batch_query_fp32 = arg.h_queries_fp32 + (size_t)batch_start * dim;
    const uint8_t* batch_query_u8 = batch_query_u8_or_null(fine, batch_start, dim);
    float* batch_dist_out = arg.h_topk_dist_out + (size_t)batch_start * topk;
    const int num_threads = fine.cpu_fine_num_threads;
    const idx_t* h_top_nprobe_tile = fine.h_top_nprobe_batch
        ? fine.h_top_nprobe_batch + (size_t)batch_local_offset * nprobe
        : nullptr;
    float* d_query_tile = fine.d_query_batch_valid
        ? ctx->coarse.d_query_batch + (size_t)batch_local_offset * dim
        : ctx->coarse.d_query_batch;
    idx_t* d_top_nprobe_tile = fine.d_top_nprobe_batch_valid
        ? fine.d_top_nprobe_batch + (size_t)batch_local_offset * nprobe
        : fine.d_top_nprobe_batch;
    int* h_topk_local_tile = fine.h_topk_local_idx_batch + (size_t)batch_local_offset * topk;

    fill_stage2_outputs(fine, batch_local_offset, batch_n, topk);
    insituann::cpu_fine::PQResidCpuLUTTiming pq_timing;
    const insituann::search::ResidualPQGpuSearchSpec& rpq = fine.residual_pq_gpu_spec;
    const char* rpq_scan_mode_name =
        rpq.scan_mode == insituann::search::ResidualPQGpuScanMode::DirectCodebook
            ? "direct"
            : "shared_lut";
    if (fine.phase_log_enabled || ivfpq_debug_spacev_enabled()) {
        std::cerr << "[insituann:ivfpq_fine:phase]"
                  << " residual_pq_begin batch_n=" << batch_n
                  << " nprobe=" << nprobe
                  << " combo=" << (fine.rpq_gpu_combo ? fine.rpq_gpu_combo->name : "none")
                  << " local_k=" << fine.residual_pq_gpu_spec.local_k
                  << " thread_k=" << fine.residual_pq_gpu_spec.thread_k
                  << " global_k=" << fine.residual_pq_gpu_spec.global_k
                  << " impl=" << (fine.rpq_gpu_combo ? fine.rpq_gpu_combo->name : "none")
                  << " scan_mode=" << rpq_scan_mode_name
                  << " pq_m=" << rpq.pq_m
                  << " dsub=" << rpq.pq_d_sub
                  << " dsub_padded=" << rpq.pq_d_sub_padded
                  << std::endl;
    }
    const int local_k = rpq.local_k;
    const int global_k = rpq.global_k;
    int* h_rerank_candidate_tile = fine.h_rerank_candidate_idx +
        (size_t)batch_local_offset * global_k;
    const auto gpu_t0 = std::chrono::high_resolution_clock::now();
    double rpq_d2h_ms = 0.0;
    double rpq_cpu_rerank_ms = 0.0;
    float rpq_gpu_search_ms = 0.0f;
    float rpq_d2h_event_ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(fine.ev_rpq_gpu_start, ctx->coarse.stream));
    if (!fine.d_query_batch_valid) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_query_tile,
            batch_query_fp32,
            (size_t)batch_n * dim * sizeof(float),
            cudaMemcpyHostToDevice,
            ctx->coarse.stream));
    }
    if (!fine.d_top_nprobe_batch_valid) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_top_nprobe_tile,
            h_top_nprobe_tile,
            (size_t)batch_n * nprobe * sizeof(idx_t),
            cudaMemcpyHostToDevice,
            ctx->coarse.stream));
    }
    residual_pq_pad_queries_gpu(
        d_query_tile,
        batch_n,
        fine.pq_M,
        rpq.pq_d_sub,
        rpq.pq_d_sub_padded,
        fine.d_query_padded,
        ctx->coarse.stream);
    const float* d_rpq_queries = fine.d_query_padded;
    const float* d_rpq_centers = fine.d_cluster_centers_padded
        ? fine.d_cluster_centers_padded
        : ctx->coarse.d_cluster_centers;
    const int rpq_dim = rpq.pq_dim_padded;
    if (fine.phase_log_enabled) {
        std::cerr << "[insituann:ivfpq_fine:phase] residual_pq_kernel_call" << std::endl;
    }
    ResidualPQGpuDebugTiming debug_timing;
    const bool kernel_breakdown = fine.rpq_kernel_breakdown != 0;
    residual_pq_search_gpu(
        d_rpq_queries,
        d_rpq_centers,
        d_top_nprobe_tile,
        fine.d_pq_codes,
        fine.d_cluster_offsets,
        fine.d_cluster_counts,
        fine.d_pq_codebook,
        batch_n,
        rpq_dim,
        arg.n_total_cluster,
        nprobe,
        rpq,
        fine.d_probe_candidate_idx,
        fine.d_probe_candidate_dist,
        fine.d_rerank_candidate_idx,
        fine.d_rerank_candidate_dist,
        ctx->coarse.stream,
        kernel_breakdown ? &debug_timing : nullptr,
        &fine.rpq_grouped_workspace);
    ivfpq_order_candidates_by_local_idx_gpu(
        fine.d_rerank_candidate_idx,
        fine.d_rerank_candidate_dist,
        batch_n,
        global_k,
        ctx->coarse.stream);
    if (fine.phase_log_enabled) {
        std::cerr << "[insituann:ivfpq_fine:phase] residual_pq_kernel_done" << std::endl;
    }
    CUDA_CHECK(cudaEventRecord(fine.ev_rpq_gpu_stop, ctx->coarse.stream));
    const auto d2h_t0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaEventRecord(fine.ev_rpq_d2h_start, ctx->coarse.stream));
    CUDA_CHECK(cudaMemcpyAsync(
        h_rerank_candidate_tile,
        fine.d_rerank_candidate_idx,
        (size_t)batch_n * global_k * sizeof(int),
        cudaMemcpyDeviceToHost,
        ctx->coarse.stream));
    const bool debug_batch = ivfpq_debug_this_batch(batch_start, batch_n);
    const bool use_adc_threshold_recall = adc_threshold_recall_enabled();
    std::vector<float> candidate_adc_dist;
    if ((debug_batch || use_adc_threshold_recall) && fine.d_rerank_candidate_dist) {
        candidate_adc_dist.resize((size_t)batch_n * global_k);
        CUDA_CHECK(cudaMemcpyAsync(
            candidate_adc_dist.data(),
            fine.d_rerank_candidate_dist,
            candidate_adc_dist.size() * sizeof(float),
            cudaMemcpyDeviceToHost,
            ctx->coarse.stream));
    }
    CUDA_CHECK(cudaEventRecord(fine.ev_rpq_d2h_stop, ctx->coarse.stream));
    CUDA_SYNC_CHECK(ctx->coarse.stream, "residual pq gpu fine");
    std::vector<idx_t> debug_top_nprobe;
    if (debug_batch) {
        if (!candidate_adc_dist.empty()) {
            debug_print_candidate_distance_compare(
                "stage2_gpu_vs_rerank_dist",
                batch_start,
                batch_n,
                global_k,
                dim,
                h_rerank_candidate_tile,
                candidate_adc_dist.data(),
                fine.h_base_u8,
                batch_query_u8,
                fine.h_base_fp32,
                batch_query_fp32,
                fine.pq_use_float_rerank != 0);
        }
        const idx_t* top_nprobe_for_debug = fine.h_top_nprobe_batch_valid
            ? h_top_nprobe_tile
            : nullptr;
        if (!top_nprobe_for_debug && fine.d_top_nprobe_batch_valid) {
            debug_top_nprobe.resize((size_t)batch_n * nprobe);
            CUDA_CHECK(cudaMemcpy(
                debug_top_nprobe.data(),
                d_top_nprobe_tile,
                debug_top_nprobe.size() * sizeof(idx_t),
                cudaMemcpyDeviceToHost));
            top_nprobe_for_debug = debug_top_nprobe.data();
        }
        debug_print_top_nprobe(
            "stage2_top_nprobe", batch_start, batch_n, nprobe, top_nprobe_for_debug);
        debug_print_candidates(
            "stage2_after_gpu", batch_start, batch_n, global_k, h_rerank_candidate_tile);
        if (top_nprobe_for_debug) {
            const RerankCandidateLocalityStats dbg = compute_rerank_candidate_locality(
                h_rerank_candidate_tile,
                top_nprobe_for_debug,
                fine.h_cluster_offsets,
                fine.h_cluster_sizes,
                batch_n,
                nprobe,
                global_k);
            std::cerr << "[IVFPQ_DEBUG_SPACEV] stage2_candidate_locality"
                      << " batch_start=" << batch_start
                      << " invalid=" << dbg.invalid
                      << " duplicates=" << dbg.duplicates
                      << " in_probe_range=" << dbg.in_probe_range
                      << " avg_adjacent_gap="
                      << (dbg.adjacent_gap_count
                          ? (double)dbg.adjacent_gap_sum / (double)dbg.adjacent_gap_count
                          : 0.0)
                      << " max_adjacent_gap=" << dbg.max_adjacent_gap
                      << " avg_probe_span=" << dbg.avg_probe_span
                      << " max_probe_span=" << dbg.max_probe_span
                      << "\n";
        }
    }
    if (fine.phase_log_enabled) {
        std::cerr << "[insituann:ivfpq_fine:phase] residual_pq_d2h_done" << std::endl;
    }
    CUDA_CHECK(cudaEventElapsedTime(&rpq_gpu_search_ms, fine.ev_rpq_gpu_start, fine.ev_rpq_gpu_stop));
    CUDA_CHECK(cudaEventElapsedTime(&rpq_d2h_event_ms, fine.ev_rpq_d2h_start, fine.ev_rpq_d2h_stop));
    const auto d2h_t1 = std::chrono::high_resolution_clock::now();
    rpq_d2h_ms = std::chrono::duration<double, std::milli>(d2h_t1 - d2h_t0).count();
    if (!run_cpu_rerank) {
        const auto gpu_t1 = std::chrono::high_resolution_clock::now();
        pq_timing.adc_lut_scan_ms =
            std::chrono::duration<double, std::milli>(gpu_t1 - gpu_t0).count();
        if (ctx->benchmark) {
            ctx->benchmark->addStageTime("pq_workspace_alloc", 0.0);
            ctx->benchmark->addStageTime("pq_adc_lut_scan", (double)rpq_gpu_search_ms);
            ctx->benchmark->addStageTime("pq_lut_d2h", (double)rpq_d2h_event_ms);
            ctx->benchmark->addStageTime("pq_adc_lookup", (double)rpq_gpu_search_ms);
            ctx->benchmark->addStageTime("rpq_gpu_search", (double)rpq_gpu_search_ms);
            ctx->benchmark->addStageTime("rpq_gpu_wall", pq_timing.adc_lut_scan_ms);
            ctx->benchmark->addStageTime("rpq_d2h_ids", (double)rpq_d2h_event_ms);
            ctx->benchmark->addField("rpq_local_k", (double)local_k);
            ctx->benchmark->addField("rpq_thread_k", (double)rpq.thread_k);
            ctx->benchmark->addField("rpq_global_k", (double)global_k);
            ctx->benchmark->addField("rpq_combo_name", fine.rpq_gpu_combo ? fine.rpq_gpu_combo->name : "none");
            ctx->benchmark->addField("rpq_impl", fine.rpq_gpu_combo ? fine.rpq_gpu_combo->name : "none");
            ctx->benchmark->addField("rpq_rerank_n", (double)global_k);
            ctx->benchmark->addField("rpq_code_layout_tile", 0.0);
            ctx->benchmark->addField("rpq_code_layout", "rowmajor");
        }
        return;
    }
    RerankCandidateLocalityStats candidate_locality;
    if (kernel_breakdown && fine.h_top_nprobe_batch_valid) {
        candidate_locality = compute_rerank_candidate_locality(
            h_rerank_candidate_tile,
            h_top_nprobe_tile,
            fine.h_cluster_offsets,
            fine.h_cluster_sizes,
            batch_n,
            nprobe,
            global_k);
    }
    RerankDebugStats rerank_debug;
    RerankDebugStats* rerank_debug_ptr = kernel_breakdown ? &rerank_debug : nullptr;
    const auto rerank_t0 = std::chrono::high_resolution_clock::now();
    rerank_probe_candidates_cpu(
        fine.h_base_u8,
        batch_query_u8,
        fine.h_base_fp32,
        batch_query_fp32,
        fine.pq_use_float_rerank != 0,
        h_rerank_candidate_tile,
        batch_n,
        dim,
        1,
        global_k,
        topk,
        h_topk_local_tile,
        batch_dist_out,
        num_threads,
        batch_n * std::max(1, nprobe),
        rerank_debug_ptr);
    if (use_adc_threshold_recall && !candidate_adc_dist.empty()) {
        for (int q = 0; q < batch_n; ++q) {
            const int* candidates = h_rerank_candidate_tile + (size_t)q * global_k;
            const float* adc = candidate_adc_dist.data() + (size_t)q * global_k;
            int* out_idx = h_topk_local_tile + (size_t)q * topk;
            float* out_dist = batch_dist_out + (size_t)q * topk;
            for (int j = 0; j < topk; ++j) {
                const int id = out_idx[j];
                float adc_dist = std::numeric_limits<float>::infinity();
                for (int c = 0; c < global_k; ++c) {
                    if (candidates[c] == id) {
                        adc_dist = adc[c];
                        break;
                    }
                }
                out_dist[j] = adc_dist;
            }
        }
    }
    if (ivfpq_debug_this_batch(batch_start, batch_n)) {
        debug_print_candidates(
            "rerank_local_topk", batch_start, batch_n, topk, h_topk_local_tile);
    }
    if (fine.phase_log_enabled) {
        std::cerr << "[insituann:ivfpq_fine:phase] residual_pq_rerank_done" << std::endl;
    }
    const auto rerank_t1 = std::chrono::high_resolution_clock::now();
    rpq_cpu_rerank_ms =
        std::chrono::duration<double, std::milli>(rerank_t1 - rerank_t0).count();
    const double rerank_other_ms = kernel_breakdown
        ? std::max(0.0, rpq_cpu_rerank_ms - rerank_debug.sort_ms - rerank_debug.dist_heap_ms)
        : 0.0;
    const auto gpu_t1 = std::chrono::high_resolution_clock::now();
    pq_timing.adc_lut_scan_ms =
        std::chrono::duration<double, std::milli>(gpu_t1 - gpu_t0).count();
    if (ctx->benchmark) {
        ctx->benchmark->addStageTime("pq_workspace_alloc", 0.0);
        ctx->benchmark->addStageTime("pq_adc_lut_scan", (double)rpq_gpu_search_ms);
        ctx->benchmark->addStageTime("pq_residual", 0.0);
        ctx->benchmark->addStageTime(
            "pq_lut_build",
            kernel_breakdown ? (double)debug_timing.probe_topk_ms : 0.0);
        ctx->benchmark->addStageTime("pq_lut_d2h", (double)rpq_d2h_event_ms);
        ctx->benchmark->addStageTime("pq_adc_lookup", (double)rpq_gpu_search_ms);
        ctx->benchmark->addStageTime(
            "pq_heap_push",
            kernel_breakdown ? (double)debug_timing.global_reduce_ms : 0.0);
        ctx->benchmark->addStageTime("pq_rerank", rpq_cpu_rerank_ms);
        ctx->benchmark->addStageTime("rpq_gpu_search", (double)rpq_gpu_search_ms);
        ctx->benchmark->addStageTime("rpq_gpu_wall", pq_timing.adc_lut_scan_ms);
        ctx->benchmark->addStageTime(
            "rpq_probe_topk",
            kernel_breakdown ? (double)debug_timing.probe_topk_ms : 0.0);
        ctx->benchmark->addStageTime("rpq_lut_build", 0.0);
        ctx->benchmark->addStageTime("rpq_adc_scan", 0.0);
        ctx->benchmark->addStageTime(
            "rpq_global_reduce",
            kernel_breakdown ? (double)debug_timing.global_reduce_ms : 0.0);
        ctx->benchmark->addStageTime("rpq_d2h_ids", (double)rpq_d2h_event_ms);
        ctx->benchmark->addStageTime("rpq_cpu_rerank", rpq_cpu_rerank_ms);
        if (kernel_breakdown) {
            ctx->benchmark->addStageTime("rpq_cpu_rerank_sort", rerank_debug.sort_ms);
            ctx->benchmark->addStageTime("rpq_cpu_rerank_dist_heap", rerank_debug.dist_heap_ms);
            ctx->benchmark->addStageTime("rpq_cpu_rerank_other", rerank_other_ms);
        }
        ctx->benchmark->addField("pq_heap_pushes", 0.0);
    }
    ctx->pq_scanned_codes_total += 0;
    ctx->pq_adc_lookups_total += 0;
    if (ctx->benchmark) {
        ctx->benchmark->addField("rpq_local_k", (double)local_k);
        ctx->benchmark->addField("rpq_thread_k", (double)rpq.thread_k);
        ctx->benchmark->addField("rpq_global_k", (double)global_k);
        ctx->benchmark->addField(
            "rpq_combo_name",
            fine.rpq_gpu_combo ? fine.rpq_gpu_combo->name : "none");
        ctx->benchmark->addField(
            "rpq_impl",
            fine.rpq_gpu_combo ? fine.rpq_gpu_combo->name : "none");
        ctx->benchmark->addField("rpq_rerank_n", (double)global_k);
        ctx->benchmark->addField("rpq_desc_ms", kernel_breakdown ? (double)debug_timing.desc_ms : 0.0);
        ctx->benchmark->addField("rpq_group_merge_ms", kernel_breakdown ? (double)debug_timing.group_merge_ms : 0.0);
        ctx->benchmark->addField("rpq_final_merge_ms", kernel_breakdown ? (double)debug_timing.final_merge_ms : 0.0);
        ctx->benchmark->addField("rpq_code_layout_tile", 0.0);
        ctx->benchmark->addField("rpq_code_layout", "rowmajor");
        if (kernel_breakdown) {
            ctx->benchmark->addField("rpq_cpu_rerank_sort_ms", rerank_debug.sort_ms);
            ctx->benchmark->addField("rpq_cpu_rerank_dist_heap_ms", rerank_debug.dist_heap_ms);
            ctx->benchmark->addField("rpq_cpu_rerank_other_ms", rerank_other_ms);
            ctx->benchmark->addField("rpq_cpu_rerank_avg_valid_candidates", rerank_debug.avg_valid_candidates);
            ctx->benchmark->addField("rpq_cpu_rerank_avg_adjacent_gap", rerank_debug.avg_adjacent_gap);
            ctx->benchmark->addField("rpq_cpu_rerank_max_adjacent_gap", rerank_debug.max_adjacent_gap);
            ctx->benchmark->addField("rpq_cpu_rerank_threads", (double)rerank_debug.omp_threads);
            ctx->benchmark->addField("rpq_cpu_rerank_pinned", (double)rerank_debug.pinned);
            ctx->benchmark->addField("rpq_cpu_rerank_persistent", (double)rerank_debug.persistent);
            ctx->benchmark->addField("rpq_candidate_invalid", (double)candidate_locality.invalid);
            ctx->benchmark->addField("rpq_candidate_duplicates", (double)candidate_locality.duplicates);
            ctx->benchmark->addField("rpq_candidate_in_probe_range", (double)candidate_locality.in_probe_range);
            ctx->benchmark->addField(
                "rpq_candidate_avg_adjacent_gap",
                candidate_locality.adjacent_gap_count > 0
                    ? (double)candidate_locality.adjacent_gap_sum /
                          (double)candidate_locality.adjacent_gap_count
                    : 0.0);
            ctx->benchmark->addField("rpq_candidate_max_adjacent_gap", (double)candidate_locality.max_adjacent_gap);
            ctx->benchmark->addField("rpq_candidate_avg_probe_span", candidate_locality.avg_probe_span);
            ctx->benchmark->addField("rpq_candidate_max_probe_span", (double)candidate_locality.max_probe_span);
            std::cout << "[insituann:ivfpq_rerank_cpu:breakdown]"
                      << " batch_n=" << batch_n
                      << " dim=" << dim
                      << " global_k=" << global_k
                      << " topk=" << topk
                      << " threads=" << rerank_debug.omp_threads
                      << " wall_ms=" << rpq_cpu_rerank_ms
                      << " sort_ms=" << rerank_debug.sort_ms
                      << " dist_heap_ms=" << rerank_debug.dist_heap_ms
                      << " other_ms=" << rerank_other_ms
                      << " pinned=" << rerank_debug.pinned
                      << " persistent=" << rerank_debug.persistent
                      << " avg_valid_candidates=" << rerank_debug.avg_valid_candidates
                      << " avg_adjacent_gap=" << rerank_debug.avg_adjacent_gap
                      << " max_adjacent_gap=" << rerank_debug.max_adjacent_gap
                      << " candidate_invalid=" << candidate_locality.invalid
                      << " candidate_duplicates=" << candidate_locality.duplicates
                      << " candidate_in_probe_range=" << candidate_locality.in_probe_range
                      << " candidate_avg_adjacent_gap="
                      << (candidate_locality.adjacent_gap_count > 0
                              ? (double)candidate_locality.adjacent_gap_sum /
                                    (double)candidate_locality.adjacent_gap_count
                              : 0.0)
                      << " candidate_max_adjacent_gap=" << candidate_locality.max_adjacent_gap
                      << " candidate_avg_probe_span=" << candidate_locality.avg_probe_span
                      << " candidate_max_probe_span=" << candidate_locality.max_probe_span
                      << std::endl;
        }
    }
}

void ivfpq_fine_residual_pq_gpu(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n)
{
    if (!ctx || batch_n <= 0) return;
    const IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int pq_m = fine.residual_pq_gpu_spec.pq_m;
    const int tile = pq_m == 20 ? resolve_special_m_fine_query_tile(batch_n) : batch_n;
    if (fine.phase_log_enabled && tile < batch_n) {
        std::cerr << "[insituann:ivfpq_fine:phase]"
                  << " residual_pq_m20_tiled"
                  << " batch_n=" << batch_n
                  << " pq_m=" << pq_m
                  << " fine_query_tile=" << tile
                  << std::endl;
    }
    for (int off = 0; off < batch_n; off += tile) {
        const int tile_n = std::min(tile, batch_n - off);
        ivfpq_fine_residual_pq_gpu_tile(ctx, batch_start + off, tile_n, off, true);
    }
}

void ivfpq_fine_residual_pq_gpu_candidates(
    IVFPQSearchCtx* ctx,
    const IVFPQBatchView& view)
{
    if (!ctx || view.batch_n <= 0) return;
    const IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int pq_m = fine.residual_pq_gpu_spec.pq_m;
    const int tile = pq_m == 20 ? resolve_special_m_fine_query_tile(view.batch_n) : view.batch_n;
    for (int off = 0; off < view.batch_n; off += tile) {
        const int tile_n = std::min(tile, view.batch_n - off);
        ivfpq_fine_residual_pq_gpu_tile(
            ctx,
            view.batch_start + off,
            tile_n,
            off,
            false);
    }
}

void ivfpq_rerank_residual_pq_candidates_cpu(
    IVFPQSearchCtx* ctx,
    const IVFPQBatchView& view)
{
    if (!ctx || view.batch_n <= 0) return;
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int dim = arg.n_dim;
    const int topk = arg.k;
    const int nprobe = arg.n_probes;
    const int global_k = fine.residual_pq_gpu_spec.global_k;
    const int num_threads = fine.cpu_fine_num_threads;
    const int pq_m = fine.residual_pq_gpu_spec.pq_m;
    const int tile = pq_m == 20 ? resolve_special_m_fine_query_tile(view.batch_n) : view.batch_n;
    for (int off = 0; off < view.batch_n; off += tile) {
        const int tile_n = std::min(tile, view.batch_n - off);
        const uint8_t* batch_query_u8 = view.h_queries_u8
            ? view.h_queries_u8 + (size_t)off * dim
            : nullptr;
        const float* batch_query_fp32 = view.h_queries_fp32 + (size_t)off * dim;
        int* h_candidates = view.h_rerank_candidate_idx + (size_t)off * global_k;
        int* h_topk_local = view.h_topk_local_idx_batch + (size_t)off * topk;
        float* h_dist_out = view.h_topk_dist_out + (size_t)off * topk;
        RerankDebugStats rerank_debug;
        const bool kernel_breakdown = false;
        rerank_probe_candidates_cpu(
            fine.h_base_u8,
            batch_query_u8,
            fine.h_base_fp32,
            batch_query_fp32,
            fine.pq_use_float_rerank != 0,
            h_candidates,
            tile_n,
            dim,
            1,
            global_k,
            topk,
            h_topk_local,
            h_dist_out,
            num_threads,
            tile_n * std::max(1, nprobe),
            kernel_breakdown ? &rerank_debug : nullptr);
    }
}

void ivfpq_prewarm_residual_pq_rerank_cpu(
    IVFPQSearchCtx* ctx,
    int batch_n)
{
    if (!ctx) return;
    const IVFPQSearchArg& arg = ctx->arg;
    const IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int max_threads = std::max(
        1,
        fine.cpu_fine_num_threads > 0 ? fine.cpu_fine_num_threads : omp_get_max_threads());
    const int task_count = std::max(1, batch_n) * std::max(1, arg.n_probes);
    const int T = insituann::resolve_adaptive_thread_count(max_threads, task_count);
    const bool pin_threads = cpu_rerank_pin_enabled();

    std::lock_guard<std::mutex> run_lock(rerank_pool_run_mutex());
    RerankPoolState& state = rerank_pool_state_for_threads(T);
    insituann::PersistentThreadPool& pool = insituann::persistent_thread_pool_for_threads(T);
    pool.run([&](int tid) {
        if (pin_threads && !state.pinned[(size_t)tid]) {
            insituann::pin_thread_to_physical_core(tid);
            state.pinned[(size_t)tid] = 1;
        }
    });
}
