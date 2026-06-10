#include "search/ivfpq/ivfpq_search_ctx.h"
#include "search/ivfpq/stage/ivfpq_stages.cuh"
#include "search/ivfpq/pipeline/ivfpq_pipeline.cuh"
#include "benchmark/search_benchmark.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

void ivfpq_pipeline_cpu(IVFPQSearchCtx* ctx) {
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQCoarseCtx& coarse = ctx->coarse;
    IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int dim = arg.n_dim;
    const int nprobe = arg.n_probes;
    const int query_batch_size = coarse.query_batch_size;
    const int coarse_sub_batch_size = coarse.coarse_sub_batch_size;
    int batch_id = 0;
    double total_coarse_ms = 0.0;
    double total_pq_fine_ms = 0.0;
    double total_map_ids_ms = 0.0;
    double total_batch_ms = 0.0;

    for (int batch_start = 0; batch_start < arg.n_query; batch_start += query_batch_size) {
        const int batch_n = std::min(query_batch_size, arg.n_query - batch_start);
        const float* batch_query = arg.h_queries_fp32 + (size_t)batch_start * dim;
        const auto batch_t0 = std::chrono::high_resolution_clock::now();
        if (ctx->benchmark) {
            ctx->benchmark->startBatch(batch_id, batch_start, batch_n);
        }

        const auto coarse_t0 = std::chrono::high_resolution_clock::now();
        fine.d_query_batch_valid = 0;
        fine.d_top_nprobe_batch_valid = 0;
        fine.h_top_nprobe_batch_valid = 0;
        const bool consume_probe_on_gpu = fine.consume_probe_on_gpu != 0;
        const bool reuse_query_on_gpu = fine.reuse_query_on_gpu != 0;
        if (reuse_query_on_gpu) {
            ivfpq_coarse_preload_query_batch(ctx, batch_query, batch_n);
            ivfpq_coarse_preloaded_to_device(ctx, batch_n, fine.d_top_nprobe_batch);
            fine.d_query_batch_valid = 1;
            fine.d_top_nprobe_batch_valid = 1;
        }
        for (int coarse_off = 0; !reuse_query_on_gpu && coarse_off < batch_n; coarse_off += coarse_sub_batch_size) {
            const int n_this = std::min(coarse_sub_batch_size, batch_n - coarse_off);
            const float* sub_query = batch_query + (size_t)coarse_off * dim;
            if (consume_probe_on_gpu) {
                ivfpq_coarse_to_device(
                    ctx,
                    sub_query,
                    n_this,
                    fine.d_top_nprobe_batch + (size_t)coarse_off * nprobe);
                fine.d_top_nprobe_batch_valid = 1;
            } else {
                idx_t* sub_coarse_out = fine.h_top_nprobe_batch + (size_t)coarse_off * nprobe;
                ivfpq_coarse(ctx, sub_query, n_this, sub_coarse_out);
                fine.h_top_nprobe_batch_valid = 1;
                if (fine.use_residual_pq_gpu && fine.d_top_nprobe_batch) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        fine.d_top_nprobe_batch + (size_t)coarse_off * nprobe,
                        coarse.d_top_nprobe_index,
                        (size_t)n_this * nprobe * sizeof(idx_t),
                        cudaMemcpyDeviceToDevice,
                        coarse.stream));
                    fine.d_top_nprobe_batch_valid = 1;
                }
                if (arg.h_coarse_cluster_ids_out) {
                    for (int i = 0; i < n_this * nprobe; ++i) {
                        arg.h_coarse_cluster_ids_out[
                            (size_t)(batch_start + coarse_off) * nprobe + i] =
                            (int)sub_coarse_out[i];
                    }
                }
            }
        }
        if (consume_probe_on_gpu) {
            CUDA_SYNC_CHECK(coarse.stream, "ivfpq stage1 coarse batch for gpu");
        }
        const auto coarse_t1 = std::chrono::high_resolution_clock::now();
        const double coarse_ms = std::chrono::duration<double, std::milli>(coarse_t1 - coarse_t0).count();
        total_coarse_ms += coarse_ms;
        if (ctx->benchmark) {
            ctx->benchmark->addStageTime(
                "coarse_search",
                coarse_ms);
        }

        const auto fine_t0 = std::chrono::high_resolution_clock::now();
        ivfpq_fine(ctx, batch_start, batch_n);
        const auto fine_t1 = std::chrono::high_resolution_clock::now();
        const double pq_fine_ms = std::chrono::duration<double, std::milli>(fine_t1 - fine_t0).count();
        total_pq_fine_ms += pq_fine_ms;
        if (ctx->benchmark) {
            ctx->benchmark->addStageTime(
                "cpu_fine",
                pq_fine_ms);
            ctx->benchmark->addStageTime("pq_fine_total", pq_fine_ms);
        }

        const auto map_t0 = std::chrono::high_resolution_clock::now();
        ivfpq_map_ids(ctx, batch_start, batch_n);
        const auto map_t1 = std::chrono::high_resolution_clock::now();
        const double map_ids_ms = std::chrono::duration<double, std::milli>(map_t1 - map_t0).count();
        total_map_ids_ms += map_ids_ms;
        const auto batch_t1 = std::chrono::high_resolution_clock::now();
        total_batch_ms += std::chrono::duration<double, std::milli>(batch_t1 - batch_t0).count();
        if (ctx->benchmark) {
            ctx->benchmark->addStageTime(
                "probe_metadata",
                map_ids_ms);
            ctx->benchmark->addStageTime("pq_map_ids", map_ids_ms);
            ctx->benchmark->stopBatch();
        }
        ++batch_id;
    }

    if (ctx->benchmark) {
        const double avg_adc_ms = ctx->benchmark->avgStageTimeMs("pq_adc_lut_scan");
        const double avg_residual_ms = ctx->benchmark->avgStageTimeMs("pq_residual");
        const double avg_lut_build_ms = ctx->benchmark->avgStageTimeMs("pq_lut_build");
        const double avg_lut_d2h_ms = ctx->benchmark->avgStageTimeMs("pq_lut_d2h");
        const double avg_adc_lookup_ms = ctx->benchmark->avgStageTimeMs("pq_adc_lookup");
        const double avg_heap_push_ms = ctx->benchmark->avgStageTimeMs("pq_heap_push");
        const double avg_rerank_ms = ctx->benchmark->avgStageTimeMs("pq_rerank");
        const double avg_rpq_gpu_search_ms = ctx->benchmark->avgStageTimeMs("rpq_gpu_search");
        const double avg_rpq_gpu_wall_ms = ctx->benchmark->avgStageTimeMs("rpq_gpu_wall");
        const double avg_rpq_probe_topk_ms = ctx->benchmark->avgStageTimeMs("rpq_probe_topk");
        const double avg_rpq_lut_build_ms = ctx->benchmark->avgStageTimeMs("rpq_lut_build");
        const double avg_rpq_adc_scan_ms = ctx->benchmark->avgStageTimeMs("rpq_adc_scan");
        const double avg_rpq_global_reduce_ms = ctx->benchmark->avgStageTimeMs("rpq_global_reduce");
        const double avg_rpq_desc_ms = ctx->benchmark->avgStageTimeMs("rpq_desc");
        const double avg_rpq_group_merge_ms = ctx->benchmark->avgStageTimeMs("rpq_group_merge");
        const double avg_rpq_final_merge_ms = ctx->benchmark->avgStageTimeMs("rpq_final_merge");
        const double avg_rpq_d2h_ids_ms = ctx->benchmark->avgStageTimeMs("rpq_d2h_ids");
        const double avg_rpq_cpu_rerank_ms = ctx->benchmark->avgStageTimeMs("rpq_cpu_rerank");
        const double avg_batch_ms = batch_id > 0 ? total_batch_ms / (double)batch_id : 0.0;
        const double avg_coarse_ms = batch_id > 0 ? total_coarse_ms / (double)batch_id : 0.0;
        const double avg_pq_fine_ms = batch_id > 0 ? total_pq_fine_ms / (double)batch_id : 0.0;
        const double avg_map_ids_ms = batch_id > 0 ? total_map_ids_ms / (double)batch_id : 0.0;
        const double avg_pq_unaccounted_ms = avg_pq_fine_ms - avg_adc_ms - avg_rerank_ms;
        ctx->benchmark->addField("ivfpq_pipeline", "serial");
        ctx->benchmark->addField("ivfpq_batches", (double)batch_id);
        ctx->benchmark->addField("ivfpq_coarse_total_ms", avg_coarse_ms);
        ctx->benchmark->addField("ivfpq_pq_fine_total_ms", avg_pq_fine_ms);
        ctx->benchmark->addField("ivfpq_adc_lut_scan_total_ms", avg_adc_ms);
        ctx->benchmark->addField("ivfpq_residual_total_ms", avg_residual_ms);
        ctx->benchmark->addField("ivfpq_lut_build_total_ms", avg_lut_build_ms);
        ctx->benchmark->addField("ivfpq_lut_d2h_total_ms", avg_lut_d2h_ms);
        ctx->benchmark->addField("ivfpq_adc_lookup_total_ms", avg_adc_lookup_ms);
        ctx->benchmark->addField("ivfpq_heap_push_total_ms", avg_heap_push_ms);
        ctx->benchmark->addField("ivfpq_rerank_total_ms", avg_rerank_ms);
        ctx->benchmark->addField("ivfpq_pq_fine_overhead_ms", avg_pq_unaccounted_ms);
        ctx->benchmark->addField("ivfpq_map_ids_total_ms", avg_map_ids_ms);
        ctx->benchmark->addField("ivfpq_batch_total_ms", avg_batch_ms);
        ctx->benchmark->addField("ivfpq_avg_batch_ms", avg_batch_ms);
        ctx->benchmark->addField("rpq_gpu_search_ms", avg_rpq_gpu_search_ms);
        ctx->benchmark->addField("rpq_gpu_wall_ms", avg_rpq_gpu_wall_ms);
        ctx->benchmark->addField("rpq_probe_topk_ms", avg_rpq_probe_topk_ms);
        ctx->benchmark->addField("rpq_lut_build_ms", avg_rpq_lut_build_ms);
        ctx->benchmark->addField("rpq_adc_scan_ms", avg_rpq_adc_scan_ms);
        ctx->benchmark->addField("rpq_global_reduce_ms", avg_rpq_global_reduce_ms);
        ctx->benchmark->addField("rpq_desc_ms", avg_rpq_desc_ms);
        ctx->benchmark->addField("rpq_group_merge_ms", avg_rpq_group_merge_ms);
        ctx->benchmark->addField("rpq_final_merge_ms", avg_rpq_final_merge_ms);
        ctx->benchmark->addField("rpq_d2h_ids_ms", avg_rpq_d2h_ids_ms);
        ctx->benchmark->addField("rpq_cpu_rerank_ms", avg_rpq_cpu_rerank_ms);
        ctx->benchmark->addField("pq_scanned_codes", (double)ctx->pq_scanned_codes_total);
        ctx->benchmark->addField("pq_adc_lookups", (double)ctx->pq_adc_lookups_total);
        ctx->benchmark->addField(
            "pq_adc_codes_per_ms",
            total_pq_fine_ms > 0.0 && avg_adc_ms > 0.0
                ? (double)ctx->pq_scanned_codes_total / (avg_adc_ms * (double)batch_id)
                : 0.0);
    }
}

namespace {

struct IVFPQChunkSlot {
    IVFPQBatchView view{};
    idx_t* h_top_nprobe_batch = nullptr;
    int* h_rerank_candidate_idx = nullptr;
    int* h_topk_local_idx_batch = nullptr;

    void allocate(const IVFPQSearchCtx& ctx) {
        const IVFPQSearchArg& arg = ctx.arg;
        const IVFPQStandaloneFineCtx& fine = ctx.fine;
        const int batch_size = ctx.coarse.query_batch_size;
        if (!fine.consume_probe_on_gpu) {
            CUDA_CHECK(cudaMallocHost(
                reinterpret_cast<void**>(&h_top_nprobe_batch),
                (size_t)batch_size * arg.n_probes * sizeof(idx_t)));
        }
        if (fine.use_residual_pq_gpu) {
            CUDA_CHECK(cudaMallocHost(
                reinterpret_cast<void**>(&h_rerank_candidate_idx),
                (size_t)batch_size * fine.residual_pq_gpu_spec.global_k * sizeof(int)));
        }
        h_topk_local_idx_batch = static_cast<int*>(
            std::malloc((size_t)batch_size * arg.k * sizeof(int)));
        if (!h_topk_local_idx_batch || (fine.use_residual_pq_gpu && !h_rerank_candidate_idx)) {
            throw std::bad_alloc();
        }
    }

    void release() {
        if (h_top_nprobe_batch) cudaFreeHost(h_top_nprobe_batch);
        if (h_rerank_candidate_idx) cudaFreeHost(h_rerank_candidate_idx);
        std::free(h_topk_local_idx_batch);
        h_top_nprobe_batch = nullptr;
        h_rerank_candidate_idx = nullptr;
        h_topk_local_idx_batch = nullptr;
    }

    ~IVFPQChunkSlot() { release(); }
};

struct IVFPQCpuChunkTiming {
    double rerank_ms = 0.0;
    double map_ms = 0.0;
};

static void bind_ivfpq_slot(IVFPQSearchCtx* ctx, const IVFPQChunkSlot& slot) {
    IVFPQStandaloneFineCtx& fine = ctx->fine;
    fine.h_top_nprobe_batch = slot.view.h_top_nprobe_batch;
    fine.h_rerank_candidate_idx = slot.view.h_rerank_candidate_idx;
    fine.h_topk_local_idx_batch = slot.view.h_topk_local_idx_batch;
}

static void fill_ivfpq_slot_view(
    IVFPQSearchCtx* ctx,
    IVFPQChunkSlot& slot,
    int batch_id,
    int batch_start,
    int batch_n)
{
    const IVFPQSearchArg& arg = ctx->arg;
    const IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int dim = arg.n_dim;
    slot.view = {};
    slot.view.batch_id = batch_id;
    slot.view.batch_start = batch_start;
    slot.view.batch_n = batch_n;
    slot.view.h_queries_fp32 = arg.h_queries_fp32 + (size_t)batch_start * dim;
    slot.view.h_queries_u8 = fine.h_queries_u8 ? fine.h_queries_u8 + (size_t)batch_start * dim : nullptr;
    slot.view.h_topk_dist_out = arg.h_topk_dist_out + (size_t)batch_start * arg.k;
    slot.view.h_topk_index_out = arg.h_topk_index_out + (size_t)batch_start * arg.k;
    slot.view.h_top_nprobe_batch = slot.h_top_nprobe_batch;
    slot.view.h_rerank_candidate_idx = slot.h_rerank_candidate_idx;
    slot.view.h_topk_local_idx_batch = slot.h_topk_local_idx_batch;
}

static double ivfpq_chunk_overlap_gpu_work(IVFPQSearchCtx* ctx, const IVFPQBatchView& view) {
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQCoarseCtx& coarse = ctx->coarse;
    IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int dim = arg.n_dim;
    const int nprobe = arg.n_probes;
    const int coarse_sub_batch_size = coarse.coarse_sub_batch_size;
    const auto t0 = std::chrono::high_resolution_clock::now();

    fine.d_query_batch_valid = 0;
    fine.d_top_nprobe_batch_valid = 0;
    fine.h_top_nprobe_batch_valid = 0;
    const bool consume_probe_on_gpu = fine.consume_probe_on_gpu != 0;
    const bool reuse_query_on_gpu = fine.reuse_query_on_gpu != 0;
    if (reuse_query_on_gpu) {
        ivfpq_coarse_preload_query_batch(ctx, view.h_queries_fp32, view.batch_n);
        ivfpq_coarse_preloaded_to_device(ctx, view.batch_n, fine.d_top_nprobe_batch);
        fine.d_query_batch_valid = 1;
        fine.d_top_nprobe_batch_valid = 1;
    }
    for (int coarse_off = 0; !reuse_query_on_gpu && coarse_off < view.batch_n; coarse_off += coarse_sub_batch_size) {
        const int n_this = std::min(coarse_sub_batch_size, view.batch_n - coarse_off);
        const float* sub_query = view.h_queries_fp32 + (size_t)coarse_off * dim;
        if (consume_probe_on_gpu) {
            ivfpq_coarse_to_device(
                ctx,
                sub_query,
                n_this,
                fine.d_top_nprobe_batch + (size_t)coarse_off * nprobe);
            fine.d_top_nprobe_batch_valid = 1;
        } else {
            idx_t* sub_coarse_out = view.h_top_nprobe_batch + (size_t)coarse_off * nprobe;
            ivfpq_coarse(ctx, sub_query, n_this, sub_coarse_out);
            fine.h_top_nprobe_batch_valid = 1;
            if (fine.use_residual_pq_gpu && fine.d_top_nprobe_batch) {
                CUDA_CHECK(cudaMemcpyAsync(
                    fine.d_top_nprobe_batch + (size_t)coarse_off * nprobe,
                    coarse.d_top_nprobe_index,
                    (size_t)n_this * nprobe * sizeof(idx_t),
                    cudaMemcpyDeviceToDevice,
                    coarse.stream));
                fine.d_top_nprobe_batch_valid = 1;
            }
            if (arg.h_coarse_cluster_ids_out) {
                for (int i = 0; i < n_this * nprobe; ++i) {
                    arg.h_coarse_cluster_ids_out[
                        (size_t)(view.batch_start + coarse_off) * nprobe + i] =
                        (int)sub_coarse_out[i];
                }
            }
        }
    }
    if (consume_probe_on_gpu) {
        CUDA_SYNC_CHECK(coarse.stream, "ivfpq chunk_overlap coarse batch for gpu");
    }
    ivfpq_fine_residual_pq_gpu_candidates(ctx, view);
    const auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static IVFPQCpuChunkTiming ivfpq_chunk_overlap_cpu_work(
    IVFPQSearchCtx* ctx,
    IVFPQBatchView view)
{
    IVFPQCpuChunkTiming timing;
    const auto rerank_t0 = std::chrono::high_resolution_clock::now();
    ivfpq_rerank_residual_pq_candidates_cpu(ctx, view);
    const auto rerank_t1 = std::chrono::high_resolution_clock::now();
    timing.rerank_ms = std::chrono::duration<double, std::milli>(rerank_t1 - rerank_t0).count();

    const auto map_t0 = std::chrono::high_resolution_clock::now();
    ivfpq_map_ids_view(ctx, view);
    const auto map_t1 = std::chrono::high_resolution_clock::now();
    timing.map_ms = std::chrono::duration<double, std::milli>(map_t1 - map_t0).count();
    return timing;
}

struct IVFPQCpuChunkJob {
    IVFPQSearchCtx* owner = nullptr;
    IVFPQBatchView view{};
    bool prewarm = false;
    int prewarm_batch_n = 0;
};

class IVFPQCpuChunkExecutor {
public:
    IVFPQCpuChunkExecutor()
        : worker_([this]() { worker_loop(); }) {}

    IVFPQCpuChunkExecutor(const IVFPQCpuChunkExecutor&) = delete;
    IVFPQCpuChunkExecutor& operator=(const IVFPQCpuChunkExecutor&) = delete;

    ~IVFPQCpuChunkExecutor() noexcept {
        stop_worker_noexcept();
    }

    void submit(const IVFPQCpuChunkJob& job) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this]() { return job_done_ && !has_job_; });
        pending_job_ = job;
        latest_timing_ = {};
        error_ = nullptr;
        job_done_ = false;
        has_job_ = true;
        lock.unlock();
        cv_.notify_one();
    }

    IVFPQCpuChunkTiming wait() {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this]() { return job_done_; });
        auto error = error_;
        error_ = nullptr;
        IVFPQCpuChunkTiming timing = latest_timing_;
        lock.unlock();
        if (error) std::rethrow_exception(error);
        return timing;
    }

private:
    void worker_loop() {
        for (;;) {
            IVFPQCpuChunkJob job{};
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this]() { return has_job_ || stop_; });
                if (stop_ && !has_job_) return;
                job = pending_job_;
                has_job_ = false;
            }

            IVFPQCpuChunkTiming timing{};
            std::exception_ptr error;
            try {
                if (job.prewarm) {
                    ivfpq_prewarm_residual_pq_rerank_cpu(job.owner, job.prewarm_batch_n);
                } else {
                    timing = ivfpq_chunk_overlap_cpu_work(job.owner, job.view);
                }
            } catch (...) {
                error = std::current_exception();
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                latest_timing_ = timing;
                error_ = error;
                job_done_ = true;
            }
            cv_.notify_all();
        }
    }

    void stop_worker_noexcept() noexcept {
        if (!worker_.joinable()) return;
        try {
            wait();
        } catch (...) {
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        worker_.join();
    }

    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    IVFPQCpuChunkJob pending_job_{};
    IVFPQCpuChunkTiming latest_timing_{};
    bool has_job_ = false;
    bool job_done_ = true;
    bool stop_ = false;
    std::exception_ptr error_;
};

}  // namespace

void ivfpq_pipeline_chunk_overlap(IVFPQSearchCtx* ctx) {
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQCoarseCtx& coarse = ctx->coarse;
    IVFPQStandaloneFineCtx& fine = ctx->fine;
    if (!fine.use_residual_pq_gpu) {
        ivfpq_pipeline_cpu(ctx);
        return;
    }

    const int query_batch_size = coarse.query_batch_size;
    const int n_batches = (arg.n_query + query_batch_size - 1) / query_batch_size;
    int batch_id = 0;
    double total_gpu_ms = 0.0;
    double total_cpu_rerank_ms = 0.0;
    double total_map_ms = 0.0;

    IVFPQStandaloneFineCtx owner_fine = fine;
    IVFPQChunkSlot slots[2];
    slots[0].allocate(*ctx);
    slots[1].allocate(*ctx);

    IVFPQCpuChunkExecutor cpu_executor;
    IVFPQCpuChunkJob prewarm_job{};
    prewarm_job.owner = ctx;
    prewarm_job.prewarm = true;
    prewarm_job.prewarm_batch_n = query_batch_size;
    cpu_executor.submit(prewarm_job);
    (void)cpu_executor.wait();

    bool have_cpu_job = false;
    const auto pipeline_t0 = std::chrono::high_resolution_clock::now();

    auto wait_cpu = [&]() {
        if (!have_cpu_job) return;
        IVFPQCpuChunkTiming timing = cpu_executor.wait();
        have_cpu_job = false;
        total_cpu_rerank_ms += timing.rerank_ms;
        total_map_ms += timing.map_ms;
        if (ctx->benchmark) {
            ctx->benchmark->addStageTime("pq_rerank", timing.rerank_ms);
            ctx->benchmark->addStageTime("rpq_cpu_rerank", timing.rerank_ms);
            ctx->benchmark->addStageTime("probe_metadata", timing.map_ms);
            ctx->benchmark->addStageTime("pq_map_ids", timing.map_ms);
        }
    };

    try {
        for (int batch_start = 0; batch_start < arg.n_query; batch_start += query_batch_size, ++batch_id) {
            const int batch_n = std::min(query_batch_size, arg.n_query - batch_start);
            IVFPQChunkSlot& slot = slots[batch_id & 1];
            fill_ivfpq_slot_view(ctx, slot, batch_id, batch_start, batch_n);
            bind_ivfpq_slot(ctx, slot);
            const double gpu_ms = ivfpq_chunk_overlap_gpu_work(ctx, slot.view);
            total_gpu_ms += gpu_ms;
            if (ctx->benchmark) {
                ctx->benchmark->addStageTime("ivfpq_chunk_gpu", gpu_ms);
            }

            wait_cpu();

            IVFPQCpuChunkJob cpu_job{};
            cpu_job.owner = ctx;
            cpu_job.view = slot.view;
            cpu_executor.submit(cpu_job);
            have_cpu_job = true;
        }
        wait_cpu();
        cudaStreamSynchronize(coarse.stream);
        CHECK_CUDA_ERRORS;
    } catch (...) {
        if (have_cpu_job) {
            try { cpu_executor.wait(); } catch (...) {}
            have_cpu_job = false;
        }
        fine = owner_fine;
        throw;
    }

    const auto pipeline_t1 = std::chrono::high_resolution_clock::now();
    const double pipeline_wall_ms = std::chrono::duration<double, std::milli>(pipeline_t1 - pipeline_t0).count();
    fine = owner_fine;

    if (ctx->benchmark) {
        const double avg_gpu_ms = batch_id > 0 ? total_gpu_ms / (double)batch_id : 0.0;
        const double avg_rerank_ms = batch_id > 0 ? total_cpu_rerank_ms / (double)batch_id : 0.0;
        const double avg_map_ms = batch_id > 0 ? total_map_ms / (double)batch_id : 0.0;
        const double avg_batch_ms = batch_id > 0 ? pipeline_wall_ms / (double)batch_id : 0.0;
        const double avg_adc_ms = ctx->benchmark->avgStageTimeMs("pq_adc_lut_scan");
        ctx->benchmark->addField("ivfpq_pipeline", "chunk_overlap");
        ctx->benchmark->addField("ivfpq_batches", (double)batch_id);
        ctx->benchmark->addField("ivfpq_chunk_gpu_ms", avg_gpu_ms);
        ctx->benchmark->addField("ivfpq_pq_fine_total_ms", avg_gpu_ms + avg_rerank_ms);
        ctx->benchmark->addField("ivfpq_adc_lut_scan_total_ms", avg_adc_ms);
        ctx->benchmark->addField("ivfpq_rerank_total_ms", avg_rerank_ms);
        ctx->benchmark->addField("ivfpq_map_ids_total_ms", avg_map_ms);
        ctx->benchmark->addField("ivfpq_batch_total_ms", avg_batch_ms);
        ctx->benchmark->addField("ivfpq_avg_batch_ms", avg_batch_ms);
        ctx->benchmark->addField("rpq_cpu_rerank_ms", avg_rerank_ms);
        ctx->benchmark->addField("pq_scanned_codes", (double)ctx->pq_scanned_codes_total);
        ctx->benchmark->addField("pq_adc_lookups", (double)ctx->pq_adc_lookups_total);
    }
}
