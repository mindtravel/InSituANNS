// ============================================================
// CPU 精筛流水（串行模式，所有 batch 用 pool_slot=0）
// ============================================================
#include "utils/pch.h"
#include "search/ivfflat/pipeline/ivfflat_pipeline.cuh"
#include "search/ivfflat/ivfflat_search.cuh"
#include "search/ivfflat/ivfflat_search_ctx.h"
#include "utils/utils.cuh"
#include "search/ivfflat/stage/ivfflat_stages.cuh"
#include "search/kernels/fine/cpu_fine/schedulers/thread_stats.h"
#include "search/kernels/fine/cpu_fine/executor/cpu_fine_executor.h"
#include "l2norm/l2norm.cuh"
#include "l2norm/l2norm_fp16.cuh"
#include "benchmark/search_benchmark.h"
#include "ivfflat_pipeline_cpu_overlap.cuh"
#include "ivfflat_probe_metadata.cuh"

#include <cstring>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <algorithm>

static void ivfflat_cpu_fine_job(void* owner, const insituann::cpu_fine::CpuFineBatchView& view) {
    ivfflat_fine_cpu(static_cast<IVFSearchCtx*>(owner), view);
}

static void ivfflat_pipeline_cpu_serial(
    IVFSearchCtx* ctx,
    IVFSearchBenchmarkResult* benchmark_result
) {
    IVFFlatCoarseCtx* coarse = &ctx->flat_coarse;
    IVFFlatFineCtx* fine = &ctx->flat_fine;
    IVFSearchArg* arg = &ctx->arg;
    const int dim = arg->n_dim;
    const int k   = arg->k;
    const int n_probes = arg->n_probes;
    const int n_query = arg->n_query;
    const int batch_size = arg->query_batch_size;
    const float* h_queries = coarse->h_queries;
    const uint8_t* h_queries_u8 = coarse->h_queries_u8;
    float* h_dist_out   = coarse->h_topk_dist_out;
    idx_t* h_idx_out    = coarse->h_topk_index_out;

    const int n_batches = (n_query + batch_size - 1) / batch_size;
    cudaStream_t stream = coarse->stream_0;

    ivfflat_prepare(ctx);
    const int coarse_sub_batch_size = (coarse->coarse_sub_batch_size > 0)
                                      ? std::min(coarse->coarse_sub_batch_size, batch_size)
                                      : batch_size;

    std::unique_ptr<insituann::SearchBenchmark> benchmark;
    if (arg->benchmark_mode != IVF_SEARCH_BENCHMARK_DISABLED || benchmark_result) {
        benchmark = std::make_unique<insituann::SearchBenchmark>(*arg);
        benchmark->startTotal();
    }
    auto time_stage = [&](const char* name, auto&& fn) {
        (void)name;
        if (!benchmark) {
            fn();
            return 0.0;
        }
        const auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        cudaStreamSynchronize(stream);
        CHECK_CUDA_ERRORS;
        const auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    auto collect_cpu_fine_scan_stats = [&]() {
        long long candidate_vectors = 0;
        long long max_candidates_per_query = 0;
        int max_probe_list_size = 0;
        if (!fine->h_top_nprobe_batch || !fine->h_cluster_sizes) {
            return std::make_tuple(candidate_vectors, max_candidates_per_query, max_probe_list_size);
        }
        for (int q = 0; q < coarse->current_n_querys; ++q) {
            long long query_candidates = 0;
            for (int p = 0; p < n_probes; ++p) {
                const idx_t cluster = fine->h_top_nprobe_batch[(size_t)q * n_probes + p];
                if (cluster < 0 || cluster >= arg->n_total_clusters) continue;
                const int list_size = fine->h_cluster_sizes[(int)cluster];
                query_candidates += list_size;
                max_probe_list_size = std::max(max_probe_list_size, list_size);
            }
            candidate_vectors += query_candidates;
            max_candidates_per_query = std::max(max_candidates_per_query, query_candidates);
        }
        return std::make_tuple(candidate_vectors, max_candidates_per_query, max_probe_list_size);
    };

    long long total_candidate_vectors = 0;
    long long global_max_candidates_per_query = 0;
    int global_max_probe_list_size = 0;
    insituann::cpu_fine::CpuFineExecutor fine_executor(false);

    for (int bi = 0; bi < n_batches; ++bi) {
            const int batch_start = bi * batch_size;
            const int batch_curr  = std::min(batch_size, n_query - batch_start);
            if (benchmark) {
                benchmark->startBatch(bi, batch_start, batch_curr);
            }

            const int sid = 0;
            const float* batch_queries = h_queries + (size_t)batch_start * dim;
            const uint8_t* batch_queries_u8 = h_queries_u8 ? (h_queries_u8 + (size_t)batch_start * dim) : nullptr;
            float* batch_dist_out = h_dist_out + (size_t)batch_start * k;
            idx_t* batch_idx_out = h_idx_out + (size_t)batch_start * k;
            coarse->h_queries        = batch_queries;
            coarse->h_queries_u8     = batch_queries_u8;
            coarse->h_topk_dist_out  = batch_dist_out;
            coarse->h_topk_index_out = batch_idx_out;
            double query_preprocess_ms = 0.0;
            double coarse_search_ms = 0.0;
            double coarse_stage1_ms = 0.0;
            double coarse_d2h_ms = 0.0;
            double coarse_gemm_ms = 0.0;
            double coarse_topk_ms = 0.0;
            double probe_metadata_ms = 0.0;
            double cpu_fine_ms = 0.0;

            IVFFlatCoarseCtx* coarse_buffers = coarse;
            if (!fine->h_top_nprobe_batch) {
                throw std::runtime_error("pipeline: missing h_top_nprobe_batch scratch; prepare was not completed");
            }

            for (int coarse_off = 0; coarse_off < batch_curr; coarse_off += coarse_sub_batch_size) {
                const int n_this = std::min(coarse_sub_batch_size, batch_curr - coarse_off);
                const float* sub_query = batch_queries + (size_t)coarse_off * dim;

                coarse->current_n_querys = n_this;

                query_preprocess_ms += time_stage("query_preprocess", [&]() {
                    NVTX_PUSH("Query_Preprocess_H2D_Norm");
                    cudaMemcpyAsync(coarse_buffers->d_pool_query_batch[sid],
                                    sub_query,
                                    (size_t)n_this * dim * sizeof(float),
                                    cudaMemcpyHostToDevice, stream);
                    compute_l2_norm_gpu(
                        coarse_buffers->d_pool_query_batch[sid],
                        coarse_buffers->d_pool_query_norm[sid],
                        n_this,
                        arg->n_dim,
                        L2NORM_AUTO, stream);

                    if (arg->fp16_coarse) {
                        std::vector<__half> h_query_fp16((size_t)n_this * dim);
                        for (int i = 0; i < n_this * dim; i++) {
                            h_query_fp16[i] = __float2half_rn(sub_query[i]);
                        }
                        cudaMemcpy(coarse_buffers->d_pool_query_fp16[sid],
                                        h_query_fp16.data(),
                                        (size_t)n_this * dim * sizeof(__half),
                                        cudaMemcpyHostToDevice);
                        compute_l2_norm_fp16_gpu(
                            coarse_buffers->d_pool_query_fp16[sid],
                            coarse_buffers->d_pool_query_norm_fp16[sid],
                            n_this,
                            arg->n_dim,
                            stream);
                    }
                    NVTX_POP();
                });

                coarse_search_ms += time_stage("coarse_search", [&]() {
                    coarse->debug_coarse_gemm_ms = 0.0;
                    coarse->debug_coarse_topk_ms = 0.0;
                    coarse_stage1_ms += time_stage("coarse_stage1", [&]() {
                        ivfflat_coarse(ctx, sid);
                        CHECK_CUDA_ERRORS;
                    });
                    coarse_gemm_ms += coarse->debug_coarse_gemm_ms;
                    coarse_topk_ms += coarse->debug_coarse_topk_ms;

                    coarse_d2h_ms += time_stage("coarse_d2h", [&]() {
                        CUDA_CHECK(cudaMemcpyAsync(fine->h_top_nprobe_batch + (size_t)coarse_off * n_probes,
                                    coarse->d_top_nprobe_index[sid],
                                    (size_t)n_this * n_probes * sizeof(idx_t), cudaMemcpyDeviceToHost, stream));
                        if (coarse->h_coarse_dist != nullptr) {
                            CUDA_CHECK(cudaMemcpyAsync(coarse->h_coarse_dist[0] + (size_t)(batch_start + coarse_off) * n_probes,
                                        coarse->d_pool_top_nprobe_dist[sid],
                                        (size_t)n_this * n_probes * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        }
                    });
                });
            }

            coarse->current_n_querys = batch_curr;
            insituann::cpu_fine::CpuProbeMetadataResult metadata{};
            double probe_metadata_d2h_ms = 0.0;
            probe_metadata_ms += time_stage("probe_metadata", [&]() {
                if (coarse_sub_batch_size >= batch_curr) {
                    metadata = insituann::cpu_fine::transfer_cpu_probe_metadata(
                        ctx,
                        sid,
                        batch_curr,
                        stream,
                        {fine->h_cluster_query_offset_batch,
                         fine->h_cluster_query_data_batch,
                         fine->h_active_cluster_ids_batch},
                        "pipeline");
                    probe_metadata_d2h_ms += metadata.d2h_ms;
                }
            });
            if (fine->h_top_nprobe_batch && coarse->h_coarse_index) {
                std::memcpy(coarse->h_coarse_index[0] + (size_t)batch_start * n_probes,
                            fine->h_top_nprobe_batch,
                            (size_t)batch_curr * n_probes * sizeof(idx_t));
            }

            const auto [batch_candidate_vectors, batch_max_candidates_per_query, batch_max_probe_list_size] =
                collect_cpu_fine_scan_stats();
            total_candidate_vectors += batch_candidate_vectors;
            global_max_candidates_per_query =
                std::max(global_max_candidates_per_query, batch_max_candidates_per_query);
            global_max_probe_list_size =
                std::max(global_max_probe_list_size, batch_max_probe_list_size);

            insituann::cpu_fine::CpuFineBatchView fine_view{};
            fine_view.n_query = batch_curr;
            fine_view.h_queries = batch_queries;
            fine_view.h_queries_u8 = batch_queries_u8;
            fine_view.h_topk_dist_out = batch_dist_out;
            fine_view.h_topk_index_out = batch_idx_out;
            fine_view.h_top_nprobe_batch = fine->h_top_nprobe_batch;
            fine_view.h_cluster_query_offset_batch = fine->h_cluster_query_offset_batch;
            fine_view.h_cluster_query_data_batch = fine->h_cluster_query_data_batch;
            fine_view.h_active_cluster_ids_batch = fine->h_active_cluster_ids_batch;
            fine_view.active_cluster_count = metadata.active_cluster_count;
            fine_view.h_topk_local_idx_batch = fine->h_topk_local_idx_batch;
            fine_view.h_query_u8_tmp = fine->h_query_u8_tmp;
            fine_view.h_thread_dists = fine->h_thread_dists;
            fine_view.h_thread_idxs = fine->h_thread_idxs;
            fine_view.h_thread_sizes = fine->h_thread_sizes;
            fine_view.h_thread_touched = fine->h_thread_touched;
            fine_view.h_thread_topk_capacity = fine->h_thread_topk_capacity;
            fine_view.h_thread_query_capacity = fine->h_thread_query_capacity;
            cpu_fine_ms += time_stage("cpu_fine", [&]() {
                fine_executor.submit({ctx, ivfflat_cpu_fine_job, fine_view});
                fine_executor.wait();
            });
            const auto fine_timing = fine_executor.latest_timing();
            if (benchmark) {
                benchmark->addStageTime("query_preprocess", query_preprocess_ms);
                benchmark->addStageTime("coarse_search", coarse_search_ms);
                benchmark->addStageTime("coarse_stage1", coarse_stage1_ms);
                benchmark->addStageTime("coarse_gemm", coarse_gemm_ms);
                benchmark->addStageTime("coarse_topk", coarse_topk_ms);
                benchmark->addStageTime("coarse_d2h", coarse_d2h_ms);
                benchmark->addStageTime("probe_metadata", probe_metadata_ms);
                benchmark->addStageTime("probe_metadata_d2h", probe_metadata_d2h_ms);
                benchmark->addStageTime("cpu_fine", cpu_fine_ms);
                benchmark->addStageTime("cpu_fine_query_prepare", fine_timing.query_prepare_ms);
                benchmark->addStageTime("cpu_fine_metadata_build", fine_timing.metadata_build_ms);
                benchmark->addStageTime("cpu_fine_scratch_clear", fine_timing.scratch_clear_ms);
                benchmark->addStageTime("cpu_fine_task_build", fine_timing.task_build_ms);
                benchmark->addStageTime("cpu_fine_scan", fine_timing.scan_ms);
                benchmark->addStageTime("cpu_fine_merge", fine_timing.merge_ms);
                benchmark->addStageTime("cpu_fine_runner", fine_timing.runner_ms);
                benchmark->addStageTime("cpu_fine_id_map", fine_timing.id_map_ms);
                benchmark->stopBatch();
            }
    }
    cudaStreamSynchronize(stream);
    CHECK_CUDA_ERRORS;
    if (benchmark) {
        benchmark->stopTotal();
        if (arg->benchmark_mode == IVF_SEARCH_BENCHMARK_FULL) {
            benchmark->computeRecallFromResults(h_idx_out, h_dist_out, n_query, k);
        }
        benchmark->addField("coarse_stage1_ms", benchmark->avgStageTimeMs("coarse_stage1"));
        benchmark->addField("coarse_gemm_ms", benchmark->avgStageTimeMs("coarse_gemm"));
        benchmark->addField("coarse_topk_ms", benchmark->avgStageTimeMs("coarse_topk"));
        benchmark->addField("coarse_d2h_ms", benchmark->avgStageTimeMs("coarse_d2h"));
        benchmark->addField("probe_metadata_compact", (double)(fine->h_use_compact_metadata != 0));
        benchmark->addField("probe_metadata_d2h_ms", benchmark->avgStageTimeMs("probe_metadata_d2h"));
        benchmark->addField("cpu_fine_query_prepare_ms", benchmark->avgStageTimeMs("cpu_fine_query_prepare"));
        benchmark->addField("cpu_fine_metadata_build_ms", benchmark->avgStageTimeMs("cpu_fine_metadata_build"));
        benchmark->addField("cpu_fine_scratch_clear_ms", benchmark->avgStageTimeMs("cpu_fine_scratch_clear"));
        benchmark->addField("cpu_fine_task_build_ms", benchmark->avgStageTimeMs("cpu_fine_task_build"));
        benchmark->addField("cpu_fine_scan_ms", benchmark->avgStageTimeMs("cpu_fine_scan"));
        benchmark->addField("cpu_fine_merge_ms", benchmark->avgStageTimeMs("cpu_fine_merge"));
        benchmark->addField("cpu_fine_runner_ms", benchmark->avgStageTimeMs("cpu_fine_runner"));
        benchmark->addField("cpu_fine_id_map_ms", benchmark->avgStageTimeMs("cpu_fine_id_map"));
        benchmark->addField("cpu_fine_candidate_vectors", (double)total_candidate_vectors);
        benchmark->addField("cpu_fine_avg_candidates_per_query",
                            n_query > 0 ? (double)total_candidate_vectors / (double)n_query : 0.0);
        benchmark->addField("cpu_fine_max_candidates_per_query", (double)global_max_candidates_per_query);
        benchmark->addField("cpu_fine_max_probe_list_size", (double)global_max_probe_list_size);
        benchmark->writeResult(benchmark_result);
    }
}

void ivfflat_pipeline_cpu(
    IVFSearchCtx* ctx,
    IVFSearchBenchmarkResult* benchmark_result
) {
    if (ctx->arg.cpu_batch_pipeline_overlap) {
        ivfflat_pipeline_cpu_overlap(ctx, benchmark_result);
        return;
    }
    ivfflat_pipeline_cpu_serial(ctx, benchmark_result);
}
