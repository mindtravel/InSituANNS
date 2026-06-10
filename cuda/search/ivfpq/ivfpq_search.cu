#ifndef _LIMITS_H_
#define _LIMITS_H_
#endif
#include <limits.h>

#include "utils/pch.h"
#include "search/ivfpq/ivfpq_search.cuh"
#include "search/ivfpq/ivfpq_search_ctx.h"
#include "search/ivfpq/scheduler/ivfpq_scheduler.cuh"
#include "search/ivfpq/stage/ivfpq_stages.cuh"
#include "search/ivfflat/ivfflat_search_ctx.h"
#include "benchmark/search_benchmark.h"
#include "utils/check_cuda_error.cuh"

#include <cstdio>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {

const char* ivfpq_search_impl_name(const IVFPQSearchArg* arg) {
    (void)arg;
    return "ivfpq_residual_pq_gpu";
}

IVFSearchArg make_benchmark_arg(const IVFPQSearchArg* arg) {
    IVFSearchArg out = {};
    if (!arg) return out;
    out.n_query = arg->n_query;
    out.query_batch_size = arg->query_batch_size;
    out.n_dim = arg->n_dim;
    out.n_total_clusters = arg->n_total_cluster;
    out.n_total_vectors = arg->n_total_vectors;
    out.n_probes = arg->n_probes;
    out.k = arg->k;
    out.distance_mode = arg->distance_mode;
    out.max_probe_slots = arg->n_probes;
    out.fp16_coarse = arg->fp16_coarse;
    out.benchmark_mode = arg->benchmark_mode;
    out.recall_method = arg->recall_method;
    if (arg->dataset_name) {
        std::strncpy(out.dataset_name, arg->dataset_name, DATASET_NAME_MAX_LEN - 1);
        out.dataset_name[DATASET_NAME_MAX_LEN - 1] = '\0';
    }
    std::strncpy(out.cpu_fine_combo_name, ivfpq_search_impl_name(arg), CPU_FINE_COMBO_NAME_MAX_LEN - 1);
    out.cpu_fine_combo_name[CPU_FINE_COMBO_NAME_MAX_LEN - 1] = '\0';
    return out;
}

}  // namespace

void ivfpq_search(const IVFPQSearchArg* arg, IVFSearchBenchmarkResult* benchmark_result) {
    IVFPQSearchCtx ctx;
    std::unique_ptr<insituann::SearchBenchmark> benchmark;

    try {
        ivfpq_prepare(&ctx, arg);
        if (arg && arg->benchmark_mode != IVF_SEARCH_BENCHMARK_DISABLED) {
            benchmark = std::make_unique<insituann::SearchBenchmark>(make_benchmark_arg(&ctx.arg));
            ctx.benchmark = benchmark.get();
            benchmark->addField("search_impl", ivfpq_search_impl_name(arg));
            benchmark->addField("pq_M", (double)arg->pq_M);
            benchmark->addField("pq_K", (double)arg->pq_K);
            benchmark->addField("pq_rerank_n", (double)arg->pq_rerank_n);
            benchmark->startTotal();
        }
        ivfpq_select_pipeline(&ctx);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (benchmark) {
            benchmark->stopTotal();
            if (arg->benchmark_mode == IVF_SEARCH_BENCHMARK_FULL) {
                const auto recall_t0 = std::chrono::high_resolution_clock::now();
                benchmark->computeRecallFromResults(
                    arg->h_topk_index_out,
                    arg->h_topk_dist_out,
                    arg->n_query,
                    arg->k);
                const auto recall_t1 = std::chrono::high_resolution_clock::now();
                benchmark->addField(
                    "recall_eval_ms",
                    std::chrono::duration<double, std::milli>(recall_t1 - recall_t0).count());
            }
            benchmark->writeResult(benchmark_result);
        } else if (benchmark_result) {
            *benchmark_result = IVFSearchBenchmarkResult{};
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "[ivfpq_search][exception] what=%s n_query=%d dim=%d nlist=%d nprobe=%d topk=%d\n",
                     e.what(),
                     arg ? arg->n_query : -1,
                     arg ? arg->n_dim : -1,
                     arg ? arg->n_total_cluster : -1,
                     arg ? arg->n_probes : -1,
                     arg ? arg->k : -1);
        ivfpq_search_ctx_release(&ctx);
        throw;
    }

    ivfpq_search_ctx_release(&ctx);
}
