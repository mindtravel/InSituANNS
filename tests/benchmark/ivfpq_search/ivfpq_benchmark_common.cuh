#ifndef INSITUANN_TESTS_BENCHMARK_IVFPQ_BENCHMARK_COMMON_CUH
#define INSITUANN_TESTS_BENCHMARK_IVFPQ_BENCHMARK_COMMON_CUH

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cuda/utils/pch.h"
#include "cuda/dataset/common/binary_format.h"
#include "cuda/dataset/common/dataset_defaults.h"
#include "cuda/dataset/common/dataset_spec.h"
#include "cuda/dataset/common/cluster_cache.h"
#include "cuda/dataset/assignment_materializer.cuh"
#include "cuda/dataset/dataset.cuh"
#include "cuda/dataset/dataset_pq.cuh"
#include "cuda/dataset/deep/deep_dataset.h"
#include "cuda/dataset/sift/sift_dataset.h"
#include "cuda/dataset/text/text_dataset.h"
#include "cuda/search/ivfflat/ivfflat_search_ctx.h"
#include "cuda/search/ivfpq/stage/ivfpq_pq_storage.h"
#include "cuda/search/ivfpq/ivfpq_search.cuh"
#include "cuda/search/ivfpq/stage/residual_pq_gpu_combos.h"
#include "cuda/benchmark/search_benchmark.h"
#include "tests/cpu_utils/cpu_search.h"
#include "tests/benchmark/ivfpq_search/ivfpq_benchmark_common.h"
#include "common/params_macros.cuh"
#include "../common/benchmark_kmeans_common.cuh"
#include "common/test_utils.cuh"
#include "cpu/cpu_utils.h"

namespace insituann::bench::ivfpq {

namespace detail {

using insituann::dataset::BinaryFormat;
using insituann::dataset::ClusterDatasetPQArtifacts;
using insituann::dataset::DatasetDefaults;
using insituann::dataset::DatasetFamily;
using insituann::dataset::DatasetSpec;
using insituann::dataset::DEEPDataset;
using insituann::dataset::SIFTDataset;
using insituann::dataset::TEXTDataset;
namespace ivfpq_bench = insituann::tests::ivfpq_benchmark;

struct PqBenchmarkConfig {
    DatasetFamily family = DatasetFamily::SIFT;
    std::string dataset_lower = "sift";
    std::string size_label = "10M";
    std::string base_path;
    std::string query_path;
    size_t n_vectors = 1000000;
    int dim = 128;
    int n_clusters = 32768;
    int n_query = 2000;
    int query_batch_size = 0;
    int n_probes = 128;
    int topk = 10;
    int pq_m = 16;
    int pq_k = 256;
    int pq_use_float_rerank = 0;
    insituann::bench::kmeans_common::BenchmarkKMeansConfig kmeans;
    bool has_u8 = true;
    bool run_cpu_compare = false;
};

struct PqQueryBuffers {
    float* query_fp32 = nullptr;
    uint8_t* query_u8 = nullptr;
    size_t query_n = 0;
};

#include "tests/benchmark/ivfpq_search/ivfpq_dataset_prepare.cuh"

inline bool has_duplicate_results(const idx_t* topk, int n_query, int topk_count) {
    for (int q = 0; q < n_query; ++q) {
        std::set<idx_t> seen;
        for (int i = 0; i < topk_count; ++i) {
            if (!seen.insert(topk[(size_t)q * topk_count + i]).second) return true;
        }
    }
    return false;
}

inline double compare_with_cpu_baseline(
    const PqBenchmarkConfig& cfg,
    int actual_n_query,
    const float* h_query,
    const ClusterDataset& dataset,
    const idx_t* topk_idx,
    double* cpu_ms_out)
{
    idx_t** cpu_idx = malloc_vector_list<idx_t>(actual_n_query, cfg.topk);
    float** cpu_dist = malloc_vector_list<float>(actual_n_query, cfg.topk);
    idx_t** cpu_coarse_idx = malloc_vector_list<idx_t>(actual_n_query, cfg.n_probes);
    float** cpu_coarse_dist = malloc_vector_list<float>(actual_n_query, cfg.n_probes);

    double cpu_ms = 0.0;
    MEASURE_MS_AND_SAVE("CPU:", cpu_ms,
        cpu_ivfflat_search(actual_n_query, cfg.dim, cfg.n_clusters, cfg.n_probes, cfg.topk,
                       h_query, dataset.reordered_data, dataset.centroids,
                       dataset.cluster_info, L2_DISTANCE,
                       cpu_idx, cpu_dist, cpu_coarse_idx, cpu_coarse_dist,
                       dataset.reordered_indices);
    );

    int mismatch = 0;
    for (int q = 0; q < actual_n_query; ++q) {
        std::set<idx_t> cpu_set;
        for (int i = 0; i < cfg.topk; ++i) cpu_set.insert(cpu_idx[q][i]);
        for (int i = 0; i < cfg.topk; ++i) {
            if (!cpu_set.count(topk_idx[(size_t)q * cfg.topk + i])) ++mismatch;
        }
    }

    free_vector_list((void**)cpu_idx);
    free_vector_list((void**)cpu_dist);
    free_vector_list((void**)cpu_coarse_idx);
    free_vector_list((void**)cpu_coarse_dist);

    if (cpu_ms_out) *cpu_ms_out = cpu_ms;
    return 1.0 - (double)mismatch / (double)(actual_n_query * cfg.topk);
}

}  // namespace detail

inline int run_benchmark(int argc, char** argv) {
    using namespace detail;

    cudaSetDevice(0);
    (void)cudaGetLastError();

    PqBenchmarkConfig cfg = parse_args(argc, argv);
    const DatasetSpec dataset_spec = insituann::dataset::make_dataset_spec(
        cfg.family, cfg.size_label, cfg.dim, L2_DISTANCE);
    const std::string dataset_key = insituann::dataset::dataset_key_name(dataset_spec);
    const std::string benchmark_name = insituann::dataset::benchmark_dataset_name(dataset_spec);
    const std::string csv_path = metrics_csv_path(cfg);
    SearchBenchmark::resetCsv(csv_path);

    PqQueryBuffers buffers = load_query_buffers(cfg);
    const int actual_n_query = (int)std::min((size_t)cfg.n_query, buffers.query_n);
    const auto base_info = read_base_file_info(cfg);
    const size_t n_total_vectors = base_info.n;
    cfg.n_vectors = n_total_vectors;
    if (base_info.dim != cfg.dim) {
        free_query_buffers(cfg, buffers);
        throw std::runtime_error("IVFPQ base dim mismatch");
    }

    ClusterDataset dataset;
    ClusterDatasetPQArtifacts pq_artifacts;
    const double build_pq_ms = prepare_pq_search_dataset_and_artifacts(
        cfg,
        dataset_spec,
        dataset_key,
        n_total_vectors,
        dataset,
        pq_artifacts);

    const bool sweep_rpq = ivfpq_bench::env_flag_enabled("INSITUANN_RPQ_SWEEP");
    const std::vector<std::string> rpq_combo_names = sweep_rpq
        ? ivfpq_bench::parse_string_list_env("INSITUANN_RPQ_COMBO_LIST", {"auto"})
        : std::vector<std::string>{
              insituann::search::resolve_residual_pq_gpu_combo_name(nullptr, benchmark_name.c_str())};
    const std::vector<int> nprobe_values =
        ivfpq_bench::parse_int_list_env("INSITUANN_NPROBE_LIST", {16, 32, 64, 128, 256, 512});
    const bool single_batch = cfg.query_batch_size > 0;
    const std::vector<int> batch_size_values = (single_batch && !sweep_rpq)
        ? std::vector<int>{std::max(1, cfg.query_batch_size)}
        : ivfpq_bench::parse_int_list_env("INSITUANN_BATCH_SIZE_LIST", {8, 256, 1024});

    auto run_one_nprobe = [&](const char* method_name, const char* combo_name, bool pipeline_overlap, int n_probes, bool warmup_only = false) {
        constexpr int kSearchRepeatsPerPoint = 3;
        cfg.n_probes = std::min(n_probes, cfg.n_clusters);
        {
            std::ostringstream os;
            os << (warmup_only ? "warmup_begin" : "search_begin")
               << " dataset=" << cfg.dataset_lower
               << " method=" << method_name
               << " rpq_combo=" << combo_name
               << " pipeline=" << (pipeline_overlap ? "overlap" : "serial")
               << " nprobe=" << cfg.n_probes
               << " batch_size=" << cfg.query_batch_size
               << " nquery=" << actual_n_query;
            ivfpq_bench::phase_log("ivfpq_search", os.str());
        }

        const char* resolved_combo_name =
            insituann::search::resolve_residual_pq_gpu_combo_name(combo_name, benchmark_name.c_str());
        const insituann::search::ResidualPQGpuCombo* combo =
            insituann::search::resolve_residual_pq_gpu_combo_ptr_or_throw(
                resolved_combo_name, benchmark_name.c_str());
        const std::string gpu_code_layout =
            insituann::search::residual_pq_gpu_code_layout_name(*combo);
        const std::string search_impl =
            std::string("ivfpq_") +
            ivfpq_bench::pq_lut_backend_name() +
            "_" +
            method_name +
            "_" +
            resolved_combo_name +
            "_" +
            gpu_code_layout +
            "_cpu_exact_rerank";

        IVFSearchBenchmarkResult best_search_benchmark{};
        double best_cpu_ms = 0.0;
        double best_match_rate = -1.0;
        bool best_has_duplicates = true;
        double best_qps = -1.0;
        bool have_best = false;

        const int repeats = warmup_only ? 1 : kSearchRepeatsPerPoint;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            if (!warmup_only) {
                std::cout << "[insituann:ivfpq_search:repeat]"
                          << " repeat=" << (repeat + 1) << "/" << kSearchRepeatsPerPoint
                          << " dataset=" << cfg.dataset_lower
                          << " method=" << method_name
                          << " rpq_combo=" << resolved_combo_name
                          << " pipeline=" << (pipeline_overlap ? "overlap" : "serial")
                          << " batch_size=" << cfg.query_batch_size
                          << " nprobe=" << cfg.n_probes
                          << std::endl;
            }

            std::vector<idx_t> h_topk_idx((size_t)actual_n_query * cfg.topk, (idx_t)-1);
            std::vector<float> h_topk_dist(
                (size_t)actual_n_query * cfg.topk,
                std::numeric_limits<float>::max());

            IVFPQSearchArg pq_arg = {};
            pq_arg.h_queries_fp32 = buffers.query_fp32;
            pq_arg.h_queries_u8 = buffers.query_u8;
            pq_arg.h_cluster_sizes = dataset.cluster_info.counts;
            pq_arg.h_cluster_vectors_fp32 = dataset.reordered_data;
            pq_arg.h_cluster_vectors_u8 = dataset.get_row_major_u8();
            pq_arg.h_cluster_centers = dataset.centroids;
            pq_arg.h_reordered_indices = dataset.reordered_indices;
            pq_arg.h_cluster_norm_in = dataset.vector_l2_norm;
            pq_arg.h_pq_codes = pq_artifacts.pq_codes.data();
            pq_arg.h_pq_storage = nullptr;
            pq_arg.h_pq_codebook = pq_artifacts.pq_codebook.data();
            pq_arg.n_query = actual_n_query;
            pq_arg.n_dim = cfg.dim;
            pq_arg.n_total_cluster = cfg.n_clusters;
            pq_arg.n_total_vectors = (int)n_total_vectors;
            pq_arg.n_probes = cfg.n_probes;
            pq_arg.k = cfg.topk;
            pq_arg.query_batch_size = cfg.query_batch_size;
            pq_arg.distance_mode = (int)L2_DISTANCE;
            pq_arg.fp16_coarse = false;
            pq_arg.pq_M = pq_artifacts.pq_m;
            pq_arg.pq_K = pq_artifacts.pq_k;
            pq_arg.pq_rerank_n = std::max(200, cfg.topk * 4);
            pq_arg.pq_use_float_rerank = cfg.pq_use_float_rerank;
            pq_arg.rpq_gpu_combo_name = resolved_combo_name;
            pq_arg.cpu_batch_pipeline_overlap = pipeline_overlap;
            pq_arg.h_topk_index_out = h_topk_idx.data();
            pq_arg.h_topk_dist_out = h_topk_dist.data();
            pq_arg.h_coarse_cluster_ids_out = nullptr;
            pq_arg.dataset_name = benchmark_name.c_str();
            pq_arg.benchmark_mode = warmup_only
                ? IVF_SEARCH_BENCHMARK_TIME_ONLY
                : IVF_SEARCH_BENCHMARK_FULL;
            pq_arg.recall_method = insituann::SearchBenchmark::recallMethodFromEnv();

            IVFSearchBenchmarkResult search_benchmark;
            ivfpq_bench::phase_log("ivfpq_search", warmup_only ? "ivfpq_search_call_warmup" : "ivfpq_search_call");
            ivfpq_search(&pq_arg, &search_benchmark);
            ivfpq_bench::phase_log("ivfpq_search", warmup_only ? "ivfpq_search_done_warmup" : "ivfpq_search_done");

            if (warmup_only) return;

            double cpu_ms = 0.0;
            double match_rate = -1.0;
            const bool skip_cpu_baseline = ivfpq_bench::env_flag_enabled("INSITUANN_SKIP_CPU_BASELINE");
            if (cfg.run_cpu_compare && !skip_cpu_baseline) {
                match_rate = compare_with_cpu_baseline(
                    cfg,
                    actual_n_query,
                    buffers.query_fp32,
                    dataset,
                    h_topk_idx.data(),
                    &cpu_ms);
            }

            const bool has_duplicates = has_duplicate_results(h_topk_idx.data(), actual_n_query, cfg.topk);
            double search_ms = ivfpq_bench::numeric_field_or_zero(search_benchmark, "ivfpq_avg_batch_ms");
            if (search_ms <= 0.0) {
                search_ms = ivfpq_bench::numeric_field_or_zero(search_benchmark, "ivfpq_batch_total_ms");
            }
            if (search_ms <= 0.0) {
                search_ms = search_benchmark.avg_batch_time_ms;
            }
            const double qps = search_ms > 0.0
                ? (1000.0 * (double)cfg.query_batch_size / search_ms)
                : -1.0;
            if (!have_best || qps > best_qps) {
                have_best = true;
                best_qps = qps;
                best_search_benchmark = search_benchmark;
                best_cpu_ms = cpu_ms;
                best_match_rate = match_rate;
                best_has_duplicates = has_duplicates;
            }
        }

        if (!have_best) return;
        ivfpq_bench::append_pq_csv_row(
            csv_path,
            cfg,
            actual_n_query,
            build_pq_ms,
            best_has_duplicates,
            search_impl,
            best_search_benchmark,
            cfg.run_cpu_compare ? ivfpq_bench::CsvMode::CpuCompare : ivfpq_bench::CsvMode::SiftGpuOnly,
            best_cpu_ms,
            best_match_rate);
        ivfpq_bench::phase_log("ivfpq_search", "csv_row_written");
    };

    bool did_warmup = false;
    for (const std::string& method_name : rpq_combo_names) {
        const bool pipeline_overlap = (method_name == "overlap");
        const char* combo_request_name = pipeline_overlap ? "auto" : method_name.c_str();
        const insituann::search::ResidualPQGpuCombo* combo =
            insituann::search::resolve_residual_pq_gpu_combo_ptr_or_throw(
                combo_request_name, benchmark_name.c_str());
        const insituann::search::ResidualPQGpuSearchSpec spec =
            insituann::search::make_residual_pq_gpu_spec_from_combo(
                *combo, cfg.topk, pq_artifacts.pq_m, pq_artifacts.pq_k);
        std::cout << "[insituann:ivfpq_search:sweep]"
                  << " dataset=" << cfg.dataset_lower
                  << " method=" << method_name
                  << " rpq_combo=" << combo->name
                  << " pipeline=" << (pipeline_overlap ? "overlap" : "serial")
                  << " rpq_thread_k=" << spec.thread_k
                  << " rpq_local_k=" << spec.local_k
                  << " rpq_global_k=" << spec.global_k
                  << " rpq_impl=" << combo->name
                  << std::endl;
        for (int batch_size : batch_size_values) {
            cfg.query_batch_size = std::min(batch_size, cfg.n_query);
            if (!did_warmup && !nprobe_values.empty()) {
                for (int warmup_nprobe : nprobe_values) {
                    if (!sweep_rpq || ivfpq_bench::rpq_sweep_combo_valid(warmup_nprobe, spec)) {
                        run_one_nprobe(method_name.c_str(), combo->name, pipeline_overlap, warmup_nprobe, true);
                        did_warmup = true;
                        break;
                    }
                }
            }
            for (int n_probes : nprobe_values) {
                if (sweep_rpq && !ivfpq_bench::rpq_sweep_combo_valid(n_probes, spec)) {
                    std::cout << "[insituann:ivfpq_search:sweep]"
                              << " status=skipped"
                              << " reason=invalid_rpq_k"
                              << " dataset=" << cfg.dataset_lower
                              << " method=" << method_name
                              << " rpq_combo=" << combo->name
                              << " pipeline=" << (pipeline_overlap ? "overlap" : "serial")
                              << " nprobe=" << n_probes
                              << " batch_size=" << cfg.query_batch_size
                              << std::endl;
                    continue;
                }
                run_one_nprobe(method_name.c_str(), combo->name, pipeline_overlap, n_probes);
            }
        }
    }

    dataset.release();
    free_query_buffers(cfg, buffers);

    cudaDeviceSynchronize();
    (void)cudaGetLastError();

    COUT_ENDL("CSV exported: ", csv_path);
    return 0;
}

}  // namespace insituann::bench::ivfpq

#endif  // INSITUANN_TESTS_BENCHMARK_IVFPQ_BENCHMARK_COMMON_CUH
