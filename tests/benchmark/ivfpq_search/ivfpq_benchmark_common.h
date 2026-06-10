#ifndef INSITUANN_TESTS_BENCHMARK_IVFPQ_BENCHMARK_COMMON_H
#define INSITUANN_TESTS_BENCHMARK_IVFPQ_BENCHMARK_COMMON_H

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda/search/ivfflat/ivfflat_search_ctx.h"
#include "cuda/search/ivfpq/stage/residual_pq_gpu_combos.h"
#include "cuda/benchmark/search_benchmark.h"

namespace insituann::tests::ivfpq_benchmark {

enum class CsvMode {
    SiftGpuOnly,
    CpuCompare,
};

inline double avg_stage_ms(const IVFSearchBenchmarkResult& benchmark, const std::string& name) {
    double total = 0.0;
    int count = 0;
    for (const auto& stage : benchmark.stage_timings) {
        if (stage.name == name) {
            total += stage.time_ms;
            ++count;
        }
    }
    return count > 0 ? total / (double)count : 0.0;
}

inline double numeric_field_or_zero(
    const IVFSearchBenchmarkResult& benchmark,
    const std::string& name)
{
    auto it = benchmark.numeric_fields.find(name);
    return it == benchmark.numeric_fields.end() ? 0.0 : it->second;
}

inline int pq_lut_tile_for_csv() {
    int tile = 1;
    if (const char* env = std::getenv("INSITUANN_PQ_LUT_TILE")) {
        const int requested = std::atoi(env);
        if (requested > 0) tile = requested;
    }
    if (tile <= 1) return 1;
    if (tile >= 4) return 4;
    if (tile >= 2) return 2;
    return 1;
}

inline std::string pq_lut_backend_name() {
    const char* residual_gpu_env = std::getenv("INSITUANN_RESIDUAL_PQ_GPU");
    if (!residual_gpu_env || !*residual_gpu_env || std::string(residual_gpu_env) != "0") {
        return "residual_pq_gpu";
    }
    const char* env = std::getenv("INSITUANN_IVFPQ_GPU_LUT");
    if (env && *env && std::string(env) == "0") return "cpu_lut";
    return "gpu_lut";
}

inline std::vector<int> parse_int_list_env(
    const char* name,
    const std::vector<int>& fallback)
{
    const char* env = std::getenv(name);
    if (!env || !*env) return fallback;
    std::vector<int> values;
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        values.push_back(std::stoi(item));
    }
    return values.empty() ? fallback : values;
}

inline std::vector<std::string> parse_string_list_env(
    const char* name,
    const std::vector<std::string>& fallback)
{
    const char* env = std::getenv(name);
    if (!env || !*env) return fallback;
    std::vector<std::string> values;
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) values.push_back(item);
    }
    return values.empty() ? fallback : values;
}

inline bool env_flag_enabled(const char* name) {
    const char* env = std::getenv(name);
    return env && *env && std::strcmp(env, "0") != 0;
}

inline bool rpq_sweep_combo_valid(
    int nprobe,
    const insituann::search::ResidualPQGpuSearchSpec& spec)
{
    if (spec.thread_k *
            insituann::search::residual_pq_gpu_probe_block_threads(spec.local_k) <
        spec.local_k) {
        return false;
    }
    if (nprobe > 0 && nprobe * spec.local_k < spec.topk) {
        return false;
    }
    return true;
}

inline void phase_log(const char* tag, const std::string& msg) {
    if (!env_flag_enabled("INSITUANN_PHASE_LOG")) return;
    std::cerr << "[insituann:" << tag << ":phase] " << msg << std::endl;
}

template <typename Config>
inline void append_pq_csv_row(
    const std::string& path,
    const Config& cfg,
    int actual_n_query,
    double build_pq_ms,
    bool has_duplicates,
    const std::string& search_impl,
    const IVFSearchBenchmarkResult& benchmark,
    CsvMode mode,
    double cpu_ms = 0.0,
    double match_rate = -1.0)
{
    double search_ms = numeric_field_or_zero(benchmark, "ivfpq_avg_batch_ms");
    if (search_ms <= 0.0) {
        search_ms = numeric_field_or_zero(benchmark, "ivfpq_batch_total_ms");
    }
    if (search_ms <= 0.0) {
        search_ms = benchmark.avg_batch_time_ms;
    }
    const double qps = (search_ms > 0.0)
        ? (1000.0 * (double)cfg.query_batch_size / search_ms)
        : 0.0;

    std::vector<std::string> columns = {
        "search_impl",
        "pq_lut_backend",
        "rpq_code_layout",
        "rpq_combo_name",
        "rpq_code_layout_tile",
        "rpq_local_k",
        "rpq_thread_k",
        "rpq_global_k",
        "rpq_impl",
        "rpq_rerank_n",
        "pq_lut_tile",
        "pass_rate",
        "n_vectors",
        "dim",
        "n_clusters",
        "n_query",
        "batch_size",
        "n_probes",
        "topk",
        "build_pq_ms",
        "gpu_ms",
        "query_preprocess_ms",
        "coarse_search_ms",
        "probe_metadata_ms",
        "cpu_fine_ms",
        "pq_adc_lut_scan_ms",
        "pq_residual_ms",
        "pq_lut_build_ms",
        "pq_lut_d2h_ms",
        "pq_adc_lookup_ms",
        "pq_heap_push_ms",
        "pq_rerank_ms",
        "pq_workspace_alloc_ms",
        "rpq_gpu_search_ms",
        "rpq_gpu_wall_ms",
        "rpq_probe_topk_ms",
        "rpq_lut_build_ms",
        "rpq_adc_scan_ms",
        "rpq_global_reduce_ms",
        "rpq_desc_ms",
        "rpq_group_merge_ms",
        "rpq_final_merge_ms",
        "rpq_d2h_ids_ms",
        "rpq_cpu_rerank_ms",
        "rpq_cpu_rerank_sort_ms",
        "rpq_cpu_rerank_dist_heap_ms",
        "rpq_cpu_rerank_other_ms",
        "rpq_cpu_rerank_avg_valid_candidates",
        "rpq_cpu_rerank_avg_adjacent_gap",
        "rpq_cpu_rerank_max_adjacent_gap",
        "rpq_cpu_rerank_threads",
    };
    if (mode == CsvMode::SiftGpuOnly) {
        columns.insert(columns.end(),
                       {
                           "rpq_cpu_rerank_pinned",
                           "rpq_cpu_rerank_persistent",
                           "rpq_candidate_invalid",
                           "rpq_candidate_duplicates",
                           "rpq_candidate_in_probe_range",
                           "rpq_candidate_avg_adjacent_gap",
                           "rpq_candidate_max_adjacent_gap",
                           "rpq_candidate_avg_probe_span",
                           "rpq_candidate_max_probe_span",
                       });
    }
    columns.insert(columns.end(),
                   {
                       "pq_fine_total_ms",
                       "pq_fine_overhead_ms",
                       "pq_map_ids_ms",
                       "ivfpq_pipeline",
                       "ivfpq_chunk_gpu_ms",
                       "ivfpq_rerank_total_ms",
                       "ivfpq_map_ids_total_ms",
                       "ivfpq_avg_batch_ms",
                       "pq_scanned_codes",
                       "pq_adc_lookups",
                       "pq_heap_pushes",
                       "pq_adc_codes_per_ms",
                       "recall_eval_ms",
                       "ivfpq_batch_total_ms",
                       "ivfpq_coarse_query_preprocess_ms",
                       "ivfpq_coarse_init_topk_ms",
                       "ivfpq_coarse_tile_fill_ms",
                       "ivfpq_coarse_gemm_ms",
                       "ivfpq_coarse_topk_ms",
                       "ivfpq_coarse_merge_ms",
                       "ivfpq_coarse_d2h_topnprobe_ms",
                       "qps",
                       "recall",
                       "recall_at_1",
                       "recall_at_5",
                   });
    if (mode == CsvMode::CpuCompare) {
        columns.insert(columns.end(), {"cpu_gpu_match", "duplicates", "cpu_ms", "pq_search_ms", "pq_ms", "speedup"});
    } else {
        columns.insert(columns.end(), {"duplicates", "pq_search_ms", "pq_ms"});
    }

    std::unordered_map<std::string, std::string> string_row;
    string_row["search_impl"] = search_impl;
    string_row["pq_lut_backend"] = pq_lut_backend_name();
    auto layout_it = benchmark.string_fields.find("rpq_code_layout");
    string_row["rpq_code_layout"] =
        (layout_it != benchmark.string_fields.end()) ? layout_it->second : "none";
    auto combo_it = benchmark.string_fields.find("rpq_combo_name");
    string_row["rpq_combo_name"] =
        (combo_it != benchmark.string_fields.end()) ? combo_it->second : "none";
    auto impl_it = benchmark.string_fields.find("rpq_impl");
    string_row["rpq_impl"] =
        (impl_it != benchmark.string_fields.end()) ? impl_it->second : "none";
    auto pipeline_it = benchmark.string_fields.find("ivfpq_pipeline");
    string_row["ivfpq_pipeline"] =
        (pipeline_it != benchmark.string_fields.end()) ? pipeline_it->second : "";

    std::unordered_map<std::string, double> row;
    row["rpq_local_k"] = numeric_field_or_zero(benchmark, "rpq_local_k");
    row["rpq_thread_k"] = numeric_field_or_zero(benchmark, "rpq_thread_k");
    row["rpq_code_layout_tile"] = numeric_field_or_zero(benchmark, "rpq_code_layout_tile");
    row["rpq_global_k"] = numeric_field_or_zero(benchmark, "rpq_global_k");
    row["rpq_rerank_n"] = numeric_field_or_zero(benchmark, "rpq_rerank_n");
    row["pq_lut_tile"] = (double)pq_lut_tile_for_csv();
    row["pass_rate"] = has_duplicates ? 0.0 : 1.0;
    row["n_vectors"] = (double)cfg.n_vectors;
    row["dim"] = (double)cfg.dim;
    row["n_clusters"] = (double)cfg.n_clusters;
    row["n_query"] = (double)actual_n_query;
    row["batch_size"] = (double)cfg.query_batch_size;
    row["n_probes"] = (double)cfg.n_probes;
    row["topk"] = (double)cfg.topk;
    row["build_pq_ms"] = build_pq_ms;
    row["gpu_ms"] = search_ms;
    row["query_preprocess_ms"] = benchmark.query_preprocess_ms;
    row["coarse_search_ms"] = benchmark.coarse_search_ms;
    row["probe_metadata_ms"] = benchmark.probe_metadata_ms;
    row["cpu_fine_ms"] = benchmark.cpu_fine_ms;
    row["pq_adc_lut_scan_ms"] = avg_stage_ms(benchmark, "pq_adc_lut_scan");
    row["pq_residual_ms"] = avg_stage_ms(benchmark, "pq_residual");
    row["pq_lut_build_ms"] = avg_stage_ms(benchmark, "pq_lut_build");
    row["pq_lut_d2h_ms"] = avg_stage_ms(benchmark, "pq_lut_d2h");
    row["pq_adc_lookup_ms"] = avg_stage_ms(benchmark, "pq_adc_lookup");
    row["pq_heap_push_ms"] = avg_stage_ms(benchmark, "pq_heap_push");
    row["pq_rerank_ms"] = avg_stage_ms(benchmark, "pq_rerank");
    row["pq_workspace_alloc_ms"] = avg_stage_ms(benchmark, "pq_workspace_alloc");
    row["rpq_gpu_search_ms"] = numeric_field_or_zero(benchmark, "rpq_gpu_search_ms");
    row["rpq_gpu_wall_ms"] = numeric_field_or_zero(benchmark, "rpq_gpu_wall_ms");
    row["rpq_probe_topk_ms"] = numeric_field_or_zero(benchmark, "rpq_probe_topk_ms");
    row["rpq_lut_build_ms"] = numeric_field_or_zero(benchmark, "rpq_lut_build_ms");
    row["rpq_adc_scan_ms"] = numeric_field_or_zero(benchmark, "rpq_adc_scan_ms");
    row["rpq_global_reduce_ms"] = numeric_field_or_zero(benchmark, "rpq_global_reduce_ms");
    row["rpq_desc_ms"] = numeric_field_or_zero(benchmark, "rpq_desc_ms");
    row["rpq_group_merge_ms"] = numeric_field_or_zero(benchmark, "rpq_group_merge_ms");
    row["rpq_final_merge_ms"] = numeric_field_or_zero(benchmark, "rpq_final_merge_ms");
    row["rpq_d2h_ids_ms"] = numeric_field_or_zero(benchmark, "rpq_d2h_ids_ms");
    row["rpq_cpu_rerank_ms"] = numeric_field_or_zero(benchmark, "rpq_cpu_rerank_ms");
    row["rpq_cpu_rerank_sort_ms"] =
        numeric_field_or_zero(benchmark, "rpq_cpu_rerank_sort_ms");
    row["rpq_cpu_rerank_dist_heap_ms"] =
        numeric_field_or_zero(benchmark, "rpq_cpu_rerank_dist_heap_ms");
    row["rpq_cpu_rerank_other_ms"] =
        numeric_field_or_zero(benchmark, "rpq_cpu_rerank_other_ms");
    row["rpq_cpu_rerank_avg_valid_candidates"] =
        numeric_field_or_zero(benchmark, "rpq_cpu_rerank_avg_valid_candidates");
    row["rpq_cpu_rerank_avg_adjacent_gap"] =
        numeric_field_or_zero(benchmark, "rpq_cpu_rerank_avg_adjacent_gap");
    row["rpq_cpu_rerank_max_adjacent_gap"] =
        numeric_field_or_zero(benchmark, "rpq_cpu_rerank_max_adjacent_gap");
    row["rpq_cpu_rerank_threads"] =
        numeric_field_or_zero(benchmark, "rpq_cpu_rerank_threads");
    if (mode == CsvMode::SiftGpuOnly) {
        row["rpq_cpu_rerank_pinned"] =
            numeric_field_or_zero(benchmark, "rpq_cpu_rerank_pinned");
        row["rpq_cpu_rerank_persistent"] =
            numeric_field_or_zero(benchmark, "rpq_cpu_rerank_persistent");
        row["rpq_candidate_invalid"] =
            numeric_field_or_zero(benchmark, "rpq_candidate_invalid");
        row["rpq_candidate_duplicates"] =
            numeric_field_or_zero(benchmark, "rpq_candidate_duplicates");
        row["rpq_candidate_in_probe_range"] =
            numeric_field_or_zero(benchmark, "rpq_candidate_in_probe_range");
        row["rpq_candidate_avg_adjacent_gap"] =
            numeric_field_or_zero(benchmark, "rpq_candidate_avg_adjacent_gap");
        row["rpq_candidate_max_adjacent_gap"] =
            numeric_field_or_zero(benchmark, "rpq_candidate_max_adjacent_gap");
        row["rpq_candidate_avg_probe_span"] =
            numeric_field_or_zero(benchmark, "rpq_candidate_avg_probe_span");
        row["rpq_candidate_max_probe_span"] =
            numeric_field_or_zero(benchmark, "rpq_candidate_max_probe_span");
    }
    row["pq_fine_total_ms"] = numeric_field_or_zero(benchmark, "ivfpq_pq_fine_total_ms");
    row["pq_fine_overhead_ms"] =
        numeric_field_or_zero(benchmark, "ivfpq_pq_fine_overhead_ms");
    row["pq_map_ids_ms"] = numeric_field_or_zero(benchmark, "ivfpq_map_ids_total_ms");
    row["ivfpq_chunk_gpu_ms"] = numeric_field_or_zero(benchmark, "ivfpq_chunk_gpu_ms");
    row["ivfpq_rerank_total_ms"] = numeric_field_or_zero(benchmark, "ivfpq_rerank_total_ms");
    row["ivfpq_map_ids_total_ms"] = numeric_field_or_zero(benchmark, "ivfpq_map_ids_total_ms");
    row["ivfpq_avg_batch_ms"] = numeric_field_or_zero(benchmark, "ivfpq_avg_batch_ms");
    row["pq_scanned_codes"] = numeric_field_or_zero(benchmark, "pq_scanned_codes");
    row["pq_adc_lookups"] = numeric_field_or_zero(benchmark, "pq_adc_lookups");
    row["pq_heap_pushes"] = numeric_field_or_zero(benchmark, "pq_heap_pushes");
    row["pq_adc_codes_per_ms"] = numeric_field_or_zero(benchmark, "pq_adc_codes_per_ms");
    row["recall_eval_ms"] = numeric_field_or_zero(benchmark, "recall_eval_ms");
    row["ivfpq_batch_total_ms"] = numeric_field_or_zero(benchmark, "ivfpq_batch_total_ms");
    row["ivfpq_coarse_query_preprocess_ms"] =
        avg_stage_ms(benchmark, "ivfpq_coarse_query_preprocess");
    row["ivfpq_coarse_init_topk_ms"] = avg_stage_ms(benchmark, "ivfpq_coarse_init_topk");
    row["ivfpq_coarse_tile_fill_ms"] = avg_stage_ms(benchmark, "ivfpq_coarse_tile_fill");
    row["ivfpq_coarse_gemm_ms"] = avg_stage_ms(benchmark, "ivfpq_coarse_gemm");
    row["ivfpq_coarse_topk_ms"] = avg_stage_ms(benchmark, "ivfpq_coarse_topk");
    row["ivfpq_coarse_merge_ms"] = avg_stage_ms(benchmark, "ivfpq_coarse_merge");
    row["ivfpq_coarse_d2h_topnprobe_ms"] =
        avg_stage_ms(benchmark, "ivfpq_coarse_d2h_topnprobe");
    row["qps"] = qps;
    row["recall"] = benchmark.recall_at_10;
    row["recall_at_1"] = benchmark.recall_at_1;
    row["recall_at_5"] = benchmark.recall_at_5;
    row["duplicates"] = has_duplicates ? 1.0 : 0.0;
    row["pq_search_ms"] = search_ms;
    row["pq_ms"] = search_ms;
    if (mode == CsvMode::CpuCompare) {
        row["cpu_gpu_match"] = match_rate;
        row["cpu_ms"] = cpu_ms;
        row["speedup"] = (search_ms > 1e-6) ? cpu_ms / search_ms : 0.0;
    }

    SearchBenchmark::appendCsvRow(path, columns, row, string_row);
}

}  // namespace insituann::tests::ivfpq_benchmark

#endif
