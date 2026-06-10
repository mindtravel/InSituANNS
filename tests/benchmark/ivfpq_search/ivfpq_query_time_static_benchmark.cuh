#ifndef INSITUANN_TESTS_BENCHMARK_IVFPQ_QUERY_TIME_STATIC_BENCHMARK_CUH
#define INSITUANN_TESTS_BENCHMARK_IVFPQ_QUERY_TIME_STATIC_BENCHMARK_CUH

#include "ivfpq_benchmark_common.cuh"

#include <chrono>
#include <unordered_map>

namespace insituann::bench::ivfpq {

namespace query_time_static {

inline int env_int_or_default(const char* name, int fallback) {
    const char* env = std::getenv(name);
    if (!env || !*env) return fallback;
    return std::max(0, std::atoi(env));
}

inline std::vector<long long> parse_i64_list_env(
    const char* name,
    const std::vector<long long>& fallback)
{
    const char* env = std::getenv(name);
    if (!env || !*env) return fallback;
    std::vector<long long> values;
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        values.push_back(std::stoll(item));
    }
    return values.empty() ? fallback : values;
}

inline std::string metrics_csv_path(const detail::PqBenchmarkConfig& cfg) {
    const char* env = std::getenv("INSITUANN_IVFPQ_QUERY_TIME_STATIC_CSV");
    if (env && env[0] != '\0') return env;
    return "ivfpq_query_time_static_" + cfg.dataset_lower + "_" + cfg.size_label + "_metrics.csv";
}

inline double elapsed_ms(std::chrono::high_resolution_clock::time_point start) {
    const auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

inline double search_ms_from_result(const IVFSearchBenchmarkResult& benchmark) {
    double search_ms = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "ivfpq_avg_batch_ms");
    if (search_ms <= 0.0) {
        search_ms = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
            benchmark, "ivfpq_batch_total_ms");
    }
    if (search_ms <= 0.0) search_ms = benchmark.avg_batch_time_ms;
    return search_ms;
}

inline long long count_query_copy_delta_hits(
    const std::vector<idx_t>& topk_idx,
    int n_query,
    int topk,
    size_t base_n,
    long long active_delta_n)
{
    long long hits = 0;
    const int target_queries = (int)std::min<long long>(n_query, active_delta_n);
    for (int q = 0; q < target_queries; ++q) {
        const idx_t expected = (idx_t)(base_n + (size_t)q);
        for (int k = 0; k < topk; ++k) {
            if (topk_idx[(size_t)q * topk + k] == expected) {
                ++hits;
                break;
            }
        }
    }
    return hits;
}

inline void append_csv_row(
    const std::string& path,
    const detail::PqBenchmarkConfig& cfg,
    const IVFSearchBenchmarkResult& benchmark,
    const std::string& search_impl,
    size_t n_total_vectors,
    int actual_n_query,
    double build_pq_ms,
    double wall_ms,
    int target_delta_n,
    long long active_delta_n,
    int update_step,
    int query_round,
    int repeat,
    long long delta_target_queries,
    long long delta_visible_hits)
{
    const double search_ms = search_ms_from_result(benchmark);
    const double qps = search_ms > 0.0
        ? (1000.0 * (double)cfg.query_batch_size / search_ms)
        : 0.0;
    const double insert_ratio = n_total_vectors > 0
        ? (double)active_delta_n / (double)n_total_vectors
        : 0.0;
    const double delta_visible_recall = delta_target_queries > 0
        ? (double)delta_visible_hits / (double)delta_target_queries
        : -1.0;

    const std::vector<std::string> columns = {
        "system",
        "search_impl",
        "rpq_combo_name",
        "dataset",
        "n_vectors",
        "dim",
        "n_clusters",
        "n_query",
        "batch_size",
        "n_probes",
        "topk",
        "target_delta_n",
        "active_delta_n",
        "insert_ratio",
        "update_step",
        "query_round",
        "repeat",
        "static_index",
        "build_pq_ms",
        "wall_ms",
        "avg_batch_ms",
        "qps",
        "static_recall1",
        "static_recall5",
        "static_recall10",
        "delta_target_queries",
        "delta_visible_hits",
        "delta_visible_recall",
        "query_preprocess_ms",
        "coarse_search_ms",
        "probe_metadata_ms",
        "pq_fine_ms",
        "rpq_gpu_search_ms",
        "rpq_adc_scan_ms",
        "rpq_cpu_rerank_ms",
    };

    std::unordered_map<std::string, std::string> string_row;
    string_row["system"] = "ivfpq_query_time_static";
    string_row["search_impl"] = search_impl;
    auto combo_it = benchmark.string_fields.find("rpq_combo_name");
    string_row["rpq_combo_name"] =
        (combo_it != benchmark.string_fields.end()) ? combo_it->second : "none";
    string_row["dataset"] = cfg.dataset_lower + cfg.size_label;

    std::unordered_map<std::string, double> row;
    row["n_vectors"] = (double)n_total_vectors;
    row["dim"] = (double)cfg.dim;
    row["n_clusters"] = (double)cfg.n_clusters;
    row["n_query"] = (double)actual_n_query;
    row["batch_size"] = (double)cfg.query_batch_size;
    row["n_probes"] = (double)cfg.n_probes;
    row["topk"] = (double)cfg.topk;
    row["target_delta_n"] = (double)target_delta_n;
    row["active_delta_n"] = (double)active_delta_n;
    row["insert_ratio"] = insert_ratio;
    row["update_step"] = (double)update_step;
    row["query_round"] = (double)query_round;
    row["repeat"] = (double)repeat;
    row["static_index"] = 1.0;
    row["build_pq_ms"] = build_pq_ms;
    row["wall_ms"] = wall_ms;
    row["avg_batch_ms"] = search_ms;
    row["qps"] = qps;
    row["static_recall1"] = benchmark.recall_at_1;
    row["static_recall5"] = benchmark.recall_at_5;
    row["static_recall10"] = benchmark.recall_at_10;
    row["delta_target_queries"] = (double)delta_target_queries;
    row["delta_visible_hits"] = (double)delta_visible_hits;
    row["delta_visible_recall"] = delta_visible_recall;
    row["query_preprocess_ms"] = benchmark.query_preprocess_ms;
    row["coarse_search_ms"] = benchmark.coarse_search_ms;
    row["probe_metadata_ms"] = benchmark.probe_metadata_ms;
    row["pq_fine_ms"] = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "ivfpq_pq_fine_total_ms");
    row["rpq_gpu_search_ms"] = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "rpq_gpu_search_ms");
    row["rpq_adc_scan_ms"] = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "rpq_adc_scan_ms");
    row["rpq_cpu_rerank_ms"] = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "rpq_cpu_rerank_ms");

    SearchBenchmark::appendCsvRow(path, columns, row, string_row);
}

}  // namespace query_time_static

inline int run_query_time_static_benchmark(int argc, char** argv) {
    using namespace detail;
    namespace qts = query_time_static;

    cudaSetDevice(0);
    (void)cudaGetLastError();

    PqBenchmarkConfig cfg = parse_args(argc, argv);
    const DatasetSpec dataset_spec = insituann::dataset::make_dataset_spec(
        cfg.family, cfg.size_label, cfg.dim, L2_DISTANCE);
    const std::string dataset_key = insituann::dataset::dataset_key_name(dataset_spec);
    const std::string benchmark_name = insituann::dataset::benchmark_dataset_name(dataset_spec);
    const std::string csv_path = qts::metrics_csv_path(cfg);
    SearchBenchmark::resetCsv(csv_path);

    PqQueryBuffers buffers = load_query_buffers(cfg);
    const int actual_n_query = (int)std::min((size_t)cfg.n_query, buffers.query_n);
    const auto base_info = read_base_file_info(cfg);
    const size_t n_total_vectors = base_info.n;
    cfg.n_vectors = n_total_vectors;
    if (base_info.dim != cfg.dim) {
        free_query_buffers(cfg, buffers);
        throw std::runtime_error("IVFPQ query-time static base dim mismatch");
    }

    ClusterDataset dataset;
    ClusterDatasetPQArtifacts pq_artifacts;
    const double build_pq_ms = prepare_pq_search_dataset_and_artifacts(
        cfg, dataset_spec, dataset_key, n_total_vectors, dataset, pq_artifacts);

    const std::vector<int> nprobe_values =
        insituann::tests::ivfpq_benchmark::parse_int_list_env("INSITUANN_NPROBE_LIST", {160});
    const std::vector<int> batch_size_values =
        insituann::tests::ivfpq_benchmark::parse_int_list_env("INSITUANN_BATCH_SIZE_LIST", {8, 2048});
    const int update_steps =
        std::max(1, qts::env_int_or_default("INSITUANN_UPDATE_STEPS", 4));
    const int query_rounds =
        std::max(1, qts::env_int_or_default("INSITUANN_QUERY_ROUNDS", 1));
    const int repeats =
        std::max(1, qts::env_int_or_default("INSITUANN_REPEATS", 1));
    const std::vector<long long> target_delta_values =
        qts::parse_i64_list_env(
            "INSITUANN_DELTA_N_LIST",
            {0, std::max<long long>(1, (long long)n_total_vectors / 10)});

    const char* resolved_combo_name =
        insituann::search::resolve_residual_pq_gpu_combo_name(nullptr, benchmark_name.c_str());
    const insituann::search::ResidualPQGpuCombo* combo =
        insituann::search::resolve_residual_pq_gpu_combo_ptr_or_throw(
            resolved_combo_name, benchmark_name.c_str());
    const std::string gpu_code_layout =
        insituann::search::residual_pq_gpu_code_layout_name(*combo);
    const std::string search_impl =
        std::string("ivfpq_query_time_static_") +
        insituann::tests::ivfpq_benchmark::pq_lut_backend_name() + "_" +
        resolved_combo_name + "_" +
        gpu_code_layout + "_cpu_exact_rerank";

    std::cout << "[insituann:ivfpq_query_time_static:cfg]"
              << " dataset=" << cfg.dataset_lower
              << " size=" << cfg.size_label
              << " update_steps=" << update_steps
              << " query_rounds=" << query_rounds
              << " repeats=" << repeats
              << " combo=" << resolved_combo_name
              << std::endl;

    for (int batch_size : batch_size_values) {
        cfg.query_batch_size = std::min(batch_size, actual_n_query);
        for (int n_probes : nprobe_values) {
            cfg.n_probes = std::min(n_probes, cfg.n_clusters);
            for (long long target_delta : target_delta_values) {
                const int max_step = target_delta > 0 ? update_steps : 0;
                for (int step = 0; step <= max_step; ++step) {
                    const long long active_delta_n =
                        target_delta > 0
                            ? (target_delta * (long long)step) / (long long)update_steps
                            : 0;
                    for (int round = 0; round < query_rounds; ++round) {
                        for (int repeat = 0; repeat < repeats; ++repeat) {
                            std::vector<idx_t> h_topk_idx(
                                (size_t)actual_n_query * cfg.topk, (idx_t)-1);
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
                            pq_arg.cpu_batch_pipeline_overlap = false;
                            pq_arg.h_topk_index_out = h_topk_idx.data();
                            pq_arg.h_topk_dist_out = h_topk_dist.data();
                            pq_arg.h_coarse_cluster_ids_out = nullptr;
                            pq_arg.dataset_name = benchmark_name.c_str();
                            pq_arg.benchmark_mode = IVF_SEARCH_BENCHMARK_FULL;
                            pq_arg.recall_method = insituann::SearchBenchmark::recallMethodFromEnv();

                            IVFSearchBenchmarkResult search_benchmark;
                            const auto t0 = std::chrono::high_resolution_clock::now();
                            ivfpq_search(&pq_arg, &search_benchmark);
                            const double wall_ms = qts::elapsed_ms(t0);

                            const long long delta_target_queries =
                                std::min<long long>(actual_n_query, active_delta_n);
                            const long long delta_visible_hits =
                                qts::count_query_copy_delta_hits(
                                    h_topk_idx,
                                    actual_n_query,
                                    cfg.topk,
                                    n_total_vectors,
                                    active_delta_n);

                            qts::append_csv_row(
                                csv_path,
                                cfg,
                                search_benchmark,
                                search_impl,
                                n_total_vectors,
                                actual_n_query,
                                build_pq_ms,
                                wall_ms,
                                (int)std::min<long long>(
                                    target_delta,
                                    (long long)std::numeric_limits<int>::max()),
                                active_delta_n,
                                step,
                                round,
                                repeat,
                                delta_target_queries,
                                delta_visible_hits);

                            std::cout << "[insituann:ivfpq_query_time_static:row]"
                                      << " bs=" << cfg.query_batch_size
                                      << " nprobe=" << cfg.n_probes
                                      << " target_delta_n=" << target_delta
                                      << " active_delta_n=" << active_delta_n
                                      << " step=" << step
                                      << " round=" << round
                                      << " repeat=" << repeat
                                      << " delta_visible_recall="
                                      << (delta_target_queries > 0
                                              ? (double)delta_visible_hits / (double)delta_target_queries
                                              : -1.0)
                                      << std::endl;
                        }
                    }
                }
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

#endif  // INSITUANN_TESTS_BENCHMARK_IVFPQ_QUERY_TIME_STATIC_BENCHMARK_CUH
