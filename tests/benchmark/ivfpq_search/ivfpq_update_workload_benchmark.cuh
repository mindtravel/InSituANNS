#ifndef INSITUANN_TESTS_BENCHMARK_IVFPQ_UPDATE_WORKLOAD_BENCHMARK_CUH
#define INSITUANN_TESTS_BENCHMARK_IVFPQ_UPDATE_WORKLOAD_BENCHMARK_CUH

#include "ivfpq_benchmark_common.cuh"
#include "../update_workload/update_workload_overlay.cuh"

#include <chrono>
#include <unordered_map>
#include <unordered_set>

namespace insituann::bench::ivfpq {

namespace update_workload_adapter {

namespace uw = insituann::bench::update_workload;

struct PointRunResult {
    IVFSearchBenchmarkResult search_benchmark{};
    uw::RecallSummary recall{};
    uw::RunTiming timing{};
};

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

inline std::string metrics_csv_path(const detail::PqBenchmarkConfig& cfg) {
    const char* env = std::getenv("INSITUANN_UPDATE_WORKLOAD_CSV");
    if (env && env[0] != '\0') return env;
    return "ivfpq_update_workload_" + cfg.dataset_lower + "_" + cfg.size_label + "_metrics.csv";
}

inline IVFPQSearchArg make_static_search_arg(
    const detail::PqBenchmarkConfig& cfg,
    const detail::PqQueryBuffers& buffers,
    const ClusterDataset& dataset,
    const insituann::dataset::ClusterDatasetPQArtifacts& pq_artifacts,
    const std::string& benchmark_name,
    const char* resolved_combo_name,
    size_t n_total_vectors,
    int actual_n_query,
    int static_overfetch_k,
    std::vector<idx_t>& static_idx,
    std::vector<float>& static_dist)
{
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
    pq_arg.k = static_overfetch_k;
    pq_arg.query_batch_size = cfg.query_batch_size;
    pq_arg.distance_mode = (int)L2_DISTANCE;
    pq_arg.fp16_coarse = false;
    pq_arg.pq_M = pq_artifacts.pq_m;
    pq_arg.pq_K = pq_artifacts.pq_k;
    pq_arg.pq_rerank_n = std::max(200, static_overfetch_k * 4);
    pq_arg.pq_use_float_rerank = cfg.pq_use_float_rerank;
    pq_arg.rpq_gpu_combo_name = resolved_combo_name;
    pq_arg.cpu_batch_pipeline_overlap = false;
    pq_arg.h_topk_index_out = static_idx.data();
    pq_arg.h_topk_dist_out = static_dist.data();
    pq_arg.h_coarse_cluster_ids_out = nullptr;
    pq_arg.dataset_name = benchmark_name.c_str();
    pq_arg.benchmark_mode = IVF_SEARCH_BENCHMARK_TIME_ONLY;
    pq_arg.recall_method = insituann::SearchBenchmark::recallMethodFromEnv();
    return pq_arg;
}

inline PointRunResult run_timepoint_repeat(
    const detail::PqBenchmarkConfig& cfg,
    const uw::WorkloadManifest& manifest,
    const uw::InsertVectors& inserts,
    const detail::PqQueryBuffers& buffers,
    const ClusterDataset& dataset,
    const insituann::dataset::ClusterDatasetPQArtifacts& pq_artifacts,
    const std::string& benchmark_name,
    const char* resolved_combo_name,
    size_t n_total_vectors,
    int actual_n_query,
    int static_overfetch_k,
    int delta_k,
    const uw::TimepointSpec& tp,
    const uw::TombstoneView& tombstones,
    const uw::StaticGtPool& static_gt_pool,
    bool static_only_baseline)
{
    std::vector<idx_t> static_idx((size_t)actual_n_query * static_overfetch_k, (idx_t)-1);
    std::vector<float> static_dist(
        (size_t)actual_n_query * static_overfetch_k,
        std::numeric_limits<float>::max());
    std::vector<idx_t> delta_idx;
    std::vector<float> delta_dist;
    std::vector<idx_t> merged_idx;

    IVFPQSearchArg pq_arg = make_static_search_arg(
        cfg,
        buffers,
        dataset,
        pq_artifacts,
        benchmark_name,
        resolved_combo_name,
        n_total_vectors,
        actual_n_query,
        static_overfetch_k,
        static_idx,
        static_dist);

    PointRunResult out;
    const auto wall_t0 = std::chrono::high_resolution_clock::now();
    const auto main_t0 = std::chrono::high_resolution_clock::now();
    ivfpq_search(&pq_arg, &out.search_benchmark);
    out.timing.main_ms = uw::elapsed_ms(main_t0);

    const auto delta_t0 = std::chrono::high_resolution_clock::now();
    const int effective_delta_k = static_only_baseline ? 0 : delta_k;
    if (!static_only_baseline) {
        uw::scan_delta_exact(
            manifest,
            inserts,
            actual_n_query,
            cfg.dim,
            tp.active_insert_n,
            delta_k,
            buffers.query_fp32,
            delta_idx,
            delta_dist);
    }
    out.timing.delta_ms = uw::elapsed_ms(delta_t0);

    const auto merge_t0 = std::chrono::high_resolution_clock::now();
    const uw::TombstoneView no_tombstones;
    const uw::TombstoneView& result_tombstones =
        static_only_baseline ? no_tombstones : tombstones;
    uw::merge_static_delta(
        static_idx,
        static_dist,
        delta_idx,
        delta_dist,
        result_tombstones,
        actual_n_query,
        static_overfetch_k,
        effective_delta_k,
        cfg.topk,
        merged_idx);
    std::vector<idx_t> dynamic_gt;
    uw::build_dynamic_gt(static_gt_pool, delta_idx, delta_dist, tombstones,
                         actual_n_query, cfg.topk, effective_delta_k, dynamic_gt);
    out.recall = uw::compute_recall(merged_idx, dynamic_gt, actual_n_query, cfg.topk);
    out.timing.merge_ms = uw::elapsed_ms(merge_t0);
    out.timing.wall_ms = uw::elapsed_ms(wall_t0);
    return out;
}

inline void append_csv_row(
    const std::string& path,
    const detail::PqBenchmarkConfig& cfg,
    const uw::WorkloadManifest& manifest,
    const uw::TimepointSpec& tp,
    const IVFSearchBenchmarkResult& benchmark,
    const uw::RecallSummary& recall,
    const uw::RunTiming& timing,
    const std::string& search_impl,
    size_t n_total_vectors,
    int actual_n_query,
    int static_k,
    int repeat)
{
    const std::vector<std::string> columns = {
        "system", "search_impl", "rpq_combo_name", "dataset", "workload_manifest", "n_vectors", "dim",
        "n_clusters", "n_query", "batch_size", "n_probes", "topk", "static_overfetch_k",
        "timepoint_index", "timepoint", "active_insert_n", "active_delete_n", "repeat",
        "wall_ms", "main_ms", "delta_ms", "merge_ms", "avg_batch_ms", "qps",
        "recall_at_1", "recall_at_5", "recall_at_10", "query_preprocess_ms",
        "coarse_search_ms", "probe_metadata_ms", "pq_fine_ms", "rpq_gpu_search_ms",
        "rpq_adc_scan_ms", "rpq_cpu_rerank_ms",
    };

    std::unordered_map<std::string, std::string> string_row;
    string_row["system"] = "ivfpq_update_workload";
    string_row["search_impl"] = search_impl;
    auto combo_it = benchmark.string_fields.find("rpq_combo_name");
    string_row["rpq_combo_name"] =
        (combo_it != benchmark.string_fields.end()) ? combo_it->second : "none";
    string_row["dataset"] = cfg.dataset_lower + cfg.size_label;
    string_row["workload_manifest"] = manifest.path;

    const double avg_batch_ms = search_ms_from_result(benchmark);
    const double qps = timing.wall_ms > 0.0 ? (1000.0 * (double)actual_n_query / timing.wall_ms) : 0.0;

    std::unordered_map<std::string, double> row;
    row["n_vectors"] = (double)n_total_vectors;
    row["dim"] = (double)cfg.dim;
    row["n_clusters"] = (double)cfg.n_clusters;
    row["n_query"] = (double)actual_n_query;
    row["batch_size"] = (double)cfg.query_batch_size;
    row["n_probes"] = (double)cfg.n_probes;
    row["topk"] = (double)cfg.topk;
    row["static_overfetch_k"] = (double)static_k;
    row["timepoint_index"] = (double)tp.index;
    row["timepoint"] = (double)tp.timepoint;
    row["active_insert_n"] = (double)tp.active_insert_n;
    row["active_delete_n"] = (double)tp.active_delete_n;
    row["repeat"] = (double)repeat;
    row["wall_ms"] = timing.wall_ms;
    row["main_ms"] = timing.main_ms;
    row["delta_ms"] = timing.delta_ms;
    row["merge_ms"] = timing.merge_ms;
    row["avg_batch_ms"] = avg_batch_ms;
    row["qps"] = qps;
    row["recall_at_1"] = recall.recall1;
    row["recall_at_5"] = recall.recall5;
    row["recall_at_10"] = recall.recall10;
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

}  // namespace update_workload_adapter

inline int run_update_workload_benchmark(int argc, char** argv) {
    using namespace detail;
    namespace uwa = update_workload_adapter;
    namespace uw = insituann::bench::update_workload;

    cudaSetDevice(0);
    (void)cudaGetLastError();

    std::vector<std::string> stripped_args;
    const std::string manifest_path = uw::extract_manifest_arg(argc, argv, stripped_args);
    if (manifest_path.empty()) {
        throw std::runtime_error(
            "missing --workload-manifest <path> or INSITUANN_UPDATE_WORKLOAD_MANIFEST");
    }
    std::vector<char*> stripped_argv;
    stripped_argv.reserve(stripped_args.size());
    for (std::string& s : stripped_args) stripped_argv.push_back(s.data());

    PqBenchmarkConfig cfg = parse_args((int)stripped_argv.size(), stripped_argv.data());
    const uw::WorkloadManifest manifest = uw::load_manifest(manifest_path);
    if (manifest.dim != cfg.dim) {
        throw std::runtime_error("workload dim does not match benchmark dataset dim");
    }
    cfg.topk = manifest.topk;

    const DatasetSpec dataset_spec = insituann::dataset::make_dataset_spec(
        cfg.family, cfg.size_label, cfg.dim, L2_DISTANCE);
    const std::string dataset_key = insituann::dataset::dataset_key_name(dataset_spec);
    const std::string benchmark_name = insituann::dataset::benchmark_dataset_name(dataset_spec);
    const std::string csv_path = uwa::metrics_csv_path(cfg);
    SearchBenchmark::resetCsv(csv_path);

    PqQueryBuffers buffers = load_query_buffers(cfg);
    const int actual_n_query = (int)std::min((size_t)cfg.n_query, buffers.query_n);
    const auto base_info = read_base_file_info(cfg);
    const size_t n_total_vectors = base_info.n;
    cfg.n_vectors = n_total_vectors;
    if (base_info.dim != cfg.dim) {
        free_query_buffers(cfg, buffers);
        throw std::runtime_error("IVFPQ update workload base dim mismatch");
    }
    if (manifest.base_n != n_total_vectors) {
        std::cerr << "[insituann:ivfpq_update_workload:warn]"
                  << " manifest_base_n=" << manifest.base_n
                  << " index_base_n=" << n_total_vectors
                  << std::endl;
    }

    ClusterDataset dataset;
    ClusterDatasetPQArtifacts pq_artifacts;
    const double build_pq_ms = prepare_pq_search_dataset_and_artifacts(
        cfg, dataset_spec, dataset_key, n_total_vectors, dataset, pq_artifacts);
    (void)build_pq_ms;

    const std::vector<uw::TimepointSpec> timepoints = uw::filter_timepoints_by_env(
        uw::load_timepoints(manifest.timepoints_csv));
    const bool static_only_baseline = uw::env_bool_or_default(
        "INSITUANN_UPDATE_STATIC_ONLY_BASELINE", false);
    uw::InsertVectors inserts;
    if (!static_only_baseline) {
        inserts = uw::load_insert_vectors(manifest.insert_vectors_path, cfg.dim);
    }
    const int gt_pool_k = std::max(cfg.topk, uw::env_int_or_default(
        "INSITUANN_UPDATE_GT_POOL_K", manifest.gt_pool_k > 0 ? manifest.gt_pool_k : 1000));
    if (manifest.static_gt_path.empty()) {
        throw std::runtime_error("update workload manifest must provide static_gt for dynamic GT");
    }
    uw::StaticGtPool static_gt_pool = uw::load_static_gt_pool_ids(
        manifest.static_gt_path, actual_n_query, gt_pool_k);
    uw::fill_static_gt_pool_distances(
        static_gt_pool, buffers.query_fp32, buffers.query_u8, dataset.reordered_indices,
        dataset.reordered_data, dataset.get_row_major_u8(), n_total_vectors, cfg.dim);

    int max_active_insert_n = 0;
    for (const uw::TimepointSpec& tp : timepoints) {
        max_active_insert_n = std::max(max_active_insert_n, tp.active_insert_n);
    }
    if (!static_only_baseline && max_active_insert_n > inserts.n) {
        throw std::runtime_error("workload active_insert_n exceeds insert vector count");
    }
    const std::vector<int> nprobe_values =
        insituann::tests::ivfpq_benchmark::parse_int_list_env("INSITUANN_NPROBE_LIST", {160});
    const std::vector<int> batch_size_values =
        insituann::tests::ivfpq_benchmark::parse_int_list_env("INSITUANN_BATCH_SIZE_LIST", {8, 2048});
    const int repeats = std::max(1, uw::env_int_or_default("INSITUANN_REPEATS", 1));
    // IVFPQ residual-PQ GPU prepared kernels support a fixed output top-k set.
    // Candidate overfetch belongs in pq_rerank_n, not arg.k.
    const int static_overfetch_k = cfg.topk;
    const int delta_k = cfg.topk;

    const char* resolved_combo_name =
        insituann::search::resolve_residual_pq_gpu_combo_name(nullptr, benchmark_name.c_str());
    const insituann::search::ResidualPQGpuCombo* combo =
        insituann::search::resolve_residual_pq_gpu_combo_ptr_or_throw(
            resolved_combo_name, benchmark_name.c_str());
    const std::string gpu_code_layout =
        insituann::search::residual_pq_gpu_code_layout_name(*combo);
    const std::string search_impl =
        std::string("ivfpq_update_workload_") +
        insituann::tests::ivfpq_benchmark::pq_lut_backend_name() + "_" +
        resolved_combo_name + "_" +
        gpu_code_layout +
        (static_only_baseline ? "_static_ignore_updates" : "_cpu_exact_delta_merge");

    std::cout << "[insituann:ivfpq_update_workload:cfg]"
              << " dataset=" << cfg.dataset_lower
              << " size=" << cfg.size_label
              << " manifest=" << manifest.path
              << " timepoints=" << timepoints.size()
              << " repeats=" << repeats
              << " static_overfetch_k=" << static_overfetch_k
              << " static_only_baseline=" << (static_only_baseline ? 1 : 0)
              << " combo=" << resolved_combo_name
              << std::endl;

    for (int batch_size : batch_size_values) {
        cfg.query_batch_size = std::min(batch_size, actual_n_query);
        for (int n_probes : nprobe_values) {
            cfg.n_probes = std::min(n_probes, cfg.n_clusters);
            for (const uw::TimepointSpec& tp : timepoints) {
                const uw::TombstoneView tombstones = uw::make_hash_tombstones(manifest.base_n, tp);

                for (int repeat = 0; repeat < repeats; ++repeat) {
                    const uwa::PointRunResult point = uwa::run_timepoint_repeat(
                        cfg,
                        manifest,
                        inserts,
                        buffers,
                        dataset,
                        pq_artifacts,
                        benchmark_name,
                        resolved_combo_name,
                        n_total_vectors,
                        actual_n_query,
                        static_overfetch_k,
                        delta_k,
                        tp,
                        tombstones,
                        static_gt_pool,
                        static_only_baseline);

                    uwa::append_csv_row(
                        csv_path,
                        cfg,
                        manifest,
                        tp,
                        point.search_benchmark,
                        point.recall,
                        point.timing,
                        search_impl,
                        n_total_vectors,
                        actual_n_query,
                        static_overfetch_k,
                        repeat);

                    std::cout << "[insituann:ivfpq_update_workload:row]"
                              << " bs=" << cfg.query_batch_size
                              << " nprobe=" << cfg.n_probes
                              << " timepoint=" << tp.timepoint
                              << " insert=" << tp.active_insert_n
                              << " delete=" << tp.active_delete_n
                              << " repeat=" << repeat
                              << " recall10=" << point.recall.recall10
                              << " wall_ms=" << point.timing.wall_ms
                              << std::endl;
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

#endif  // INSITUANN_TESTS_BENCHMARK_IVFPQ_UPDATE_WORKLOAD_BENCHMARK_CUH
