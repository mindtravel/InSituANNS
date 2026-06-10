#ifndef INSITUANN_TESTS_BENCHMARK_IVFFLAT_UPDATE_WORKLOAD_BENCHMARK_CUH
#define INSITUANN_TESTS_BENCHMARK_IVFFLAT_UPDATE_WORKLOAD_BENCHMARK_CUH

#include "ivfflat_benchmark_common.cuh"
#include "../update_workload/update_workload_ivf_delta.cuh"
#include "../update_workload/update_workload_overlay.cuh"

#include <chrono>
#include <sstream>
#include <unordered_map>

namespace insituann::bench::ivfflat {

namespace update_workload_adapter {

namespace uw = insituann::bench::update_workload;

struct PointRunResult {
    IVFSearchBenchmarkResult search_benchmark{};
    uw::RecallSummary recall{};
    uw::RunTiming timing{};
};

inline std::string metrics_csv_path(const Config& cfg) {
    const char* env = std::getenv("INSITUANN_UPDATE_WORKLOAD_CSV");
    if (env && env[0] != '\0') return env;
    return "ivfflat_update_workload_" + std::string(cfg.dataset.lower) + "_" +
           cfg.dataset.size_label + "_metrics.csv";
}

inline double numeric_field_or_zero(const IVFSearchBenchmarkResult& benchmark, const std::string& key) {
    auto it = benchmark.numeric_fields.find(key);
    return it != benchmark.numeric_fields.end() ? it->second : 0.0;
}

inline double search_ms_from_result(const IVFSearchBenchmarkResult& benchmark) {
    double search_ms = numeric_field_or_zero(benchmark, "stage_total_ms");
    if (search_ms <= 0.0) search_ms = benchmark.avg_batch_time_ms;
    return search_ms;
}

inline Config parse_update_config(int argc, char** argv) {
    if (argc < 2) {
        throw std::runtime_error("usage: test_ivfflat_update_workload <dataset> [size nlist topk train_strategy train_arg final_assign kmeans_iters cluster_mode numa batches nprobes pipeline]");
    }
    DatasetKind kind = parse_dataset_kind_arg(argv[1]);

    Config cfg{};
    cfg.dataset = make_dataset_runtime(kind, argc > 2 ? argv[2] : "100M");
    cfg.n_vectors = load_limit_vectors(cfg.dataset);
    cfg.n_clusters = 131072;
    cfg.n_probes = 1;
    cfg.topk = 10;
    cfg.query_batch_size = cfg.dataset.n_query;
    cfg.kmeans_iters = 10;
    cfg.use_minibatch = false;
    cfg.train_sample_ratio = 1.0f;
    cfg.train_max_samples = 0;
    cfg.train_strategy = KMeansTrainStrategy::FullLloyd;
    cfg.progressive_stage1_samples = 50000000;
    cfg.progressive_stage2_samples = 200000000;
    cfg.fast_ivf_train_samples = 50000000;
    cfg.final_assign_strategy = KMeansFinalAssignStrategy::Exact;
    cfg.cluster_only = false;
    cfg.numa_policy = NumaPolicy::Off;
    cfg.pipeline_mode = PipelineMode::Serial;

    if (argc > 3) cfg.n_clusters = std::stoi(argv[3]);
    if (argc > 4) cfg.topk = std::stoi(argv[4]);
    if (argc > 5) cfg.train_strategy = insituann::bench::kmeans_common::parse_kmeans_train_strategy_arg(argv[5]);
    if (argc > 6) {
        if (cfg.train_strategy == KMeansTrainStrategy::FastIVF) cfg.fast_ivf_train_samples = std::stoi(argv[6]);
        else cfg.progressive_stage1_samples = std::stoi(argv[6]);
    }
    if (argc > 7) {
        if (cfg.train_strategy == KMeansTrainStrategy::FastIVF) cfg.final_assign_strategy = insituann::bench::kmeans_common::parse_kmeans_final_assign_arg(argv[7]);
        else cfg.progressive_stage2_samples = std::stoi(argv[7]);
    }
    if (argc > 8) cfg.kmeans_iters = std::stoi(argv[8]);
    if (argc > 9) cfg.cluster_only = insituann::bench::kmeans_common::parse_cluster_only_arg(argv[9]);
    if (argc > 10) cfg.numa_policy = parse_numa_policy_arg(argv[10]);
    if (argc > 13) cfg.pipeline_mode = parse_pipeline_mode_arg(argv[13]);
    cfg.use_minibatch = cfg.train_strategy == KMeansTrainStrategy::MiniBatch;
    return cfg;
}

inline void make_static_search_arg(
    const Config& cfg,
    const LoadedQueries& queries,
    ClusterDataset& dataset,
    const std::string& dataset_name,
    size_t n_total_vectors,
    int actual_n_query,
    int static_overfetch_k,
    std::vector<idx_t>& static_idx,
    std::vector<float>& static_dist,
    std::vector<int>& coarse_idx,
    IVFSearchBenchmarkResult* search_benchmark)
{
    const NumaResolvedConfig numa = resolve_numa_config(cfg);
    ivfflat_search(
        queries.fp32,
        dataset.cluster_info.counts,
        dataset.reordered_data,
        dataset.centroids,
        dataset.reordered_indices,
        actual_n_query,
        cfg.dataset.dim,
        cfg.n_clusters,
        (int)n_total_vectors,
        cfg.n_probes,
        static_overfetch_k,
        (int)cfg.dataset.dist,
        cfg.query_batch_size,
        false,
        static_idx.data(),
        static_dist.data(),
        coarse_idx.data(),
        dataset_name.c_str(),
        dataset.vector_l2_norm,
        queries.u8,
        dataset.get_row_major_u8(),
        IVF_SEARCH_BENCHMARK_TIME_ONLY,
        search_benchmark,
        numa.cpu_fine_combo_name,
        dataset.get_aosoa_fp32(),
        dataset.get_aosoa_offsets(),
        dataset.get_aosoa_tile() > 0 ? dataset.get_aosoa_tile() : 16,
        cfg.pipeline_mode == PipelineMode::Overlap);
}

inline PointRunResult run_timepoint_repeat(
    const Config& cfg,
    const uw::WorkloadManifest& manifest,
    const uw::InsertVectors& inserts,
    const std::vector<uw::IvfDeltaSegment>& delta_segments,
    const LoadedQueries& queries,
    ClusterDataset& dataset,
    const std::string& dataset_name,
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
    std::vector<float> static_dist((size_t)actual_n_query * static_overfetch_k,
                                   std::numeric_limits<float>::max());
    std::vector<int> coarse_idx((size_t)actual_n_query * cfg.n_probes, -1);
    std::vector<idx_t> delta_idx;
    std::vector<float> delta_dist;
    std::vector<idx_t> merged_idx;

    PointRunResult out;
    const auto wall_t0 = std::chrono::high_resolution_clock::now();

    const auto main_t0 = std::chrono::high_resolution_clock::now();
    make_static_search_arg(cfg, queries, dataset, dataset_name, n_total_vectors,
                           actual_n_query, static_overfetch_k, static_idx,
                           static_dist, coarse_idx, &out.search_benchmark);
    out.timing.main_ms = uw::elapsed_ms(main_t0);

    const auto delta_t0 = std::chrono::high_resolution_clock::now();
    const int effective_delta_k = static_only_baseline ? 0 : delta_k;
    if (!static_only_baseline) {
        const uw::IvfDeltaSegment* seg = uw::find_ivf_delta_segment(delta_segments, tp.active_insert_n);
        if (!seg && tp.active_insert_n > 0) {
            std::ostringstream oss;
            oss << "missing IVFFlat delta segment active_insert_n=" << tp.active_insert_n;
            throw std::runtime_error(oss.str());
        }
        uw::scan_ivf_delta_segment(seg, queries.fp32, queries.u8, coarse_idx.data(),
                                   actual_n_query, cfg.n_probes, cfg.dataset.dim,
                                   delta_k, delta_idx, delta_dist);
    }
    out.timing.delta_ms = uw::elapsed_ms(delta_t0);

    const auto merge_t0 = std::chrono::high_resolution_clock::now();
    const uw::TombstoneView no_tombstones;
    const uw::TombstoneView& result_tombstones =
        static_only_baseline ? no_tombstones : tombstones;
    uw::merge_static_delta(static_idx, static_dist, delta_idx, delta_dist,
                           result_tombstones, actual_n_query, static_overfetch_k,
                           effective_delta_k, cfg.topk, merged_idx);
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
    const Config& cfg,
    const uw::WorkloadManifest& manifest,
    const uw::TimepointSpec& tp,
    const IVFSearchBenchmarkResult& benchmark,
    const uw::RecallSummary& recall,
    const uw::RunTiming& timing,
    size_t n_total_vectors,
    int actual_n_query,
    int static_overfetch_k,
    int repeat)
{
    const std::vector<std::string> columns = {
        "system", "backend", "dataset", "workload_manifest", "n_vectors", "dim",
        "n_clusters", "n_query", "batch_size", "n_probes", "topk", "static_overfetch_k",
        "timepoint_index", "timepoint", "active_insert_n", "active_delete_n", "repeat",
        "wall_ms", "main_ms", "delta_ms", "merge_ms", "avg_batch_ms", "qps",
        "recall_at_1", "recall_at_5", "recall_at_10", "coarse_search_ms",
        "probe_metadata_ms", "cpu_fine_ms", "cpu_fine_scan_ms", "cpu_fine_merge_ms",
    };

    std::unordered_map<std::string, std::string> string_row;
    string_row["system"] = "ivfflat_update_workload";
    string_row["backend"] = uw::env_bool_or_default("INSITUANN_UPDATE_STATIC_ONLY_BASELINE", false)
        ? "ivfflat_static_ignore_update_baseline"
        : "ivfflat_published_delta_ivf_hash";
    string_row["dataset"] = std::string(cfg.dataset.lower) + cfg.dataset.size_label;
    string_row["workload_manifest"] = manifest.path;

    const double avg_batch_ms = search_ms_from_result(benchmark);
    const double qps = timing.wall_ms > 0.0 ? (1000.0 * (double)actual_n_query / timing.wall_ms) : 0.0;

    std::unordered_map<std::string, double> row;
    row["n_vectors"] = (double)n_total_vectors;
    row["dim"] = (double)cfg.dataset.dim;
    row["n_clusters"] = (double)cfg.n_clusters;
    row["n_query"] = (double)actual_n_query;
    row["batch_size"] = (double)cfg.query_batch_size;
    row["n_probes"] = (double)cfg.n_probes;
    row["topk"] = (double)cfg.topk;
    row["static_overfetch_k"] = (double)static_overfetch_k;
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
    row["coarse_search_ms"] = benchmark.coarse_search_ms;
    row["probe_metadata_ms"] = benchmark.probe_metadata_ms;
    row["cpu_fine_ms"] = benchmark.cpu_fine_ms;
    row["cpu_fine_scan_ms"] = numeric_field_or_zero(benchmark, "cpu_fine_scan_ms");
    row["cpu_fine_merge_ms"] = numeric_field_or_zero(benchmark, "cpu_fine_merge_ms");

    SearchBenchmark::appendCsvRow(path, columns, row, string_row);
}

}  // namespace update_workload_adapter

inline int run_update_workload_benchmark(int argc, char** argv) {
    namespace uwa = update_workload_adapter;
    namespace uw = insituann::bench::update_workload;

    cudaSetDevice(0);
    (void)cudaGetLastError();

    std::vector<std::string> stripped_args;
    const std::string manifest_path = uw::extract_manifest_arg(argc, argv, stripped_args);
    if (manifest_path.empty()) {
        throw std::runtime_error("missing --workload-manifest <path> or INSITUANN_UPDATE_WORKLOAD_MANIFEST");
    }
    std::vector<char*> stripped_argv;
    stripped_argv.reserve(stripped_args.size());
    for (std::string& s : stripped_args) stripped_argv.push_back(s.data());

    Config cfg = uwa::parse_update_config((int)stripped_argv.size(), stripped_argv.data());
    const uw::WorkloadManifest manifest = uw::load_manifest(manifest_path);
    if (manifest.dim != cfg.dataset.dim) {
        throw std::runtime_error("workload dim does not match IVFFlat dataset dim");
    }
    cfg.topk = manifest.topk;

    const std::string csv_path = uwa::metrics_csv_path(cfg);
    SearchBenchmark::resetCsv(csv_path);

    auto t0 = std::chrono::high_resolution_clock::now();
    LoadedQueries queries = load_queries(cfg.dataset);
    const double load_data_ms = uw::elapsed_ms(t0);
    (void)load_data_ms;
    const int actual_n_query = std::min(cfg.dataset.n_query, queries.n);

    ClusterDataset dataset;
    const auto dataset_spec = make_dataset_spec(cfg.dataset.family, cfg.dataset.size_label,
                                                cfg.dataset.dim, cfg.dataset.dist);
    const std::string dataset_name = benchmark_dataset_name(dataset_spec);
    const NumaResolvedConfig numa = resolve_numa_config(cfg);
    PreparedClusterDataset prepared = prepare_cluster_dataset_for_search(dataset, cfg, numa, dataset_spec);
    const size_t n_total_vectors = prepared.base_n;
    if (manifest.base_n != n_total_vectors) {
        std::cerr << "[insituann:ivfflat_update_workload:warn]"
                  << " manifest_base_n=" << manifest.base_n
                  << " index_base_n=" << n_total_vectors << std::endl;
    }

    const std::vector<uw::TimepointSpec> timepoints = uw::filter_timepoints_by_env(
        uw::load_timepoints(manifest.timepoints_csv));
    const bool static_only_baseline = uw::env_bool_or_default(
        "INSITUANN_UPDATE_STATIC_ONLY_BASELINE", false);
    uw::InsertVectors inserts;
    if (!static_only_baseline) {
        inserts = uw::load_insert_vectors(manifest.insert_vectors_path, cfg.dataset.dim, false);
    }
    const int gt_pool_k = std::max(cfg.topk, uw::env_int_or_default(
        "INSITUANN_UPDATE_GT_POOL_K", manifest.gt_pool_k > 0 ? manifest.gt_pool_k : 1000));
    if (manifest.static_gt_path.empty()) {
        throw std::runtime_error("update workload manifest must provide static_gt for dynamic GT");
    }
    uw::StaticGtPool static_gt_pool = uw::load_static_gt_pool_ids(
        manifest.static_gt_path, actual_n_query, gt_pool_k);
    uw::fill_static_gt_pool_distances(
        static_gt_pool, queries.fp32, queries.u8, dataset.reordered_indices,
        dataset.reordered_data, dataset.get_row_major_u8(), n_total_vectors, cfg.dataset.dim);

    const std::vector<int> nprobe_values = uw::parse_int_list_env("INSITUANN_NPROBE_LIST", {128});
    const std::vector<int> batch_size_values = uw::parse_int_list_env("INSITUANN_BATCH_SIZE_LIST", {8, 2048});
    const int repeats = std::max(1, uw::env_int_or_default("INSITUANN_REPEATS", 1));
    const int static_overfetch_k = std::max(cfg.topk, uw::env_int_or_default("INSITUANN_UPDATE_MAIN_OVERFETCH", 128));
    const int delta_k = uw::env_int_or_default("INSITUANN_UPDATE_DELTA_TOPK", 16);
    std::vector<uw::IvfDeltaSegment> delta_segments;
    if (!static_only_baseline) {
        for (const uw::TimepointSpec& tp : timepoints) {
            if (tp.active_insert_n <= 0) continue;
            if (uw::find_ivf_delta_segment(delta_segments, tp.active_insert_n)) continue;
            delta_segments.push_back(uw::build_ivf_delta_segment_hash_publish(
                manifest, inserts, tp.active_insert_n, cfg.n_clusters, cfg.dataset.dim));
        }
    }

    std::cout << "[insituann:ivfflat_update_workload:cfg]"
              << " dataset=" << cfg.dataset.lower
              << " size=" << cfg.dataset.size_label
              << " manifest=" << manifest.path
              << " timepoints=" << timepoints.size()
              << " repeats=" << repeats
              << " static_overfetch_k=" << static_overfetch_k
              << " delta_topk=" << delta_k
              << " backend=" << (static_only_baseline
                  ? "static_ignore_update_baseline"
                  : "published_delta_ivf_hash")
              << std::endl;

    for (int batch_size : batch_size_values) {
        cfg.query_batch_size = std::min(batch_size, actual_n_query);
        for (int nprobe : nprobe_values) {
            cfg.n_probes = std::min(nprobe, cfg.n_clusters);
            for (const uw::TimepointSpec& tp : timepoints) {
                const uw::TombstoneView tombstones = uw::make_hash_tombstones(manifest.base_n, tp);
                for (int repeat = 0; repeat < repeats; ++repeat) {
                    const uwa::PointRunResult point = uwa::run_timepoint_repeat(
                        cfg, manifest, inserts, delta_segments, queries, dataset, dataset_name,
                        n_total_vectors, actual_n_query, static_overfetch_k,
                        delta_k, tp, tombstones, static_gt_pool, static_only_baseline);

                    uwa::append_csv_row(csv_path, cfg, manifest, tp, point.search_benchmark,
                                        point.recall, point.timing, n_total_vectors,
                                        actual_n_query, static_overfetch_k, repeat);

                    std::cout << "[insituann:ivfflat_update_workload:row]"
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
    free_dataset_buffer(cfg.dataset, queries.fp32);
    free_dataset_buffer(cfg.dataset, queries.u8);
    cudaDeviceSynchronize();
    (void)cudaGetLastError();

    COUT_ENDL("CSV exported: ", csv_path);
    return 0;
}

}  // namespace insituann::bench::ivfflat

#endif  // INSITUANN_TESTS_BENCHMARK_IVFFLAT_UPDATE_WORKLOAD_BENCHMARK_CUH
