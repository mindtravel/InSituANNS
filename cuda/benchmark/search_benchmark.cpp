#include "search_benchmark.h"
#include "dataset/sift/sift_dataset.h"
#include "dataset/deep/deep_dataset.h"
#include "dataset/text/text_dataset.h"
#include "dataset/common/binary_format.h"
#include "dataset/common/dataset_defaults.h"
#include "benchmark/recall_evaluator.h"
#include "benchmark/recall_method.h"
#include "search/kernels/fine/cpu_fine/schedulers/thread_stats.h"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>

namespace insituann {

namespace {

double current_peak_rss_kb() {
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 0.0;
#if defined(__APPLE__)
    return static_cast<double>(usage.ru_maxrss) / 1024.0;
#else
    return static_cast<double>(usage.ru_maxrss);
#endif
}

double getOrDefault(
    const std::unordered_map<std::string, double>& fields,
    const char* key,
    double default_value) {
    auto it = fields.find(key);
    return it == fields.end() ? default_value : it->second;
}

std::string recall_summary_line(
    const char* prefix,
    float recall_at_1,
    float recall_at_5,
    float recall_at_10) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << prefix << "@1: " << recall_at_1
        << ", " << prefix << "@5: " << recall_at_5
        << ", " << prefix << "@10: " << recall_at_10;
    return oss.str();
}

bool str_eq(const char* lhs, const char* rhs) {
    return std::strcmp(lhs, rhs) == 0;
}

std::string size_label_from_dataset_name(const std::string& dataset_name) {
    std::string lower = dataset_name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("1b") != std::string::npos || lower.find("1000m") != std::string::npos) return "1B";
    if (lower.find("500m") != std::string::npos) return "500M";
    if (lower.find("200m") != std::string::npos) return "200M";
    if (lower.find("100m") != std::string::npos) return "100M";
    if (lower.find("50m") != std::string::npos) return "50M";
    if (lower.find("20m") != std::string::npos) return "20M";
    if (lower.find("10m") != std::string::npos) return "10M";
    if (lower.find("5m") != std::string::npos) return "5M";
    if (lower.find("2m") != std::string::npos) return "2M";
    return "1M";
}

std::string require_env_path(const std::string& name) {
    const char* value = std::getenv(name.c_str());
    if (!value || value[0] == '\0') {
        throw std::runtime_error("missing required dataset path env: " + name + " (source scripts/env/local_paths.sh)");
    }
    return std::string(value);
}

std::string size_env_suffix_from_dataset_name(const std::string& dataset_name) {
    std::string suffix = size_label_from_dataset_name(dataset_name);
    std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return suffix == "1000M" ? "1B" : suffix;
}

std::string dataset_env_prefix(dataset::DatasetFamily family) {
    return std::string("INSITUANN_") + dataset::dataset_family_upper(family);
}

bool has_suffix(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string local_gt_path(
    const dataset::DatasetDefaults& defaults,
    const std::string& dataset_name) {
    return require_env_path(dataset_env_prefix(defaults.family) + "_GT_" + size_env_suffix_from_dataset_name(dataset_name));
}

void promote_groundtruth_indices(
    int* raw_gt,
    idx_t*& gt_data,
    int n_queries,
    int k_gt) {
    gt_data = nullptr;
    if (!raw_gt || n_queries <= 0 || k_gt <= 0) return;
    const size_t n = (size_t)n_queries * (size_t)k_gt;
    gt_data = new idx_t[n];
    for (size_t i = 0; i < n; ++i) {
        gt_data[i] = static_cast<idx_t>(raw_gt[i]);
    }
}

}  // namespace

SearchBenchmark::SearchBenchmark()
    : result_(),
      metrics_() {
    memset(&arg_, 0, sizeof(arg_));
}

SearchBenchmark::SearchBenchmark(const IVFSearchArg& arg)
    : result_(),
      metrics_() {
    memset(&arg_, 0, sizeof(arg_));
    arg_ = arg;
}

SearchBenchmark::~SearchBenchmark() = default;

int SearchBenchmark::parseRecallMethod(const char* value) {
    if (!value || value[0] == '\0') {
        return IVF_RECALL_IDX_INTERSECTION;
    }
    if (str_eq(value, "idx_intersection") || str_eq(value, "idx") || str_eq(value, "0")) {
        return IVF_RECALL_IDX_INTERSECTION;
    }
    if (str_eq(value, "threshold") || str_eq(value, "1")) {
        return IVF_RECALL_THRESHOLD;
    }
    if (str_eq(value, "exact_recompute") || str_eq(value, "exact") || str_eq(value, "2")) {
        return IVF_RECALL_EXACT_RECOMPUTE;
    }
    if (str_eq(value, "adc_threshold") || str_eq(value, "adc") || str_eq(value, "3")) {
        return IVF_RECALL_ADC_THRESHOLD;
    }
    return IVF_RECALL_IDX_INTERSECTION;
}

int SearchBenchmark::recallMethodFromEnv(const char* env_name) {
    if (!env_name || env_name[0] == '\0') {
        env_name = "INSITUANN_RECALL_METHOD";
    }
    return parseRecallMethod(std::getenv(env_name));
}

void SearchBenchmark::setArg(const IVFSearchArg& arg) {
    arg_ = arg;
}

void SearchBenchmark::startTotal() {
    record_.startTotal();
}

double SearchBenchmark::stopTotal() {
    cudaDeviceSynchronize();
    result_.total_time_ms = record_.stopTotal();
    result_.avg_batch_time_ms = avgTimeMs();
    return result_.total_time_ms;
}

void SearchBenchmark::startBatch(int batch_id, int start_query, int n_queries) {
    record_.startSample(batch_id, start_query, n_queries);
}

double SearchBenchmark::stopBatch() {
    const double ms = record_.stopSample();
    result_.avg_batch_time_ms = avgTimeMs();
    return ms;
}

void SearchBenchmark::addStageTime(const std::string& name, double time_ms) {
    record_.addStageTime(name, time_ms);
}

void SearchBenchmark::addField(const std::string& key, double value) {
    record_.addMetric(key, value);
}

void SearchBenchmark::addField(const std::string& key, const std::string& value) {
    record_.addField(key, value);
}

void SearchBenchmark::start() {
    startTotal();
}

float SearchBenchmark::stop() {
    return static_cast<float>(stopTotal());
}

void SearchBenchmark::setMetrics(const SearchMetrics& m) {
    metrics_ = m;
}

void SearchBenchmark::setRecall(int k, float recall) {
    if (k == 1) metrics_.recall_at_1 = recall;
    else if (k == 5) metrics_.recall_at_5 = recall;
    else if (k == 10) metrics_.recall_at_10 = recall;
    result_.recall_at_1 = metrics_.recall_at_1;
    result_.recall_at_5 = metrics_.recall_at_5;
    result_.recall_at_10 = metrics_.recall_at_10;
}

bool SearchBenchmark::computeRecallFromResults(const idx_t* indices, const float* distances, int n_query, int k_result) {
    if (!indices || n_query <= 0 || k_result <= 0) {
        return false;
    }

    std::string dataset_name(arg_.dataset_name);
    idx_t* gt_data = nullptr;
    float* gt_distances = nullptr;
    int gt_n_queries = 0;
    int gt_k = 0;
    bool has_gt = loadGroundTruth(dataset_name, gt_data, gt_distances, gt_n_queries, gt_k);

    if (has_gt && gt_n_queries >= n_query && gt_k >= k_result) {
        const int recall_method = normalize_recall_method(arg_.recall_method);
        record_.addField("recall_method", recall_method_name(recall_method));

        ExactRecallResult recall;
        const char* recall_prefix = "ThresholdRecall";
        if (recall_method == IVF_RECALL_IDX_INTERSECTION) {
            recall = benchmark::compute_idx_intersection_recalls(gt_data, gt_k, indices, n_query, k_result);
            recall_prefix = "IdxRecall";
        } else if (recall_method == IVF_RECALL_EXACT_RECOMPUTE) {
            const bool exact_ok = benchmark::compute_disk_exact_recall(
                arg_, indices, gt_data, n_query, k_result, gt_k, &recall);
            if (!exact_ok) {
                if (gt_data) delete[] gt_data;
                if (gt_distances) delete[] gt_distances;
                return false;
            }
            recall_prefix = "ExactRecall";
        } else if (recall_method == IVF_RECALL_ADC_THRESHOLD) {
            const bool adc_ok = benchmark::compute_disk_adc_threshold_recall(
                arg_, distances, gt_data, n_query, k_result, gt_k, &recall);
            if (!adc_ok) {
                if (gt_data) delete[] gt_data;
                if (gt_distances) delete[] gt_distances;
                return false;
            }
            recall_prefix = "AdcThresholdRecall";
        } else {
            const bool threshold_ok = benchmark::compute_disk_threshold_recall(
                arg_, indices, gt_data, n_query, k_result, gt_k, &recall);
            if (!threshold_ok) {
                if (gt_data) delete[] gt_data;
                if (gt_distances) delete[] gt_distances;
                return false;
            }
        }

        setRecall(1, recall.recall_at_1);
        setRecall(5, recall.recall_at_5);
        setRecall(10, recall.recall_at_10);
        std::cout << "[SearchBenchmark] "
                  << recall_summary_line(
                      recall_prefix,
                      metrics_.recall_at_1,
                      metrics_.recall_at_5,
                      metrics_.recall_at_10)
                  << std::endl;
    }

    if (gt_data) delete[] gt_data;
    if (gt_distances) delete[] gt_distances;
    return has_gt;
}

IVFSearchBenchmarkResult SearchBenchmark::result() const {
    IVFSearchBenchmarkResult out = result_;
    out.total_time_ms = record_.totalTimeMs();
    out.recall_at_1 = metrics_.recall_at_1;
    out.recall_at_5 = metrics_.recall_at_5;
    out.recall_at_10 = metrics_.recall_at_10;
    if (out.avg_batch_time_ms <= 0.0) {
        out.avg_batch_time_ms = avgTimeMs();
    }
    out.query_preprocess_ms = avgStageTimeMs("query_preprocess");
    out.coarse_search_ms = avgStageTimeMs("coarse_search");
    out.probe_metadata_ms = avgStageTimeMs("probe_metadata");
    out.cpu_fine_ms = avgStageTimeMs("cpu_fine");
    out.batch_timings.clear();
    for (const auto& batch : record_.sampleTimings()) {
        out.batch_timings.push_back({
            batch.sample_id,
            batch.start_item,
            batch.n_items,
            batch.time_ms
        });
    }
    out.stage_timings.clear();
    for (const auto& stage : record_.stageTimings()) {
        out.stage_timings.push_back({stage.name, stage.time_ms});
    }
    out.numeric_fields = record_.numericFields();
    out.numeric_fields["coarse_stage1_ms"] = avgStageTimeMs("coarse_stage1");
    out.numeric_fields["coarse_gemm_ms"] = avgStageTimeMs("coarse_gemm");
    out.numeric_fields["coarse_topk_ms"] = avgStageTimeMs("coarse_topk");
    out.numeric_fields["coarse_d2h_ms"] = avgStageTimeMs("coarse_d2h");
    out.string_fields = record_.stringFields();
    out.numeric_fields["peak_rss_kb"] = current_peak_rss_kb();

    const double stage_total_ms =
        out.query_preprocess_ms + out.coarse_search_ms + out.probe_metadata_ms + out.cpu_fine_ms;
    out.numeric_fields["stage_total_ms"] = stage_total_ms;
    out.numeric_fields["query_preprocess_pct"] = stage_total_ms > 0.0 ? out.query_preprocess_ms / stage_total_ms : 0.0;
    out.numeric_fields["coarse_search_pct"] = stage_total_ms > 0.0 ? out.coarse_search_ms / stage_total_ms : 0.0;
    out.numeric_fields["probe_metadata_pct"] = stage_total_ms > 0.0 ? out.probe_metadata_ms / stage_total_ms : 0.0;
    out.numeric_fields["cpu_fine_pct"] = stage_total_ms > 0.0 ? out.cpu_fine_ms / stage_total_ms : 0.0;

    cpu_fine::thread_stats_detail::NumaNodeStatSnapshot node_stats[
        cpu_fine::thread_stats_detail::kMaxNumaStatNodes];
    const int node_count = cpu_fine::thread_stats_detail::get_latest_numa_node_stats(
        node_stats, cpu_fine::thread_stats_detail::kMaxNumaStatNodes);
    out.numeric_fields["cpu_fine_numa_nodes"] = static_cast<double>(node_count);
    double max_wall = 0.0;
    double min_wall = std::numeric_limits<double>::max();
    long long max_fmas = 0;
    long long min_fmas = std::numeric_limits<long long>::max();
    for (int node = 0; node < node_count; ++node) {
        const auto& st = node_stats[node];
        if (!st.present) continue;
        const std::string prefix = "cpu_fine_node" + std::to_string(node) + "_";
        out.numeric_fields[prefix + "threads"] = st.threads;
        out.numeric_fields[prefix + "wall_ms"] = st.wall_ms;
        out.numeric_fields[prefix + "sum_thread_ms"] = st.sum_thread_ms;
        out.numeric_fields[prefix + "max_thread_ms"] = st.max_thread_ms;
        out.numeric_fields[prefix + "tasks"] = static_cast<double>(st.tasks);
        out.numeric_fields[prefix + "qrefs"] = static_cast<double>(st.query_refs);
        out.numeric_fields[prefix + "vectors"] = static_cast<double>(st.vectors);
        out.numeric_fields[prefix + "fmas"] = static_cast<double>(st.fmas);
        max_wall = std::max(max_wall, st.wall_ms);
        min_wall = std::min(min_wall, st.wall_ms);
        max_fmas = std::max(max_fmas, st.fmas);
        min_fmas = std::min(min_fmas, st.fmas);
    }
    if (min_wall == std::numeric_limits<double>::max()) min_wall = 0.0;
    if (min_fmas == std::numeric_limits<long long>::max()) min_fmas = 0;
    out.numeric_fields["cpu_fine_numa_wall_imbalance"] =
        min_wall > 0.0 ? max_wall / min_wall : 0.0;
    out.numeric_fields["cpu_fine_numa_fma_imbalance"] =
        min_fmas > 0 ? static_cast<double>(max_fmas) / static_cast<double>(min_fmas) : 0.0;

    const double fine_vectors = getOrDefault(out.numeric_fields, "cpu_fine_candidate_vectors", 0.0);
    out.numeric_fields["cpu_fine_vectors_per_ms"] = out.cpu_fine_ms > 0.0 ? fine_vectors / out.cpu_fine_ms : 0.0;
    out.numeric_fields["cpu_fine_vectors_per_s"] = out.cpu_fine_ms > 0.0 ? fine_vectors * 1000.0 / out.cpu_fine_ms : 0.0;
    const double qps = (out.avg_batch_time_ms > 0.0)
        ? (1000.0 * static_cast<double>(arg_.query_batch_size) / out.avg_batch_time_ms)
        : 0.0;
    if (qps > 0.0) {
        out.numeric_fields["qps"] = qps;
        std::cout << "[SearchBenchmark] avg_batch_ms=" << out.avg_batch_time_ms
                  << ", qps=" << qps
                  << ", query_batch=" << arg_.query_batch_size << std::endl;
    }
    return out;
}

void SearchBenchmark::writeResult(IVFSearchBenchmarkResult* out) const {
    if (out) {
        *out = result();
    }
}

float SearchBenchmark::computeRecall(
    const idx_t* gt, int n_gt,
    const idx_t* result, int n_query, int k_result) {
    return benchmark::compute_idx_intersection_recall(gt, n_gt, result, n_query, k_result, k_result);
}

bool SearchBenchmark::loadGroundTruth(
    const std::string& dataset_name,
    idx_t*& gt_data, float*& gt_distances, int& n_queries, int& k_gt) {
    gt_data = nullptr;
    gt_distances = nullptr;
    n_queries = 0;
    k_gt = 0;

    std::string dataset_name_norm = dataset_name;
    std::transform(dataset_name_norm.begin(), dataset_name_norm.end(), dataset_name_norm.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    if (dataset_name.empty() || dataset_name_norm == "DEFAULT") {
        std::cerr << "[SearchBenchmark] Invalid dataset name: " << dataset_name << std::endl;
        return false;
    }

    // 先检查是否是 SIFT 数据集，如果是则直接从 gnd 目录加载
    std::string name_lower = dataset_name;
    for (char& c : name_lower) c = std::tolower(c);
    if (name_lower.find("sift") != std::string::npos) {
        int* raw_gt = nullptr;
        if (dataset::SIFTDataset::load_ground_truth(dataset_name, &raw_gt, &gt_distances, n_queries, k_gt)) {
            promote_groundtruth_indices(raw_gt, gt_data, n_queries, k_gt);
            delete[] raw_gt;
            return true;
        }
        std::cerr << "[SearchBenchmark] Failed to load SIFT ground truth" << std::endl;
        return false;
    }

    if (name_lower.find("deep") != std::string::npos) {
        int* raw_gt = nullptr;
        if (dataset::DEEPDataset::load_ground_truth(
                dataset_name, &raw_gt, &gt_distances, n_queries, k_gt)) {
            promote_groundtruth_indices(raw_gt, gt_data, n_queries, k_gt);
            delete[] raw_gt;
            return true;
        }
        std::cerr << "[SearchBenchmark] Failed to load DEEP ground truth" << std::endl;
        return false;
    }

    if (name_lower.find("text") != std::string::npos) {
        int* raw_gt = nullptr;
        if (dataset::TEXTDataset::load_ground_truth(
                dataset_name, &raw_gt, &gt_distances, n_queries, k_gt)) {
            promote_groundtruth_indices(raw_gt, gt_data, n_queries, k_gt);
            delete[] raw_gt;
            return true;
        }
        std::cerr << "[SearchBenchmark] Failed to load TEXT ground truth" << std::endl;
        return false;
    }

    if (name_lower.find("spacev") != std::string::npos) {
        const dataset::DatasetDefaults defaults = dataset::dataset_defaults(dataset::DatasetFamily::SPACEV);
        const std::string idx_path = local_gt_path(defaults, dataset_name);
        int* raw_gt = nullptr;
        const bool loaded_idx = has_suffix(idx_path, ".ivecs")
            ? dataset::BinaryFormat::load_ivecs_to_host(idx_path, &raw_gt, n_queries, k_gt)
            : dataset::BinaryFormat::load_ibin_to_host(idx_path, &raw_gt, n_queries, k_gt);
        if (!loaded_idx) {
            std::cerr << "[SearchBenchmark] Failed to load SPACEV ground truth from " << idx_path << std::endl;
            return false;
        }
        promote_groundtruth_indices(raw_gt, gt_data, n_queries, k_gt);
        delete[] raw_gt;
        return true;
    }

    std::cerr << "[SearchBenchmark] Unsupported dataset for ground truth: " << dataset_name << std::endl;

    return false;
}

float SearchBenchmark::totalTimeMs() const {
    return static_cast<float>(record_.totalTimeMs());
}

float SearchBenchmark::avgTimeMs() const {
    return static_cast<float>(record_.avgSampleTimeMs(arg_.n_query, arg_.query_batch_size));
}

double SearchBenchmark::avgStageTimeMs(const std::string& name) const {
    return record_.avgStageTimeMs(name);
}

bool SearchBenchmark::appendCsvRow(
    const std::string& path,
    const std::vector<std::string>& columns,
    const std::unordered_map<std::string, double>& numeric_fields,
    const std::unordered_map<std::string, std::string>& string_fields) {
    const bool needs_header = [&]() {
        std::ifstream in(path);
        return !in.good() || in.peek() == std::ifstream::traits_type::eof();
    }();

    std::ofstream out(path, std::ios::app);
    if (!out.is_open()) {
        std::cerr << "[SearchBenchmark] Failed to open CSV for append: " << path << std::endl;
        return false;
    }

    if (needs_header) {
        for (size_t i = 0; i < columns.size(); ++i) {
            if (i) out << ',';
            out << columns[i];
        }
        out << '\n';
    }

    for (size_t i = 0; i < columns.size(); ++i) {
        if (i) out << ',';
        const auto& key = columns[i];
        auto sit = string_fields.find(key);
        if (sit != string_fields.end()) {
            out << sit->second;
            continue;
        }
        auto nit = numeric_fields.find(key);
        if (nit != numeric_fields.end()) {
            out << nit->second;
        }
    }
    out << '\n';
    return true;
}

bool SearchBenchmark::resetCsv(const std::string& path) {
    std::ofstream out(path, std::ios::trunc);
    if (!out.is_open()) {
        std::cerr << "[SearchBenchmark] Failed to reset CSV: " << path << std::endl;
        return false;
    }
    return true;
}

std::string SearchBenchmark::defaultAnnDataDir() {
    const char* v = std::getenv("ANN_BENCHMARKS_DATA_DIR");
    if (v && *v) return std::string(v);
    return "/data/raw_dataset";
}

} // namespace insituann
