#ifndef INSITUANN_TESTS_BENCHMARK_IVFFLAT_SEARCH_COMMON_CUH
#define INSITUANN_TESTS_BENCHMARK_IVFFLAT_SEARCH_COMMON_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda/utils/pch.h"
#include "cuda/search/ivfflat/ivfflat_search.cuh"
#include "cuda/dataset/dataset.cuh"
#include "cuda/dataset/common/binary_format.h"
#include "cuda/dataset/common/dataset_defaults.h"
#include "cuda/dataset/common/dataset_spec.h"
#include "cuda/dataset/common/cluster_cache.h"
#include "cuda/dataset/assignment_materializer.cuh"
#include "cuda/dataset/sift/sift_dataset.h"
#include "cuda/dataset/deep/deep_dataset.h"
#include "cuda/dataset/text/text_dataset.h"
#include "cuda/benchmark/search_benchmark.h"
#include "common/test_utils.cuh"
#include "common/params_macros.cuh"
#include "../common/benchmark_kmeans_common.cuh"
#include "search/kernels/fine/cpu_fine/dispatch/cpu_ivf_kernel_combos.h"
#include "cpu/cpu_utils.h"

namespace insituann::bench::ivfflat {

using namespace insituann::dataset;

enum class DatasetKind {
    Sift,
    Deep,
    Text,
    Spacev,
};

enum class NumaPolicy {
    Off,
    On,
};

enum class PipelineMode {
    Serial,
    Overlap,
};

struct NumaResolvedConfig {
    KMeansReorderPolicy reorder_policy;
    const char* cpu_fine_combo_name;
};

struct DatasetRuntime {
    DatasetKind kind;
    DatasetFamily family;
    const char* lower;
    const char* upper;
    std::string size_label;
    std::string data_root;
    int dim;
    int n_query;
    DistanceType dist;
    bool has_u8;
};

static bool dataset_uses_u8_fine(DatasetKind kind) {
    return kind == DatasetKind::Sift || kind == DatasetKind::Spacev;
}

struct Config {
    DatasetRuntime dataset;
    size_t n_vectors;
    int n_clusters;
    int n_probes;
    int topk;
    int query_batch_size;
    int kmeans_iters;
    bool use_minibatch;
    float train_sample_ratio;
    int train_max_samples;
    KMeansTrainStrategy train_strategy;
    int progressive_stage1_samples;
    int progressive_stage2_samples;
    int fast_ivf_train_samples;
    KMeansFinalAssignStrategy final_assign_strategy;
    bool cluster_only;
    NumaPolicy numa_policy;
    PipelineMode pipeline_mode;
};

struct LoadedQueries {
    float* fp32 = nullptr;
    uint8_t* u8 = nullptr;
    int n = 0;
    int dim = 0;
};

struct LoadedBase {
    float* fp32 = nullptr;
    size_t n = 0;
    int dim = 0;
};

enum class HostAllocationKind {
    Pinned,
    NewArray,
};

struct OfflineKMeansBase {
    float* fp32 = nullptr;
    size_t n = 0;
    int dim = 0;
    HostAllocationKind allocation = HostAllocationKind::NewArray;
};

static NumaPolicy parse_numa_policy_arg(const std::string& value) {
    if (value == "numa_off") return NumaPolicy::Off;
    if (value == "numa_on") return NumaPolicy::On;
    throw std::invalid_argument("unknown numa policy: " + value + " (expected numa_off|numa_on)");
}

static PipelineMode parse_pipeline_mode_arg(const std::string& value) {
    if (value == "serial" || value == "0") return PipelineMode::Serial;
    if (value == "overlap" || value == "pipeline" || value == "1") return PipelineMode::Overlap;
    throw std::invalid_argument("unknown pipeline mode: " + value + " (expected serial|overlap)");
}

static const char* numa_policy_tag(NumaPolicy policy) {
    return policy == NumaPolicy::On ? "numa_on" : "numa_off";
}

static const char* pipeline_mode_tag(PipelineMode mode) {
    return mode == PipelineMode::Overlap ? "overlap" : "serial";
}

static std::vector<int> parse_int_csv_arg(const std::string& value, const std::vector<int>& defaults) {
    if (value.empty() || value == "default" || value == "all") return defaults;
    std::vector<int> out;
    size_t pos = 0;
    while (pos <= value.size()) {
        size_t comma = value.find(',', pos);
        std::string token = value.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!token.empty()) out.push_back(std::stoi(token));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out.empty() ? defaults : out;
}

static DatasetRuntime make_dataset_runtime(DatasetKind kind, const std::string& size_label) {
    DatasetFamily family = DatasetFamily::SIFT;
    const char* lower = "sift";
    const char* upper = "SIFT";
    switch (kind) {
        case DatasetKind::Sift:
            family = DatasetFamily::SIFT;
            lower = "sift";
            upper = "SIFT";
            break;
        case DatasetKind::Deep:
            family = DatasetFamily::DEEP;
            lower = "deep";
            upper = "DEEP";
            break;
        case DatasetKind::Text:
            family = DatasetFamily::TEXT;
            lower = "text";
            upper = "TEXT";
            break;
        case DatasetKind::Spacev:
            family = DatasetFamily::SPACEV;
            lower = "spacev";
            upper = "SPACEV";
            break;
    }
    const DatasetDefaults defaults = dataset_defaults(family);
    return {kind, family, lower, upper, parse_dataset_size_label(size_label), defaults.root_dir,
            defaults.dim, defaults.default_n_query, defaults.metric, dataset_uses_u8_fine(kind)};
}

static std::string require_env_path(const std::string& name) {
    const char* value = std::getenv(name.c_str());
    if (!value || value[0] == '\0') {
        throw std::runtime_error("missing required dataset path env: " + name + " (source scripts/env/local_paths.sh)");
    }
    return std::string(value);
}

static std::string size_env_suffix(const std::string& size_label) {
    std::string suffix = size_label;
    std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return suffix == "1000M" ? "1B" : suffix;
}

static std::string dataset_env_prefix(const DatasetRuntime& ds) {
    return std::string("INSITUANN_") + ds.upper;
}

static std::string base_path(const DatasetRuntime& ds) {
    if (ds.kind == DatasetKind::Sift) return SIFTDataset::base_path(ds.size_label, ds.data_root);
    return require_env_path(dataset_env_prefix(ds) + "_BASE_" + size_env_suffix(ds.size_label));
}

static std::string query_path(const DatasetRuntime& ds) {
    if (ds.kind == DatasetKind::Sift) return SIFTDataset::query_path(ds.data_root);
    return require_env_path(dataset_env_prefix(ds) + "_QUERY");
}

static void free_dataset_buffer(const DatasetRuntime& ds, void* ptr) {
    if (!ptr) return;
    if (ds.kind == DatasetKind::Sift) SIFTDataset::free_pinned(ptr);
    else if (ds.kind == DatasetKind::Deep) DEEPDataset::free_pinned(ptr);
    else if (ds.kind == DatasetKind::Text) TEXTDataset::free_pinned(ptr);
    else BinaryFormat::free_pinned(ptr);
}

static DatasetInfo load_header_u8bin_as_float_pinned(
    const std::string& filepath,
    float** h_data,
    size_t n_max) {
    const DatasetInfo info = BinaryFormat::read_header_ibin(filepath);
    const size_t n = n_max > 0 ? std::min(n_max, info.n) : info.n;
    const size_t data_bytes = n * (size_t)info.dim * sizeof(float);
    *h_data = static_cast<float*>(BinaryFormat::allocate_pinned(data_bytes));
    const size_t got = BinaryFormat::load_header_u8bin_chunk(filepath, *h_data, 0, n);
    if (got != n) {
        BinaryFormat::free_pinned(*h_data);
        *h_data = nullptr;
        throw std::runtime_error("short read from header-u8bin: " + filepath);
    }
    return {n, info.dim, data_bytes};
}

static DatasetInfo load_u8_vectors_as_float_pinned(
    const std::string& filepath,
    float** h_data,
    size_t n_max) {
    if (BinaryFormat::is_header_u8bin(filepath)) {
        return load_header_u8bin_as_float_pinned(filepath, h_data, n_max);
    }
    return BinaryFormat::load_bvecs_pinned(filepath, h_data, n_max);
}

static DatasetInfo load_header_u8bin_pinned(
    const std::string& filepath,
    uint8_t** h_data,
    size_t n_max) {
    const DatasetInfo info = BinaryFormat::read_header_ibin(filepath);
    const size_t n = n_max > 0 ? std::min(n_max, info.n) : info.n;
    const size_t data_bytes = n * (size_t)info.dim * sizeof(uint8_t);
    *h_data = static_cast<uint8_t*>(BinaryFormat::allocate_pinned(data_bytes));

    FILE* f = std::fopen(filepath.c_str(), "rb");
    if (!f) {
        BinaryFormat::free_pinned(*h_data);
        *h_data = nullptr;
        throw std::runtime_error("Cannot open header-u8bin: " + filepath);
    }
    if (std::fseek(f, 8, SEEK_SET) != 0 || std::fread(*h_data, 1, data_bytes, f) != data_bytes) {
        std::fclose(f);
        BinaryFormat::free_pinned(*h_data);
        *h_data = nullptr;
        throw std::runtime_error("short u8 read from header-u8bin: " + filepath);
    }
    std::fclose(f);
    return {n, info.dim, data_bytes};
}

static DatasetInfo load_u8_vectors_pinned(
    const std::string& filepath,
    uint8_t** h_data,
    size_t n_max) {
    if (BinaryFormat::is_header_u8bin(filepath)) {
        return load_header_u8bin_pinned(filepath, h_data, n_max);
    }
    return BinaryFormat::load_bvecs_pinned_u8(filepath, h_data, n_max);
}

static LoadedQueries load_queries(const DatasetRuntime& ds) {
    LoadedQueries out;
    if (ds.kind == DatasetKind::Sift) {
        auto info = SIFTDataset::load_bvecs_pinned(query_path(ds), &out.fp32, ds.n_query);
        uint8_t* h_u8 = nullptr;
        auto u8_info = SIFTDataset::load_bvecs_u8_pinned(query_path(ds), &h_u8, ds.n_query);
        out.u8 = h_u8;
        out.n = (int)std::min((size_t)ds.n_query, info.n);
        out.dim = info.dim;
        if (u8_info.dim != info.dim || u8_info.n < info.n) {
            throw std::runtime_error("SIFT query u8/fp32 mismatch");
        }
        return out;
    }
    if (ds.kind == DatasetKind::Deep) {
        auto info = DEEPDataset::load_fbin_pinned(query_path(ds), &out.fp32, ds.n_query);
        out.n = (int)std::min((size_t)ds.n_query, info.n);
        out.dim = info.dim;
        return out;
    }
    if (ds.kind == DatasetKind::Text) {
        auto info = TEXTDataset::load_fbin_pinned(query_path(ds), &out.fp32, ds.n_query);
        out.n = (int)std::min((size_t)ds.n_query, info.n);
        out.dim = info.dim;
        return out;
    }
    auto info = load_u8_vectors_as_float_pinned(query_path(ds), &out.fp32, ds.n_query);
    uint8_t* h_u8 = nullptr;
    auto u8_info = load_u8_vectors_pinned(query_path(ds), &h_u8, ds.n_query);
    out.u8 = h_u8;
    out.n = (int)std::min((size_t)ds.n_query, info.n);
    out.dim = info.dim;
    if (u8_info.dim != info.dim || u8_info.n < info.n) {
        throw std::runtime_error("u8 query/fp32 query mismatch for dataset: " + std::string(ds.lower));
    }
    return out;
}

static size_t load_limit_vectors(const DatasetRuntime& ds) {
    if (ds.size_label == "1B") return 0;
    return parse_dataset_size(ds.size_label);
}

static LoadedBase load_base(const DatasetRuntime& ds, size_t n_vectors) {
    LoadedBase out;
    if (ds.kind == DatasetKind::Sift) {
        auto info = SIFTDataset::load_bvecs_pinned(base_path(ds), &out.fp32, n_vectors);
        out.n = info.n;
        out.dim = info.dim;
        return out;
    }
    if (ds.kind == DatasetKind::Deep) {
        auto info = DEEPDataset::load_fbin_pinned(base_path(ds), &out.fp32, n_vectors);
        out.n = info.n;
        out.dim = info.dim;
        return out;
    }
    if (ds.kind == DatasetKind::Text) {
        auto info = TEXTDataset::load_fbin_pinned(base_path(ds), &out.fp32, n_vectors);
        out.n = info.n;
        out.dim = info.dim;
        return out;
    }
    auto info = load_u8_vectors_as_float_pinned(base_path(ds), &out.fp32, n_vectors);
    out.n = info.n;
    out.dim = info.dim;
    return out;
}

static insituann::dataset::DatasetInfo load_header_u8bin_as_float_pageable(
    const std::string& filepath,
    float** h_data,
    size_t n_max)
{
    const DatasetInfo info = BinaryFormat::read_header_ibin(filepath);
    const size_t n = n_max > 0 ? std::min(n_max, info.n) : info.n;
    const size_t values = n * (size_t)info.dim;
    *h_data = new float[values];
    try {
        const size_t got = BinaryFormat::load_header_u8bin_chunk(filepath, *h_data, 0, n);
        if (got != n) throw std::runtime_error("short read from header-u8bin: " + filepath);
    } catch (...) {
        delete[] *h_data;
        *h_data = nullptr;
        throw;
    }
    return {n, info.dim, values * sizeof(float)};
}

static OfflineKMeansBase load_base_for_offline_kmeans(const DatasetRuntime& ds, size_t n_vectors) {
    OfflineKMeansBase out;
    const std::string path = base_path(ds);
    if (ds.kind == DatasetKind::Sift) {
        int n = 0;
        int dim = 0;
        if (!BinaryFormat::load_bvecs_to_host(path, &out.fp32, n, dim)) {
            throw std::runtime_error("failed to load SIFT base for offline kmeans: " + path);
        }
        out.n = (size_t)n;
        out.dim = dim;
        out.allocation = HostAllocationKind::NewArray;
        return out;
    }
    if (ds.kind == DatasetKind::Deep || ds.kind == DatasetKind::Text) {
        int n = 0;
        int dim = 0;
        if (!BinaryFormat::load_fbin_to_host(path, &out.fp32, n, dim, n_vectors)) {
            throw std::runtime_error("failed to load fbin base for offline kmeans: " + path);
        }
        out.n = (size_t)n;
        out.dim = dim;
        out.allocation = HostAllocationKind::NewArray;
        return out;
    }
    if (BinaryFormat::is_header_u8bin(path)) {
        auto info = load_header_u8bin_as_float_pageable(path, &out.fp32, n_vectors);
        out.n = info.n;
        out.dim = info.dim;
        out.allocation = HostAllocationKind::NewArray;
        return out;
    }
    int n = 0;
    int dim = 0;
    if (!BinaryFormat::load_bvecs_to_host(path, &out.fp32, n, dim)) {
        throw std::runtime_error("failed to load u8 base for offline kmeans: " + path);
    }
    out.n = (size_t)n;
    out.dim = dim;
    out.allocation = HostAllocationKind::NewArray;
    return out;
}

static void free_offline_kmeans_base(OfflineKMeansBase& base) {
    if (!base.fp32) return;
    if (base.allocation == HostAllocationKind::Pinned) BinaryFormat::free_pinned(base.fp32);
    else delete[] base.fp32;
    base = {};
}

static NumaResolvedConfig resolve_numa_config(const Config& cfg) {
    if (dataset_uses_u8_fine(cfg.dataset.kind)) {
        if (cfg.numa_policy == NumaPolicy::On) {
            return {KMeansReorderPolicy::NumaFirstTouch, "u8_cluster_dynamic_numa"};
        }
        return {KMeansReorderPolicy::Standard, "u8_cluster_dynamic"};
    }
    if (cfg.numa_policy == NumaPolicy::On) {
        return {KMeansReorderPolicy::NumaFirstTouch, "fp32_avx_cluster_dynamic_numa"};
    }
    return {KMeansReorderPolicy::Standard, "fp32_avx_cluster_dynamic"};
}


static insituann::bench::kmeans_common::BenchmarkKMeansConfig make_benchmark_kmeans_config(
    const Config& cfg,
    KMeansReorderPolicy reorder_policy)
{
    insituann::bench::kmeans_common::BenchmarkKMeansConfig out;
    out.kmeans_iters = cfg.kmeans_iters;
    out.use_minibatch = cfg.use_minibatch;
    out.train_sample_ratio = cfg.train_sample_ratio;
    out.train_max_samples = cfg.train_max_samples;
    out.train_strategy = cfg.train_strategy;
    out.progressive_stage1_samples = cfg.progressive_stage1_samples;
    out.progressive_stage2_samples = cfg.progressive_stage2_samples;
    out.fast_ivf_train_samples = cfg.fast_ivf_train_samples;
    out.final_assign_strategy = cfg.final_assign_strategy;
    out.cluster_only = cfg.cluster_only;
    out.reorder_policy = reorder_policy;
    return out;
}

#include "ivfflat_dataset_prepare.cuh"

static void append_metrics_csv_row(const std::string& path, const std::vector<double>& r) {
    std::vector<std::string> columns;
    std::unordered_map<std::string, double> row;
    auto add = [&](const std::string& name, double value) {
        columns.push_back(name);
        row[name] = value;
    };
    add("pass_rate", r.size() > 0 ? r[0] : 0.0);
    add("n_vectors", r.size() > 1 ? r[1] : 0.0);
    add("dim", r.size() > 2 ? r[2] : 0.0);
    add("n_clusters", r.size() > 3 ? r[3] : 0.0);
    add("n_query", r.size() > 4 ? r[4] : 0.0);
    add("batch_size", r.size() > 5 ? r[5] : 0.0);
    add("n_probes", r.size() > 6 ? r[6] : 0.0);
    add("topk", r.size() > 7 ? r[7] : 0.0);
    add("pipeline_overlap", r.size() > 8 ? r[8] : 0.0);
    add("load_data_ms", r.size() > 9 ? r[9] : 0.0);
    add("load_base_ms", r.size() > 10 ? r[10] : 0.0);
    add("kmeans_ms", r.size() > 11 ? r[11] : 0.0);
    add("cpu_ms", r.size() > 12 ? r[12] : 0.0);
    add("gpu_ms", r.size() > 13 ? r[13] : 0.0);
    add("query_preprocess_ms", r.size() > 14 ? r[14] : 0.0);
    add("coarse_search_ms", r.size() > 15 ? r[15] : 0.0);
    add("probe_metadata_ms", r.size() > 16 ? r[16] : 0.0);
    add("cpu_fine_ms", r.size() > 17 ? r[17] : 0.0);
    add("cpu_fine_candidate_vectors", r.size() > 18 ? r[18] : 0.0);
    add("cpu_fine_avg_candidates_per_query", r.size() > 19 ? r[19] : 0.0);
    add("cpu_fine_max_candidates_per_query", r.size() > 20 ? r[20] : 0.0);
    add("cpu_fine_max_probe_list_size", r.size() > 21 ? r[21] : 0.0);
    add("speedup", r.size() > 22 ? r[22] : 0.0);
    add("recall", r.size() > 23 ? r[23] : 0.0);
    add("cpu_gpu_match", r.size() > 24 ? r[24] : 0.0);
    add("duplicates", r.size() > 25 ? r[25] : 0.0);
    add("peak_rss_kb", r.size() > 26 ? r[26] : 0.0);
    add("kmeans_reorder_policy", r.size() > 27 ? r[27] : 0.0);
    const char* detail_names[] = {
        "stage_total_ms", "query_preprocess_pct", "coarse_search_pct", "probe_metadata_pct", "cpu_fine_pct",
        "e2e_ms", "load_data_pct", "load_base_pct", "kmeans_pct", "search_pct",
        "cpu_fine_vectors_per_ms", "cpu_fine_vectors_per_s", "coarse_stage1_ms", "coarse_gemm_ms",
        "coarse_topk_ms", "coarse_d2h_ms", "cpu_fine_query_prepare_ms", "cpu_fine_metadata_build_ms",
        "cpu_fine_scratch_clear_ms", "cpu_fine_task_build_ms", "cpu_fine_scan_ms", "cpu_fine_merge_ms",
        "cpu_fine_runner_ms", "cpu_fine_id_map_ms", "cpu_fine_numa_nodes", "cpu_fine_numa_wall_imbalance",
        "cpu_fine_numa_fma_imbalance"
    };
    for (size_t i = 0; i < sizeof(detail_names) / sizeof(detail_names[0]); ++i) {
        add(detail_names[i], r.size() > 28 + i ? r[28 + i] : 0.0);
    }
    int base = 55;
    for (int node = 0; node < 2; ++node) {
        const std::string pfx = "cpu_fine_node" + std::to_string(node) + "_";
        add(pfx + "threads", r.size() > (size_t)(base + 0) ? r[base + 0] : 0.0);
        add(pfx + "wall_ms", r.size() > (size_t)(base + 1) ? r[base + 1] : 0.0);
        add(pfx + "sum_thread_ms", r.size() > (size_t)(base + 2) ? r[base + 2] : 0.0);
        add(pfx + "max_thread_ms", r.size() > (size_t)(base + 3) ? r[base + 3] : 0.0);
        add(pfx + "tasks", r.size() > (size_t)(base + 4) ? r[base + 4] : 0.0);
        add(pfx + "qrefs", r.size() > (size_t)(base + 5) ? r[base + 5] : 0.0);
        add(pfx + "vectors", r.size() > (size_t)(base + 6) ? r[base + 6] : 0.0);
        add(pfx + "fmas", r.size() > (size_t)(base + 7) ? r[base + 7] : 0.0);
        base += 8;
    }
    add("probe_metadata_compact", r.size() > 71 ? r[71] : 0.0);
    add("probe_metadata_d2h_ms", r.size() > 72 ? r[72] : 0.0);
    SearchBenchmark::appendCsvRow(path, columns, row);
}

static std::vector<double> make_search_row(
    const Config& cfg,
    int actual_n_query,
    size_t n_total_vectors,
    double load_data_ms,
    double load_base_ms,
    double kmeans_ms,
    ClusterDataset& dataset,
    const LoadedQueries& queries) {
    idx_t* h_topk_idx = static_cast<idx_t*>(std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(idx_t)));
    float* h_topk_dist = static_cast<float*>(std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(float)));
    int* h_coarse_idx = static_cast<int*>(std::aligned_alloc(64, (size_t)actual_n_query * cfg.n_probes * sizeof(int)));
    if (!h_topk_idx || !h_topk_dist || !h_coarse_idx) throw std::bad_alloc();

    const auto dataset_spec = make_dataset_spec(cfg.dataset.family, cfg.dataset.size_label, cfg.dataset.dim, cfg.dataset.dist);
    const std::string dataset_name = benchmark_dataset_name(dataset_spec);
    const NumaResolvedConfig numa = resolve_numa_config(cfg);
    IVFSearchBenchmarkResult search_benchmark;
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
        cfg.topk,
        (int)cfg.dataset.dist,
        cfg.query_batch_size,
        false,
        h_topk_idx,
        h_topk_dist,
        h_coarse_idx,
        dataset_name.c_str(),
        dataset.vector_l2_norm,
        queries.u8,
        dataset.get_row_major_u8(),
        IVF_SEARCH_BENCHMARK_FULL,
        &search_benchmark,
        numa.cpu_fine_combo_name,
        dataset.get_aosoa_fp32(),
        dataset.get_aosoa_offsets(),
        dataset.get_aosoa_tile() > 0 ? dataset.get_aosoa_tile() : 16,
        cfg.pipeline_mode == PipelineMode::Overlap);

    auto benchmark_field = [&](const std::string& key) -> double {
        auto it = search_benchmark.numeric_fields.find(key);
        return it != search_benchmark.numeric_fields.end() ? it->second : 0.0;
    };

    bool has_duplicates = false;
    for (int q = 0; q < actual_n_query && !has_duplicates; ++q) {
        std::set<idx_t> seen;
        for (int k = 0; k < cfg.topk; ++k) {
            idx_t v = h_topk_idx[(size_t)q * cfg.topk + k];
            if (!seen.insert(v).second) {
                has_duplicates = true;
                break;
            }
        }
    }

    std::free(h_topk_idx);
    std::free(h_topk_dist);
    std::free(h_coarse_idx);

    std::vector<double> row = {
        has_duplicates ? 0.0 : 1.0,
        (double)cfg.n_vectors,
        (double)cfg.dataset.dim,
        (double)cfg.n_clusters,
        (double)cfg.dataset.n_query,
        (double)cfg.query_batch_size,
        (double)cfg.n_probes,
        (double)cfg.topk,
        cfg.pipeline_mode == PipelineMode::Overlap ? 1.0 : 0.0,
        load_data_ms,
        load_base_ms,
        kmeans_ms,
        0.0,
        search_benchmark.avg_batch_time_ms,
        search_benchmark.query_preprocess_ms,
        search_benchmark.coarse_search_ms,
        search_benchmark.probe_metadata_ms,
        search_benchmark.cpu_fine_ms,
        benchmark_field("cpu_fine_candidate_vectors"),
        benchmark_field("cpu_fine_avg_candidates_per_query"),
        benchmark_field("cpu_fine_max_candidates_per_query"),
        benchmark_field("cpu_fine_max_probe_list_size"),
        0.0,
        search_benchmark.recall_at_10,
        0.0,
        has_duplicates ? 1.0 : 0.0,
        benchmark_field("peak_rss_kb"),
        numa.reorder_policy == KMeansReorderPolicy::NumaFirstTouch ? 1.0 : 0.0
    };

    const double e2e_ms = load_data_ms + load_base_ms + kmeans_ms + search_benchmark.avg_batch_time_ms;
    row.push_back(benchmark_field("stage_total_ms"));
    row.push_back(benchmark_field("query_preprocess_pct"));
    row.push_back(benchmark_field("coarse_search_pct"));
    row.push_back(benchmark_field("probe_metadata_pct"));
    row.push_back(benchmark_field("cpu_fine_pct"));
    row.push_back(e2e_ms);
    row.push_back(e2e_ms > 0.0 ? load_data_ms / e2e_ms : 0.0);
    row.push_back(e2e_ms > 0.0 ? load_base_ms / e2e_ms : 0.0);
    row.push_back(e2e_ms > 0.0 ? kmeans_ms / e2e_ms : 0.0);
    row.push_back(e2e_ms > 0.0 ? search_benchmark.avg_batch_time_ms / e2e_ms : 0.0);
    row.push_back(benchmark_field("cpu_fine_vectors_per_ms"));
    row.push_back(benchmark_field("cpu_fine_vectors_per_s"));
    row.push_back(benchmark_field("coarse_stage1_ms"));
    row.push_back(benchmark_field("coarse_gemm_ms"));
    row.push_back(benchmark_field("coarse_topk_ms"));
    row.push_back(benchmark_field("coarse_d2h_ms"));
    row.push_back(benchmark_field("cpu_fine_query_prepare_ms"));
    row.push_back(benchmark_field("cpu_fine_metadata_build_ms"));
    row.push_back(benchmark_field("cpu_fine_scratch_clear_ms"));
    row.push_back(benchmark_field("cpu_fine_task_build_ms"));
    row.push_back(benchmark_field("cpu_fine_scan_ms"));
    row.push_back(benchmark_field("cpu_fine_merge_ms"));
    row.push_back(benchmark_field("cpu_fine_runner_ms"));
    row.push_back(benchmark_field("cpu_fine_id_map_ms"));
    row.push_back(benchmark_field("cpu_fine_numa_nodes"));
    row.push_back(benchmark_field("cpu_fine_numa_wall_imbalance"));
    row.push_back(benchmark_field("cpu_fine_numa_fma_imbalance"));
    for (int node = 0; node < 2; ++node) {
        const std::string pfx = "cpu_fine_node" + std::to_string(node) + "_";
        row.push_back(benchmark_field(pfx + "threads"));
        row.push_back(benchmark_field(pfx + "wall_ms"));
        row.push_back(benchmark_field(pfx + "sum_thread_ms"));
        row.push_back(benchmark_field(pfx + "max_thread_ms"));
        row.push_back(benchmark_field(pfx + "tasks"));
        row.push_back(benchmark_field(pfx + "qrefs"));
        row.push_back(benchmark_field(pfx + "vectors"));
        row.push_back(benchmark_field(pfx + "fmas"));
    }
    row.push_back(benchmark_field("probe_metadata_compact"));
    row.push_back(benchmark_field("probe_metadata_d2h_ms"));
    return row;
}

static int run_io_check(DatasetKind kind, const std::string& size_label) {
    DatasetRuntime ds = make_dataset_runtime(kind, size_label);
    LoadedQueries q = load_queries(ds);
    LoadedBase b = load_base(ds, load_limit_vectors(ds));
    std::cout << "[IO] " << ds.upper << ds.size_label << " data_root=" << ds.data_root << std::endl;
    std::cout << "[IO] query n=" << q.n << " dim=" << q.dim << std::endl;
    std::cout << "[IO] base n=" << b.n << " dim=" << b.dim << std::endl;
    free_dataset_buffer(ds, q.fp32);
    free_dataset_buffer(ds, q.u8);
    free_dataset_buffer(ds, b.fp32);
    return 0;
}


static DatasetKind parse_dataset_kind_arg(const std::string& value) {
    if (value == "sift" || value == "sift100m" || value == "sift1b") return DatasetKind::Sift;
    if (value == "deep" || value == "deep100m" || value == "deep1b") return DatasetKind::Deep;
    if (value == "text" || value == "text100m" || value == "text1b") return DatasetKind::Text;
    if (value == "spacev" || value == "spacev100m" || value == "spacev1b") return DatasetKind::Spacev;
    throw std::invalid_argument("unknown dataset: " + value + " (expected sift|deep|text|spacev)");
}

static int run_benchmark(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0]
                  << " <dataset> [size nlist topk train_strategy train_arg final_assign kmeans_iters cluster_mode numa batches nprobes pipeline]"
                  << std::endl;
        return 2;
    }

    if (std::string(argv[1]) == "--io-only") {
        if (argc < 3) {
            std::cerr << "usage: " << argv[0] << " --io-only <dataset> [size]" << std::endl;
            return 2;
        }
        DatasetKind io_kind = parse_dataset_kind_arg(argv[2]);
        return run_io_check(io_kind, argc > 3 ? argv[3] : "100M");
    }

    cudaSetDevice(0);
    (void)cudaGetLastError();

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
    if (argc > 9) {
        cfg.cluster_only = insituann::bench::kmeans_common::parse_cluster_only_arg(argv[9]);
    }
    if (argc > 10) cfg.numa_policy = parse_numa_policy_arg(argv[10]);
    if (argc > 13) cfg.pipeline_mode = parse_pipeline_mode_arg(argv[13]);
    cfg.use_minibatch = cfg.train_strategy == KMeansTrainStrategy::MiniBatch;

    const char* csv_env = std::getenv("INSITUANN_IVFFLAT_METRICS_CSV");
    const std::string csv_path = (csv_env && csv_env[0] != '\0')
        ? std::string(csv_env)
        : "ivfflat_search_" + std::string(cfg.dataset.lower) + "_" + cfg.dataset.size_label + "_metrics.csv";
    SearchBenchmark::resetCsv(csv_path);

    if (!QUIET) {
        COUT_ENDL("========================================");
        COUT_VAL("IVF-Flat Search on ", cfg.dataset.upper, " Dataset");
        if (cfg.n_vectors == 0) {
            COUT_VAL("size=", cfg.dataset.size_label, " n_vectors=full-file");
        } else {
            COUT_VAL("size=", cfg.dataset.size_label, " n_vectors=", cfg.n_vectors);
        }
        COUT_VAL("n_clusters=", cfg.n_clusters, " topk=", cfg.topk);
        COUT_VAL("numa_policy=", numa_policy_tag(cfg.numa_policy), " pipeline=", pipeline_mode_tag(cfg.pipeline_mode));
        COUT_VAL("kmeans_strategy=", kmeans_train_strategy_tag(cfg.train_strategy));
    }

    if (argc > 3) {
        insituann::test_params::set_cli_override("n_clusters", cfg.n_clusters);
    }

    PARAM(n_clusters, (131072)) {
        cfg.n_clusters = n_clusters;
        LoadedQueries queries;
        size_t base_n = 0;
        double load_data_ms = 0.0;
        double load_base_ms = 0.0;
        double kmeans_ms = 0.0;
        float kmeans_objective = 0.0f;

        {
            auto t0 = std::chrono::high_resolution_clock::now();
            queries = load_queries(cfg.dataset);
            auto t1 = std::chrono::high_resolution_clock::now();
            load_data_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (queries.dim != cfg.dataset.dim) {
                throw std::runtime_error(std::string(cfg.dataset.upper) + " query dim mismatch");
            }
        }
        ClusterDataset dataset;
        const auto dataset_spec = make_dataset_spec(cfg.dataset.family, cfg.dataset.size_label, cfg.dataset.dim, cfg.dataset.dist);
        const NumaResolvedConfig numa = resolve_numa_config(cfg);
        PreparedClusterDataset prepared = prepare_cluster_dataset_for_search(dataset, cfg, numa, dataset_spec);
        base_n = prepared.base_n;
        load_base_ms = prepared.load_base_ms;
        kmeans_ms = prepared.kmeans_ms;
        kmeans_objective = prepared.kmeans_objective;

        if (!QUIET) {
            COUT_VAL("Cluster config: n_clusters=", cfg.n_clusters, " objective=", kmeans_objective,
                     " cache_hit=", prepared.cache_hit ? 1 : 0);
        }

        if (!cfg.cluster_only) {
            const std::vector<int> default_batch_size_values = {8, 32, 256, 2048};
            const std::vector<int> default_nprobe_values = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512};
            const std::vector<int> batch_size_values = parse_int_csv_arg(argc > 11 ? argv[11] : "", default_batch_size_values);
            const std::vector<int> nprobe_values = parse_int_csv_arg(argc > 12 ? argv[12] : "", default_nprobe_values);
            constexpr int kSearchRepeatsPerPoint = 3;
            for (int batch_size : batch_size_values) {
                cfg.query_batch_size = std::min(batch_size, cfg.dataset.n_query);
                for (int nprobe : nprobe_values) {
                    cfg.n_probes = std::min(nprobe, cfg.n_clusters);
                    std::vector<double> best_row;
                    double best_qps = -1.0;
                    for (int repeat = 0; repeat < kSearchRepeatsPerPoint; ++repeat) {
                        if (!QUIET) {
                            COUT_VAL("Running ", cfg.dataset.upper, " repeat=", repeat + 1,
                                     "/", kSearchRepeatsPerPoint,
                                     " batch_size=", cfg.query_batch_size,
                                     " n_probes=", cfg.n_probes);
                        }
                        const auto row = make_search_row(cfg, queries.n, base_n, load_data_ms, load_base_ms, kmeans_ms, dataset, queries);
                        const double gpu_ms = row.size() > 13 ? row[13] : 0.0;
                        const double qps = gpu_ms > 0.0 ? (1000.0 * (double)cfg.query_batch_size / gpu_ms) : -1.0;
                        if (qps > best_qps) {
                            best_qps = qps;
                            best_row = row;
                        }
                    }
                    append_metrics_csv_row(csv_path, best_row);
                }
            }
        }

        dataset.release();
        free_dataset_buffer(cfg.dataset, queries.fp32);
        free_dataset_buffer(cfg.dataset, queries.u8);
    }

    cudaDeviceSynchronize();
    (void)cudaGetLastError();
    if (!QUIET) {
        COUT_ENDL("CSV exported: ", csv_path);
        COUT_ENDL(cfg.dataset.upper, cfg.dataset.size_label, " IVF-Flat Search tests completed!");
    }
    return 0;
}

}  // namespace insituann::bench::ivfflat

#endif  // INSITUANN_TESTS_BENCHMARK_IVFFLAT_SEARCH_COMMON_CUH
