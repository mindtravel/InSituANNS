#ifndef INSITUANN_TESTS_BENCHMARK_IVFPQ_DATASET_PREPARE_CUH
#define INSITUANN_TESTS_BENCHMARK_IVFPQ_DATASET_PREPARE_CUH

struct OfflinePqBase {
    float* fp32 = nullptr;
    size_t n = 0;
    int dim = 0;
};

inline std::string lower(std::string s) {
    return insituann::dataset::to_lower_ascii(std::move(s));
}

inline int pq_m_for_dataset(DatasetFamily family, const std::string& size_label, int dim) {
    (void)dim;
    switch (family) {
        case DatasetFamily::SIFT:
            return size_label == "100M" ? 32 : 16;
        case DatasetFamily::DEEP:
            return size_label == "100M" ? 32 : 16;
        case DatasetFamily::TEXT: return 25;
        case DatasetFamily::SPACEV:
            return size_label == "100M" ? 50 : 20;
    }
    throw std::invalid_argument("IVFPQ benchmark has no default pq_M for this dataset");
}

inline int resolve_pq_m(DatasetFamily family, const std::string& size_label, int dim) {
    const char* env = std::getenv("INSITUANN_IVFPQ_PQ_M");
    if (env && env[0] != '\0') {
        const int pq_m = std::stoi(env);
        if (pq_m <= 0 || dim % pq_m != 0) {
            throw std::invalid_argument("INSITUANN_IVFPQ_PQ_M must be positive and divide dim");
        }
        return pq_m;
    }
    return pq_m_for_dataset(family, size_label, dim);
}

inline int resolve_pq_max_gpus() {
    const char* env = std::getenv("INSITUANN_IVFPQ_PQ_MAX_GPUS");
    if (!env || env[0] == '\0') return 8;
    const int max_gpus = std::stoi(env);
    if (max_gpus <= 0) {
        throw std::invalid_argument("INSITUANN_IVFPQ_PQ_MAX_GPUS must be positive");
    }
    return max_gpus;
}

inline bool has_u8_fine(DatasetFamily family) {
    return family == DatasetFamily::SIFT || family == DatasetFamily::SPACEV;
}

inline std::string dataset_env_prefix(DatasetFamily family) {
    return std::string("INSITUANN_") + insituann::dataset::dataset_family_upper(family);
}

inline std::string size_env_suffix(std::string size_label) {
    std::transform(size_label.begin(), size_label.end(), size_label.begin(), [](unsigned char c) {
        return (char)std::toupper(c);
    });
    return size_label == "1000M" ? std::string("1B") : size_label;
}

inline std::string env_path_or_empty(const std::string& name) {
    const char* value = std::getenv(name.c_str());
    return (value && value[0] != '\0') ? std::string(value) : std::string();
}

inline std::string base_path_for_size(
    DatasetFamily family,
    const DatasetDefaults& defaults,
    const std::string& size_label)
{
    const std::string env_name = dataset_env_prefix(family) + "_BASE_" + size_env_suffix(size_label);
    std::string path = env_path_or_empty(env_name);
    if (!path.empty()) return path;
    if (family == DatasetFamily::SIFT) {
        return SIFTDataset::base_path(size_label, defaults.root_dir);
    }
    if (size_env_suffix(size_label) == "1B") return defaults.base_path;
    throw std::runtime_error("missing required dataset path env: " + env_name);
}

inline PqBenchmarkConfig parse_args(int argc, char** argv) {
    PqBenchmarkConfig cfg;
    int pos = 1;
    if (argc > pos) {
        const std::string first = argv[pos];
        try {
            cfg.family = insituann::dataset::parse_dataset_family(first);
            cfg.dataset_lower = insituann::dataset::dataset_family_lower(cfg.family);
            ++pos;
        } catch (const std::exception&) {
            cfg.family = DatasetFamily::SIFT;
            cfg.dataset_lower = "sift";
        }
    }

    cfg.size_label = (argc > pos) ? insituann::dataset::parse_dataset_size_label(argv[pos++]) : "10M";

    const DatasetDefaults defaults = insituann::dataset::dataset_defaults(cfg.family);
    cfg.dim = defaults.dim;
    cfg.n_vectors = insituann::dataset::parse_dataset_size(cfg.size_label);
    cfg.has_u8 = has_u8_fine(cfg.family);
    cfg.pq_m = resolve_pq_m(cfg.family, cfg.size_label, cfg.dim);
    cfg.pq_k = 256;
    cfg.pq_use_float_rerank = cfg.has_u8 ? 0 : 1;
    cfg.run_cpu_compare = cfg.family != DatasetFamily::SIFT && cfg.family != DatasetFamily::SPACEV;
    cfg.base_path = base_path_for_size(cfg.family, defaults, cfg.size_label);
    cfg.query_path = defaults.query_path;

    if (argc > pos) cfg.n_clusters = std::stoi(argv[pos++]);
    if (argc > pos) cfg.topk = std::stoi(argv[pos++]);
    if (argc > pos) cfg.n_query = std::stoi(argv[pos++]);
    insituann::bench::kmeans_common::parse_kmeans_cli_tail(cfg.kmeans, argc, argv, pos);
    if (argc > pos) cfg.query_batch_size = std::stoi(argv[pos++]);
    return cfg;
}

inline std::string default_csv_path(const PqBenchmarkConfig& cfg) {
    return "ivfpq_search_" + cfg.dataset_lower + "_pq_" + cfg.size_label + "_metrics.csv";
}

inline std::string metrics_csv_path(const PqBenchmarkConfig& cfg) {
    const char* env = std::getenv("INSITUANN_IVFPQ_METRICS_CSV");
    if (env && env[0] != '\0') return env;
    return default_csv_path(cfg);
}


inline insituann::dataset::DatasetInfo load_header_u8bin_as_float_pinned(
    const std::string& filepath,
    float** h_data,
    size_t n_max)
{
    const auto info = BinaryFormat::read_header_ibin(filepath);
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

inline insituann::dataset::DatasetInfo load_u8_vectors_as_float_pinned(
    const std::string& filepath,
    float** h_data,
    size_t n_max)
{
    if (BinaryFormat::is_header_u8bin(filepath)) {
        return load_header_u8bin_as_float_pinned(filepath, h_data, n_max);
    }
    return BinaryFormat::load_bvecs_pinned(filepath, h_data, n_max);
}

inline insituann::dataset::DatasetInfo load_header_u8bin_pinned(
    const std::string& filepath,
    uint8_t** h_data,
    size_t n_max)
{
    const auto info = BinaryFormat::read_header_ibin(filepath);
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

inline insituann::dataset::DatasetInfo load_u8_vectors_pinned(
    const std::string& filepath,
    uint8_t** h_data,
    size_t n_max)
{
    if (BinaryFormat::is_header_u8bin(filepath)) {
        return load_header_u8bin_pinned(filepath, h_data, n_max);
    }
    return BinaryFormat::load_bvecs_pinned_u8(filepath, h_data, n_max);
}

inline PqQueryBuffers load_query_buffers(const PqBenchmarkConfig& cfg) {
    PqQueryBuffers out;
    switch (cfg.family) {
        case DatasetFamily::SIFT: {
            auto q = SIFTDataset::load_bvecs_pinned(cfg.query_path, &out.query_fp32, cfg.n_query);
            auto qu8 = SIFTDataset::load_bvecs_u8_pinned(cfg.query_path, &out.query_u8, cfg.n_query);
            if (qu8.dim != q.dim || qu8.n < q.n) {
                throw std::runtime_error("SIFT query u8/fp32 mismatch");
            }
            out.query_n = q.n;
            return out;
        }
        case DatasetFamily::DEEP: {
            auto q = DEEPDataset::load_fbin_pinned(cfg.query_path, &out.query_fp32, cfg.n_query);
            out.query_n = q.n;
            return out;
        }
        case DatasetFamily::TEXT: {
            auto q = TEXTDataset::load_fbin_pinned(cfg.query_path, &out.query_fp32, cfg.n_query);
            out.query_n = q.n;
            return out;
        }
        case DatasetFamily::SPACEV: {
            auto q = load_u8_vectors_as_float_pinned(cfg.query_path, &out.query_fp32, cfg.n_query);
            auto qu8 = load_u8_vectors_pinned(cfg.query_path, &out.query_u8, cfg.n_query);
            if (qu8.dim != q.dim || qu8.n < q.n) {
                throw std::runtime_error("SPACEV query u8/fp32 mismatch");
            }
            out.query_n = q.n;
            return out;
        }
    }
    throw std::invalid_argument("IVFPQ benchmark currently supports sift/deep/text/spacev");
}

inline void free_query_buffers(const PqBenchmarkConfig& cfg, PqQueryBuffers& buffers) {
    switch (cfg.family) {
        case DatasetFamily::SIFT:
            SIFTDataset::free_pinned(buffers.query_fp32);
            SIFTDataset::free_pinned(buffers.query_u8);
            break;
        case DatasetFamily::DEEP:
            DEEPDataset::free_pinned(buffers.query_fp32);
            break;
        case DatasetFamily::TEXT:
            TEXTDataset::free_pinned(buffers.query_fp32);
            break;
        case DatasetFamily::SPACEV:
            BinaryFormat::free_pinned(buffers.query_fp32);
            BinaryFormat::free_pinned(buffers.query_u8);
            break;
    }
    buffers = {};
}

inline insituann::dataset::DatasetInfo read_base_file_info(const PqBenchmarkConfig& cfg) {
    insituann::dataset::DatasetInfo info;
    if (BinaryFormat::is_header_u8bin(cfg.base_path)) {
        info = BinaryFormat::read_header_ibin(cfg.base_path);
    } else if (cfg.family == DatasetFamily::DEEP || cfg.family == DatasetFamily::TEXT) {
        info = BinaryFormat::read_header_fbin(cfg.base_path);
    } else {
        info = BinaryFormat::get_file_info(cfg.base_path);
    }
    const bool use_full_base_file = cfg.size_label == "1B";
    if (!use_full_base_file && cfg.n_vectors > 0 && cfg.n_vectors < info.n) {
        info.n = cfg.n_vectors;
    }
    info.data_size = info.n * (size_t)info.dim * sizeof(float);
    return info;
}

inline insituann::dataset::DatasetInfo load_header_u8bin_as_float_pageable(
    const std::string& filepath,
    float** h_data,
    size_t n_max)
{
    const auto info = BinaryFormat::read_header_ibin(filepath);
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

inline OfflinePqBase load_base_for_offline_pq(const PqBenchmarkConfig& cfg, size_t n_vectors) {
    OfflinePqBase out;
    if (cfg.family == DatasetFamily::SIFT) {
        int n = 0;
        int dim = 0;
        if (!BinaryFormat::load_bvecs_to_host(cfg.base_path, &out.fp32, n, dim)) {
            throw std::runtime_error("failed to load SIFT base for offline PQ: " + cfg.base_path);
        }
        out.n = (size_t)n;
        out.dim = dim;
        return out;
    }
    if (cfg.family == DatasetFamily::DEEP || cfg.family == DatasetFamily::TEXT) {
        int n = 0;
        int dim = 0;
        if (!BinaryFormat::load_fbin_to_host(cfg.base_path, &out.fp32, n, dim, n_vectors)) {
            throw std::runtime_error("failed to load fbin base for offline PQ: " + cfg.base_path);
        }
        out.n = (size_t)n;
        out.dim = dim;
        return out;
    }
    if (BinaryFormat::is_header_u8bin(cfg.base_path)) {
        auto info = load_header_u8bin_as_float_pageable(cfg.base_path, &out.fp32, n_vectors);
        out.n = info.n;
        out.dim = info.dim;
        return out;
    }
    int n = 0;
    int dim = 0;
    if (!BinaryFormat::load_bvecs_to_host(cfg.base_path, &out.fp32, n, dim)) {
        throw std::runtime_error("failed to load u8 base for offline PQ: " + cfg.base_path);
    }
    out.n = (size_t)n;
    out.dim = dim;
    return out;
}

inline void free_offline_pq_base(OfflinePqBase& base) {
    delete[] base.fp32;
    base = {};
}

inline insituann::bench::kmeans_common::BenchmarkKMeansConfig make_pq_cluster_cache_kmeans_config(
    const PqBenchmarkConfig& cfg)
{
    auto out = cfg.kmeans;
    out.cluster_only = false;
    out.reorder_policy = KMeansReorderPolicy::Standard;
    return out;
}

inline void init_cluster_dataset_from_cache(
    ClusterDataset& dataset,
    const insituann::dataset::ClusterCache::CacheResult& cache_result,
    size_t n_total_vectors,
    int dim,
    int n_clusters)
{
    dataset.init_from_cluster_metadata(
        cache_result.reordered_indices.data(),
        cache_result.centroids.data(),
        cache_result.cluster_offsets.data(),
        cache_result.cluster_counts.data(),
        (int)n_total_vectors,
        dim,
        n_clusters);
}

inline void materialize_pq_search_storage_from_file(
    ClusterDataset& dataset,
    const PqBenchmarkConfig& cfg,
    const insituann::dataset::ClusterCache::CacheResult& cache_result,
    size_t n_total_vectors)
{
    init_cluster_dataset_from_cache(dataset, cache_result, n_total_vectors, cfg.dim, cfg.n_clusters);
    if (cfg.pq_use_float_rerank) {
        std::cerr << "[IVFPQ] query storage=fp32 file" << std::endl;
        auto materialized = insituann::dataset::materialize_reordered_fp32_from_file(
            cfg.base_path,
            dataset.reordered_indices,
            dataset.cluster_info.offsets,
            dataset.cluster_info.counts,
            (int)n_total_vectors,
            cfg.dim,
            cfg.n_clusters,
            false);
        dataset.set_reordered_fp32_owned(materialized.data, materialized.owner, false, false);
        materialized.data = nullptr;
        return;
    }

    std::cerr << "[IVFPQ] query storage=u8 file" << std::endl;
    auto materialized = insituann::dataset::materialize_reordered_u8_from_file(
        cfg.base_path,
        dataset.reordered_indices,
        dataset.cluster_info.offsets,
        dataset.cluster_info.counts,
        (int)n_total_vectors,
        cfg.dim,
        cfg.n_clusters,
        false);
    dataset.set_reordered_u8_owned(materialized.data, materialized.owner, false);
    materialized.data = nullptr;
}

inline void build_cluster_cache_with_local_base(
    const PqBenchmarkConfig& cfg,
    const DatasetSpec& dataset_spec,
    const insituann::bench::kmeans_common::BenchmarkKMeansConfig& kmeans_cfg,
    size_t n_total_vectors)
{
    OfflinePqBase base = load_base_for_offline_pq(cfg, n_total_vectors);
    if (base.dim != cfg.dim) {
        free_offline_pq_base(base);
        throw std::runtime_error("IVFPQ offline base dim mismatch");
    }

    ClusterDataset offline_dataset;
    float objective = 0.0f;
    try {
        insituann::bench::kmeans_common::build_cluster_dataset_for_benchmark(
            offline_dataset,
            (int)base.n,
            cfg.dim,
            cfg.n_clusters,
            &objective,
            base.fp32,
            L2_DISTANCE,
            1234,
            (1 << 20),
            0,
            insituann::ownership::BufferOwner::Borrowed,
            dataset_spec,
            kmeans_cfg,
            cfg.base_path);
    } catch (...) {
        offline_dataset.release();
        free_offline_pq_base(base);
        throw;
    }
    offline_dataset.release();
    free_offline_pq_base(base);
    std::cerr << "[IVFPQ] offline cluster build done; fp32 base released" << std::endl;
}

inline double prepare_pq_search_dataset_and_artifacts(
    const PqBenchmarkConfig& cfg,
    const DatasetSpec& dataset_spec,
    const std::string& dataset_key,
    size_t n_total_vectors,
    ClusterDataset& dataset,
    ClusterDatasetPQArtifacts& pq_artifacts)
{
    const auto kmeans_cfg = make_pq_cluster_cache_kmeans_config(cfg);
    const std::string kmeans_algo_tag =
        insituann::bench::kmeans_common::benchmark_kmeans_algo_tag(kmeans_cfg);
    insituann::dataset::ClusterCache cluster_cache;
    auto cluster_result = cluster_cache.try_load(dataset_key, cfg.n_clusters, kmeans_algo_tag);

    auto load_or_build_pq_for_cluster = [&]() -> bool {
        if (!cluster_result.hit || cluster_result.entry_dir.empty()) {
            return false;
        }
        dataset.release();
        init_cluster_dataset_from_cache(dataset, cluster_result, n_total_vectors, cfg.dim, cfg.n_clusters);
        const std::string pq_cache_dir = cluster_result.entry_dir + "/pq";
        const auto pq_key = insituann::dataset::make_cluster_dataset_pq_cache_key(
            dataset_key,
            kmeans_algo_tag,
            (int)n_total_vectors,
            cfg.dim,
            cfg.n_clusters,
            cfg.pq_m,
            cfg.pq_k);
        if (insituann::dataset::load_pq_artifacts_full_cache(
                dataset, pq_artifacts, pq_key, pq_cache_dir, false)) {
            materialize_pq_search_storage_from_file(dataset, cfg, cluster_result, n_total_vectors);
            return true;
        }

        std::cerr << "[IVFPQ] PQ cache miss: materialize fp32 for offline PQ build"
                  << " cache_dir=" << pq_cache_dir
                  << std::endl;
        auto fp32 = insituann::dataset::materialize_reordered_fp32_from_file(
            cfg.base_path,
            cluster_result.reordered_indices.data(),
            cluster_result.cluster_offsets.data(),
            cluster_result.cluster_counts.data(),
            (int)n_total_vectors,
            cfg.dim,
            cfg.n_clusters,
            false);
        dataset.set_reordered_fp32_owned(fp32.data, fp32.owner, false, false);
        fp32.data = nullptr;
        insituann::dataset::build_pq_artifacts_for_cluster_dataset(
            dataset,
            pq_artifacts,
            pq_cache_dir,
            dataset_key,
            kmeans_algo_tag,
            cfg.pq_m,
            cfg.pq_k,
            1.0f,
            0,
            true,
            false,
            0,
            resolve_pq_max_gpus());
        dataset.release();
        materialize_pq_search_storage_from_file(dataset, cfg, cluster_result, n_total_vectors);
        return true;
    };

    if (cluster_result.hit && load_or_build_pq_for_cluster()) {
        return pq_artifacts.build_ms;
    }
    dataset.release();

    std::cerr << "[IVFPQ] cache miss: build cluster cache with local fp32 base"
              << " dataset=" << dataset_key
              << " nlist=" << cfg.n_clusters
              << " kmeans_algo=" << kmeans_algo_tag
              << std::endl;
    build_cluster_cache_with_local_base(
        cfg,
        dataset_spec,
        kmeans_cfg,
        n_total_vectors);

    cluster_result = cluster_cache.try_load(dataset_key, cfg.n_clusters, kmeans_algo_tag);
    if (!cluster_result.hit) {
        throw std::runtime_error("IVFPQ cluster cache miss after offline build");
    }
    if (!load_or_build_pq_for_cluster()) {
        throw std::runtime_error("IVFPQ PQ artifact build failed after cluster cache build");
    }
    return pq_artifacts.build_ms;
}

#endif  // INSITUANN_TESTS_BENCHMARK_IVFPQ_DATASET_PREPARE_CUH
