#ifndef INSITUANN_TESTS_BENCHMARK_IVFFLAT_DATASET_PREPARE_CUH
#define INSITUANN_TESTS_BENCHMARK_IVFFLAT_DATASET_PREPARE_CUH


struct PreparedClusterDataset {
    size_t base_n = 0;
    double load_base_ms = 0.0;
    double kmeans_ms = 0.0;
    float kmeans_objective = 0.0f;
    bool cache_hit = false;
};

static DatasetInfo read_base_file_info(const DatasetRuntime& ds, size_t n_limit) {
    DatasetInfo info;
    const std::string path = base_path(ds);
    if (BinaryFormat::is_header_u8bin(path)) {
        info = BinaryFormat::read_header_ibin(path);
    } else if (ds.kind == DatasetKind::Deep || ds.kind == DatasetKind::Text) {
        info = BinaryFormat::read_header_fbin(path);
    } else {
        info = BinaryFormat::get_file_info(path);
    }
    if (n_limit > 0 && n_limit < info.n) info.n = n_limit;
    info.data_size = info.n * (size_t)info.dim * sizeof(float);
    return info;
}

static const insituann::cpu_fine::CpuFineKernelCombo* resolve_ivfflat_cpu_fine_combo(
    const char* combo_name,
    const DatasetRuntime& ds)
{
    const std::string dataset_name = benchmark_dataset_name(
        make_dataset_spec(ds.family, ds.size_label, ds.dim, ds.dist));
    return insituann::cpu_fine::resolve_cpu_fine_combo_ptr_or_throw(combo_name, dataset_name.c_str());
}

enum class IvfflatFineStorageKind {
    Fp32RowMajor,
    U8RowMajor,
    Fp32Aosoa,
};

static IvfflatFineStorageKind fine_storage_kind_from_combo(
    const insituann::cpu_fine::CpuFineKernelCombo& combo)
{
    if (combo.layout == CPU_FINE_LAYOUT_U8_ROW_MAJOR) return IvfflatFineStorageKind::U8RowMajor;
    if (combo.layout == CPU_FINE_LAYOUT_FP32_AOSOA) return IvfflatFineStorageKind::Fp32Aosoa;
    return IvfflatFineStorageKind::Fp32RowMajor;
}

static insituann::bench::kmeans_common::BenchmarkKMeansConfig make_cluster_cache_kmeans_config(
    const Config& cfg)
{
    auto kmeans_cfg = make_benchmark_kmeans_config(cfg, KMeansReorderPolicy::Standard);
    kmeans_cfg.cluster_only = false;
    return kmeans_cfg;
}

static void build_cluster_cache_with_existing_kmeans(
    const Config& cfg,
    const insituann::dataset::DatasetSpec& dataset_spec,
    const insituann::bench::kmeans_common::BenchmarkKMeansConfig& kmeans_cfg,
    const std::string& base_file_path,
    PreparedClusterDataset& out)
{
    const auto load_t0 = std::chrono::high_resolution_clock::now();
    OfflineKMeansBase base = load_base_for_offline_kmeans(cfg.dataset, cfg.n_vectors);
    const auto load_t1 = std::chrono::high_resolution_clock::now();
    out.load_base_ms += std::chrono::duration<double, std::milli>(load_t1 - load_t0).count();
    if (base.dim != cfg.dataset.dim) {
        free_offline_kmeans_base(base);
        throw std::runtime_error(std::string(cfg.dataset.upper) + " base dim mismatch");
    }

    ClusterDataset built;
    try {
        MEASURE_MS_AND_SAVE("K-means:", out.kmeans_ms,
            insituann::bench::kmeans_common::build_cluster_dataset_for_benchmark(
                built,
                (int)base.n,
                cfg.dataset.dim,
                cfg.n_clusters,
                &out.kmeans_objective,
                base.fp32,
                cfg.dataset.dist,
                1234,
                (1 << 20),
                0,
                insituann::ownership::BufferOwner::Borrowed,
                dataset_spec,
                kmeans_cfg,
                base_file_path
            );
        );
    } catch (...) {
        built.release();
        free_offline_kmeans_base(base);
        throw;
    }
    built.release();
    free_offline_kmeans_base(base);
}

static void materialize_fine_storage_from_file(
    ClusterDataset& dataset,
    const Config& cfg,
    const NumaResolvedConfig& numa,
    const insituann::dataset::ClusterCache::CacheResult& cache_result,
    const std::string& base_file_path)
{
    const bool numa_first_touch = numa.reorder_policy == KMeansReorderPolicy::NumaFirstTouch;
    const auto* combo = resolve_ivfflat_cpu_fine_combo(numa.cpu_fine_combo_name, cfg.dataset);
    const IvfflatFineStorageKind storage_kind = fine_storage_kind_from_combo(*combo);
    dataset.init_from_cluster_metadata(
        cache_result.reordered_indices.data(),
        cache_result.centroids.data(),
        cache_result.cluster_offsets.data(),
        cache_result.cluster_counts.data(),
        cfg.n_vectors,
        cfg.dataset.dim,
        cfg.n_clusters);

    switch (storage_kind) {
        case IvfflatFineStorageKind::U8RowMajor: {
            std::cerr << "[ClusterDataset] cache materialization storage=u8 file"
                      << (numa_first_touch ? " numa" : " standard") << std::endl;
            auto materialized = insituann::dataset::materialize_reordered_u8_from_file(
                base_file_path,
                dataset.reordered_indices,
                dataset.cluster_info.offsets,
                dataset.cluster_info.counts,
                cfg.n_vectors,
                cfg.dataset.dim,
                cfg.n_clusters,
                numa_first_touch);
            dataset.set_reordered_u8_owned(materialized.data, materialized.owner, numa_first_touch);
            materialized.data = nullptr;
            return;
        }
        case IvfflatFineStorageKind::Fp32Aosoa: {
            std::cerr << "[ClusterDataset] cache materialization storage=aosoa file"
                      << (numa_first_touch ? " numa" : " standard") << std::endl;
            auto materialized = insituann::dataset::materialize_reordered_aosoa_from_file(
                base_file_path,
                dataset.reordered_indices,
                dataset.cluster_info.offsets,
                dataset.cluster_info.counts,
                cfg.n_vectors,
                cfg.dataset.dim,
                cfg.n_clusters,
                16,
                numa_first_touch);
            dataset.set_aosoa_owned(
                materialized.data,
                materialized.data_owner,
                materialized.offsets,
                materialized.offsets_owner,
                materialized.tile,
                numa_first_touch);
            materialized.data = nullptr;
            materialized.offsets = nullptr;
            return;
        }
        case IvfflatFineStorageKind::Fp32RowMajor: {
            std::cerr << "[ClusterDataset] cache materialization storage=fp32 file"
                      << (numa_first_touch ? " numa" : " standard") << std::endl;
            auto materialized = insituann::dataset::materialize_reordered_fp32_from_file(
                base_file_path,
                dataset.reordered_indices,
                dataset.cluster_info.offsets,
                dataset.cluster_info.counts,
                cfg.n_vectors,
                cfg.dataset.dim,
                cfg.n_clusters,
                numa_first_touch);
            dataset.set_reordered_fp32_owned(
                materialized.data,
                materialized.owner,
                numa_first_touch,
                numa_first_touch);
            materialized.data = nullptr;
            return;
        }
    }
}


static PreparedClusterDataset prepare_cluster_dataset_for_search(
    ClusterDataset& dataset,
    Config& cfg,
    const NumaResolvedConfig& numa,
    const insituann::dataset::DatasetSpec& dataset_spec)
{
    PreparedClusterDataset out;
    const std::string base_file_path = base_path(cfg.dataset);
    {
        const auto t0 = std::chrono::high_resolution_clock::now();
        const DatasetInfo info = read_base_file_info(cfg.dataset, cfg.n_vectors);
        out.base_n = info.n;
        cfg.n_vectors = info.n;
        const auto t1 = std::chrono::high_resolution_clock::now();
        out.load_base_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (info.dim != cfg.dataset.dim) {
            throw std::runtime_error(std::string(cfg.dataset.upper) + " base dim mismatch");
        }
        if (!QUIET) COUT_VAL("Base vectors=", cfg.n_vectors);
    }

    auto kmeans_cfg = make_cluster_cache_kmeans_config(cfg);
    const auto* combo = resolve_ivfflat_cpu_fine_combo(numa.cpu_fine_combo_name, cfg.dataset);
    (void)fine_storage_kind_from_combo(*combo);
    const std::string dataset_name = insituann::dataset::dataset_key_name(dataset_spec);
    const std::string algo_tag = insituann::bench::kmeans_common::benchmark_kmeans_algo_tag(kmeans_cfg);
    insituann::dataset::ClusterCache cache;
    auto cache_result = cache.try_load(dataset_name, cfg.n_clusters, algo_tag);
    if (!cache_result.hit) {
        std::cerr << "[ClusterDataset] cluster cache miss: call existing kmeans builder"
                  << " dataset=" << dataset_name
                  << " nlist=" << cfg.n_clusters
                  << " algo=" << algo_tag
                  << std::endl;
        build_cluster_cache_with_existing_kmeans(cfg, dataset_spec, kmeans_cfg, base_file_path, out);
        std::cerr << "[ClusterDataset] kmeans builder returned; fp32 base released" << std::endl;
        cache_result = cache.try_load(dataset_name, cfg.n_clusters, algo_tag);
        if (!cache_result.hit) {
            throw std::runtime_error("kmeans cache miss after existing kmeans builder");
        }
    }

    if (cfg.cluster_only) {
        out.cache_hit = cache_result.hit;
        return out;
    }

    const auto t0 = std::chrono::high_resolution_clock::now();
    materialize_fine_storage_from_file(dataset, cfg, numa, cache_result, base_file_path);
    const auto t1 = std::chrono::high_resolution_clock::now();
    if (out.kmeans_ms == 0.0) {
        out.kmeans_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    out.cache_hit = true;
    if (out.kmeans_objective == 0.0f) out.kmeans_objective = 0.0f;
    return out;
}

#endif  // INSITUANN_TESTS_BENCHMARK_IVFFLAT_DATASET_PREPARE_CUH
