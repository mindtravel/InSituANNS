#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda/utils/pch.h"
#include "cuda/search/ivfflat/ivfflat_search_ctx.h"
#include "cuda/search/ivfflat/ivfflat_search.cuh"
#include "cuda/benchmark/search_benchmark.h"
#include "cuda/dataset/dataset.cuh"
#include "cuda/dataset/common/dataset_spec.h"
#include "cuda/dataset/sift/sift_dataset.h"
#include "dataset/ownership_helper.h"
#include "cuda/utils/utils.cuh"
#include "common/test_utils.cuh"
#include "common/params_macros.cuh"

using namespace insituann;
using namespace insituann::dataset;

struct SiftNlistConfig {
    std::string sift_size;
    std::string data_root;
    size_t n_vectors;
    int dim;
    int n_query;
    int query_batch_size;
    int n_clusters;
    int n_probes;
    int topk;
    int kmeans_iters;
    bool use_minibatch;
    DistanceType dist;
    float train_sample_ratio;
    int train_max_samples;
};

static std::string get_base_path(const std::string& data_root) {
    return data_root + "/bigann_base.bvecs";
}

static std::string get_query_path(const std::string& data_root) {
    return data_root + "/bigann_query.bvecs";
}

static void append_csv_row(const std::string& path, const std::vector<double>& r) {
    std::vector<std::string> columns;
    std::unordered_map<std::string, double> row;
    auto add = [&](const std::string& name, double value) {
        columns.push_back(name);
        row[name] = value;
    };

    add("pass_rate", r[0]);
    add("n_vectors", r[1]);
    add("dim", r[2]);
    add("n_clusters", r[3]);
    add("n_query", r[4]);
    add("batch_size", r[5]);
    add("n_probes", r[6]);
    add("topk", r[7]);
    add("load_data_ms", r[8]);
    add("load_base_ms", r[9]);
    add("kmeans_ms", r[10]);
    add("gpu_ms", r[11]);
    add("query_preprocess_ms", r[12]);
    add("coarse_search_ms", r[13]);
    add("probe_metadata_ms", r[14]);
    add("cpu_fine_ms", r[15]);
    add("qps", r[16]);
    add("recall", r[17]);
    add("cpu_gpu_match", r[18]);
    add("duplicates", r[19]);

    SearchBenchmark::appendCsvRow(path, columns, row);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--io-only") {
        const std::string data_root = (argc > 2) ? argv[2] : "/data/raw_dataset/sift1b";
        float* h_query = nullptr;
        float* h_base = nullptr;
        auto q = SIFTDataset::load_bvecs_pinned(get_query_path(data_root), &h_query, 10000);
        auto b = SIFTDataset::load_bvecs_pinned(get_base_path(data_root), &h_base, parse_dataset_size("100M"));
        std::cout << "[IO] query n=" << q.n << " dim=" << q.dim << "\n";
        std::cout << "[IO] base  n=" << b.n << " dim=" << b.dim << "\n";
        SIFTDataset::free_pinned(h_query);
        SIFTDataset::free_pinned(h_base);
        return 0;
    }

    cudaSetDevice(0);
    (void)cudaGetLastError();

    SiftNlistConfig cfg{};
    cfg.sift_size = "100M";
    cfg.data_root = "/data/raw_dataset/sift1b";
    cfg.n_vectors = parse_dataset_size(cfg.sift_size);
    cfg.dim = 128;
    cfg.n_query = 10000;
    cfg.query_batch_size = 10000;
    cfg.topk = 10;
    cfg.kmeans_iters = 20;
    cfg.use_minibatch = false;
    cfg.dist = L2_DISTANCE;
    cfg.train_sample_ratio = 1.0f;
    cfg.train_max_samples = 0;

    const char* fine_combo_name = "fp32_avx_cluster_dynamic";

    if (argc > 1) cfg.sift_size = argv[1];
    if (argc > 2) cfg.data_root = argv[2];
    cfg.n_vectors = parse_dataset_size(cfg.sift_size);

    const std::vector<int> nlist_values = {
        2048, 4096, 8192,
        16384, 32768, 65536, 131072, 262144
    };
    const std::vector<int> nprobe_values = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512};
    // const std::vector<int> nprobe_values = {1, 2, 4, 8};

    const std::string csv_path = "ivfflat_search_sift_nlist_" + cfg.sift_size + "_metrics.csv";
    SearchBenchmark::resetCsv(csv_path);

    if (!QUIET) {
        COUT_ENDL("========================================");
        COUT_ENDL("SIFT nlist sensitivity sweep");
        COUT_VAL("size=", cfg.sift_size, " n_vectors=", cfg.n_vectors,
                 " batch_size=", cfg.query_batch_size, " topk=", cfg.topk);
        COUT_VAL("nlist range: 512 -> 262144");
        COUT_ENDL("========================================");
    }

    for (int nlist : nlist_values) {
        cfg.n_clusters = nlist;
        if (!QUIET) {
            COUT_ENDL("----------------------------------------");
            COUT_VAL("[nlist] ", cfg.n_clusters);
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        float* h_query = nullptr;
        uint8_t* h_query_u8 = nullptr;
        auto query_info = SIFTDataset::load_bvecs_pinned(get_query_path(cfg.data_root), &h_query, cfg.n_query);
        (void)SIFTDataset::load_bvecs_u8_pinned(get_query_path(cfg.data_root), &h_query_u8, cfg.n_query);
        int actual_n_query = (int)std::min((size_t)cfg.n_query, query_info.n);
        auto t1 = std::chrono::high_resolution_clock::now();
        double load_data_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        t0 = std::chrono::high_resolution_clock::now();
        float* h_base = nullptr;
        auto base_info = SIFTDataset::load_bvecs_pinned(get_base_path(cfg.data_root), &h_base, cfg.n_vectors);
        size_t n_total_vectors = base_info.n;
        auto t2 = std::chrono::high_resolution_clock::now();
        double load_base_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();

        ClusterDataset dataset;
        const auto dataset_spec = make_dataset_spec(DatasetFamily::SIFT, cfg.sift_size, cfg.dim, cfg.dist);
        float kmeans_objective = 0.0f;
        double kmeans_ms = 0.0;
        MEASURE_MS_AND_SAVE("K-means:", kmeans_ms,
            dataset.init_with_kmeans(
                (int)n_total_vectors, cfg.dim, cfg.n_clusters, &kmeans_objective,
                h_base, cfg.kmeans_iters, cfg.use_minibatch, cfg.dist,
                1234, (1 << 20), 0,
                insituann::ownership::BufferOwner::Borrowed,
                cfg.train_sample_ratio, cfg.train_max_samples
            );
        );

        for (int nprobe : nprobe_values) {
            cfg.n_probes = std::min(nprobe, cfg.n_clusters);
            if (!QUIET) {
                COUT_VAL("running nlist=", cfg.n_clusters, " nprobe=", cfg.n_probes);
            }

            idx_t* h_topk_idx = (idx_t*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(idx_t));
            float* h_topk_dist = (float*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(float));
            int* h_coarse_idx = (int*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.n_probes * sizeof(int));

            const std::string dataset_name = benchmark_dataset_name(dataset_spec);
            IVFSearchBenchmarkResult search_benchmark;
            ivfflat_search(
                h_query, dataset.cluster_info.counts, dataset.reordered_data,
                dataset.centroids, dataset.reordered_indices,
                actual_n_query, cfg.dim, cfg.n_clusters, (int)n_total_vectors,
                cfg.n_probes, cfg.topk, (int)cfg.dist, cfg.query_batch_size, false,
                h_topk_idx, h_topk_dist, h_coarse_idx,
                dataset_name.c_str(), dataset.vector_l2_norm,
                h_query_u8, dataset.get_row_major_u8(),
                IVF_SEARCH_BENCHMARK_FULL,
                &search_benchmark,
                fine_combo_name
            );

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

            const double gpu_ms = search_benchmark.avg_batch_time_ms;
            const double qps = (gpu_ms > 0.0) ? (1000.0 * (double)actual_n_query / gpu_ms) : 0.0;
            std::vector<double> row = {
                has_duplicates ? 0.0 : 1.0,
                (double)cfg.n_vectors,
                (double)cfg.dim,
                (double)cfg.n_clusters,
                (double)cfg.n_query,
                (double)cfg.query_batch_size,
                (double)cfg.n_probes,
                (double)cfg.topk,
                load_data_ms,
                load_base_ms,
                kmeans_ms,
                gpu_ms,
                search_benchmark.query_preprocess_ms,
                search_benchmark.coarse_search_ms,
                search_benchmark.probe_metadata_ms,
                search_benchmark.cpu_fine_ms,
                qps,
                search_benchmark.recall_at_10,
                0.0,
                has_duplicates ? 1.0 : 0.0
            };
            append_csv_row(csv_path, row);

            std::free(h_topk_idx);
            std::free(h_topk_dist);
            std::free(h_coarse_idx);
        }

        dataset.release();
        SIFTDataset::free_pinned(h_query);
        SIFTDataset::free_pinned(h_query_u8);
        SIFTDataset::free_pinned(h_base);
    }

    cudaDeviceSynchronize();
    (void)cudaGetLastError();
    if (!QUIET) {
        COUT_ENDL("CSV exported: ", csv_path);
    }
    return 0;
}

