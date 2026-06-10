#include <cuda_runtime.h>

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
#include "cuda/search/kernels/fine/cpu_fine/dispatch/cpu_ivf_kernel_combos.h"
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

struct ThreadAblationConfig {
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

struct ThreadProfile {
    int id;
    const char* name;
    int threads;
    const char* omp_proc_bind;
    const char* omp_places;
};

static std::string get_base_path(const std::string& data_root) {
    return data_root + "/bigann_base.bvecs";
}

static std::string get_query_path(const std::string& data_root) {
    return data_root + "/bigann_query.bvecs";
}

static const std::vector<ThreadProfile> kThreadProfiles = {
    {1, "t4_close_cores", 4, "close", "cores"},
    {2, "t8_close_cores", 8, "close", "cores"},
    {3, "t16_close_cores", 16, "close", "cores"},
    {4, "t24_close_cores", 24, "close", "cores"},
    {5, "t32_close_cores", 32, "close", "cores"},
    {6, "t4_spread_cores", 4, "spread", "cores"},
    {7, "t8_spread_cores", 8, "spread", "cores"},
    {8, "t16_spread_cores", 16, "spread", "cores"},
    {9, "t24_spread_cores", 24, "spread", "cores"},
    {10, "t32_spread_cores", 32, "spread", "cores"},
    {11, "t4_close_sockets", 4, "close", "sockets"},
    {12, "t8_close_sockets", 8, "close", "sockets"},
    {13, "t16_close_sockets", 16, "close", "sockets"},
    {14, "t24_close_sockets", 24, "close", "sockets"},
    {15, "t32_close_sockets", 32, "close", "sockets"},
    {16, "t4_spread_sockets", 4, "spread", "sockets"},
    {17, "t8_spread_sockets", 8, "spread", "sockets"},
    {18, "t16_spread_sockets", 16, "spread", "sockets"},
    {19, "t24_spread_sockets", 24, "spread", "sockets"},
    {20, "t32_spread_sockets", 32, "spread", "sockets"},
};

static void apply_thread_profile_env(const ThreadProfile& profile) {
    std::string threads = std::to_string(profile.threads);
    setenv("INSITUANN_CPU_FINE_THREADS", threads.c_str(), 1);
    setenv("OMP_NUM_THREADS", threads.c_str(), 1);
    setenv("OMP_PROC_BIND", profile.omp_proc_bind, 1);
    setenv("OMP_PLACES", profile.omp_places, 1);
}

static void append_csv_row(
    const std::string& path,
    const insituann::cpu_fine::CpuFineComboPreset& combo,
    const ThreadProfile& profile,
    const std::vector<double>& r)
{
    std::vector<std::string> columns;
    std::unordered_map<std::string, double> numeric_row;
    std::unordered_map<std::string, std::string> string_row;
    auto add_num = [&](const std::string& name, double value) {
        columns.push_back(name);
        numeric_row[name] = value;
    };
    auto add_str = [&](const std::string& name, const std::string& value) {
        columns.push_back(name);
        string_row[name] = value;
    };

    add_num("thread_profile_id", (double)profile.id);
    add_str("thread_profile_name", profile.name);
    add_num("cpu_fine_threads", (double)profile.threads);
    add_str("omp_proc_bind", profile.omp_proc_bind);
    add_str("omp_places", profile.omp_places);
    add_num("cpu_fine_combo_id", (double)combo.combo_id);
    add_str("cpu_fine_combo_name", combo.name);
    add_num("pass_rate", r[0]);
    add_num("n_vectors", r[1]);
    add_num("dim", r[2]);
    add_num("n_clusters", r[3]);
    add_num("n_query", r[4]);
    add_num("batch_size", r[5]);
    add_num("n_probes", r[6]);
    add_num("topk", r[7]);
    add_num("load_data_ms", r[8]);
    add_num("load_base_ms", r[9]);
    add_num("kmeans_ms", r[10]);
    add_num("gpu_ms", r[11]);
    add_num("query_preprocess_ms", r[12]);
    add_num("coarse_search_ms", r[13]);
    add_num("probe_metadata_ms", r[14]);
    add_num("cpu_fine_ms", r[15]);
    add_num("qps", r[16]);
    add_num("recall", r[17]);
    add_num("cpu_gpu_match", r[18]);
    add_num("duplicates", r[19]);

    SearchBenchmark::appendCsvRow(path, columns, numeric_row, string_row);
}

int main(int argc, char** argv) {
    cudaSetDevice(0);
    (void)cudaGetLastError();

    std::string profile_arg = "all";
    if (argc > 1) profile_arg = argv[1];

    ThreadAblationConfig cfg{};
    cfg.sift_size = "100M";
    cfg.data_root = "/data/raw_dataset/sift1b";
    cfg.n_vectors = parse_dataset_size(cfg.sift_size);
    cfg.dim = 128;
    cfg.n_query = 10000;
    cfg.query_batch_size = 256;
    cfg.n_clusters = 131072;
    cfg.n_probes = 512;
    cfg.topk = 10;
    const std::vector<int> nprobe_values = {16, 32, 64, 128, 256, 512};

    cfg.kmeans_iters = 20;
    cfg.use_minibatch = false;
    cfg.dist = L2_DISTANCE;
    cfg.train_sample_ratio = 1.0f;
    cfg.train_max_samples = 0;

    const std::string csv_path = "ivfflat_search_sift_thread_ablation_100M_metrics.csv";
    SearchBenchmark::resetCsv(csv_path);

    insituann::cpu_fine::CpuFineComboPreset combo{};
    if (!insituann::cpu_fine::lookup_cpu_fine_combo_preset("fp32_avx_cluster_dynamic_numa", &combo)) {
        throw std::runtime_error("preset not found: fp32_avx_cluster_dynamic_numa");
    }

    std::vector<ThreadProfile> profiles_to_run;
    if (profile_arg == "all") {
        profiles_to_run = kThreadProfiles;
    } else {
        auto it = std::find_if(
            kThreadProfiles.begin(), kThreadProfiles.end(),
            [&](const ThreadProfile& p) { return profile_arg == p.name; });
        if (it == kThreadProfiles.end()) {
            throw std::runtime_error("invalid thread profile: " + profile_arg);
        }
        profiles_to_run.push_back(*it);
    }

    if (!QUIET) {
        COUT_ENDL("========================================");
        COUT_ENDL("SIFT thread ablation fixed-point run");
        COUT_VAL("size=", cfg.sift_size, " n_vectors=", cfg.n_vectors,
                 " batch_size=", cfg.query_batch_size, " topk=", cfg.topk);
        COUT_VAL("nlist=", cfg.n_clusters, " nprobe sweep={16,32,64,128,256,512}");
        COUT_VAL("fine_combo=", combo.name, " profiles=", profiles_to_run.size());
        COUT_ENDL("========================================");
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
    float kmeans_objective = 0.0f;
    double kmeans_ms = 0.0;
    const auto dataset_spec = make_dataset_spec(DatasetFamily::SIFT, cfg.sift_size, cfg.dim, cfg.dist);
    MEASURE_MS_AND_SAVE("K-means:", kmeans_ms,
        dataset.init_with_kmeans(
            (int)n_total_vectors, cfg.dim, cfg.n_clusters, &kmeans_objective,
            h_base, cfg.kmeans_iters, cfg.use_minibatch, cfg.dist,
            1234, (1 << 20), 0,
            insituann::ownership::BufferOwner::Borrowed,
            cfg.train_sample_ratio, cfg.train_max_samples
        );
    );

    const std::string dataset_name = benchmark_dataset_name(dataset_spec);
    for (int nprobe : nprobe_values) {
        cfg.n_probes = nprobe;
        if (!QUIET) {
            COUT_ENDL("========================================");
            COUT_VAL("running nprobe=", cfg.n_probes);
        }

        for (const auto& profile : profiles_to_run) {
            apply_thread_profile_env(profile);
            if (!QUIET) {
                COUT_ENDL("----------------------------------------");
                COUT_VAL("running profile=", profile.name,
                         " threads=", profile.threads,
                         " OMP_PROC_BIND=", profile.omp_proc_bind,
                         " OMP_PLACES=", profile.omp_places);
            }

            idx_t* h_topk_idx = (idx_t*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(idx_t));
            float* h_topk_dist = (float*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(float));
            int* h_coarse_idx = (int*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.n_probes * sizeof(int));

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
                combo.name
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
            append_csv_row(csv_path, combo, profile, row);

            std::free(h_topk_idx);
            std::free(h_topk_dist);
            std::free(h_coarse_idx);
        }
    }

    dataset.release();
    SIFTDataset::free_pinned(h_query);
    SIFTDataset::free_pinned(h_query_u8);
    SIFTDataset::free_pinned(h_base);

    cudaDeviceSynchronize();
    (void)cudaGetLastError();
    if (!QUIET) {
        COUT_ENDL("CSV exported: ", csv_path);
    }
    return 0;
}
