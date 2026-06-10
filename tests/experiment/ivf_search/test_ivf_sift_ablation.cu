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

struct AblationConfig {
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

using FineComboOption = insituann::cpu_fine::CpuFineComboPreset;

static std::string get_base_path(const std::string& data_root) {
    return data_root + "/bigann_base.bvecs";
}

static std::string get_query_path(const std::string& data_root) {
    return data_root + "/bigann_query.bvecs";
}

const std::vector<std::string> allowed_combos = {
    "fp32_avx_cluster_dynamic",
    "fp32_avx_cluster_dynamic_numa",
    "fp32_scalar_cluster_dynamic",
    // "fp32_aosoa_cluster_dynamic",
    // "fp32_aosoa_v1_cluster_dynamic",
    "u8_cluster_dynamic",
    "u8_cluster_dynamic_numa",
};

static void append_csv_row(
    const std::string& path,
    const FineComboOption& combo,
    const std::vector<double>& r)
{
    std::vector<std::string> columns;
    std::unordered_map<std::string, double> row;
    auto add = [&](const std::string& name, double value) {
        columns.push_back(name);
        row[name] = value;
    };

    add("cpu_fine_combo_id", (double)combo.combo_id);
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
    cudaSetDevice(0);
    (void)cudaGetLastError();

    std::string combo_arg = "all";
    if (argc > 1) combo_arg = argv[1];

    AblationConfig cfg{};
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

    const std::string csv_path = "ivfflat_search_sift_ablation_100M_metrics.csv";
    SearchBenchmark::resetCsv(csv_path);

    if (!QUIET) {
        COUT_ENDL("========================================");
        COUT_ENDL("SIFT ablation fixed-point run");
        COUT_VAL("size=", cfg.sift_size, " n_vectors=", cfg.n_vectors,
                 " batch_size=", cfg.query_batch_size, " topk=", cfg.topk);
        COUT_VAL("nlist=", cfg.n_clusters, " nprobe sweep={16,32,64,128,256,512}");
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

    std::vector<std::string> combos_to_run;
    if (combo_arg == "all") {
        combos_to_run = allowed_combos;
    } else {
        if (std::find(allowed_combos.begin(), allowed_combos.end(), combo_arg) == allowed_combos.end()) {
            throw std::runtime_error("invalid combo_arg: " + combo_arg);
        }
        combos_to_run.push_back(combo_arg);
    }

    DatasetAosoaStorage aosoa_storage_for_ablation;
    bool need_aosoa = false;
    for (const auto& name : combos_to_run) {
        if (name.find("aosoa") != std::string::npos) {
            need_aosoa = true;
            break;
        }
    }
    if (need_aosoa) {
        insituann::dataset::build_aosoa_from_reordered_rowmajor(
            &aosoa_storage_for_ablation,
            dataset.get_row_major_fp32(),
            dataset.cluster_info.offsets,
            dataset.cluster_info.counts,
            dataset.cluster_info.k,
            cfg.dim,
            16,
            0);
    }

    auto run_search = [&](int nprobe, const FineComboOption& combo, int benchmark_mode,
                          idx_t* h_topk_idx, float* h_topk_dist, int* h_coarse_idx,
                          IVFSearchBenchmarkResult* benchmark) {
        const bool use_aosoa_combo = (std::string(combo.name).find("aosoa") != std::string::npos);
        const std::string dataset_name = benchmark_dataset_name(dataset_spec);
        ivfflat_search(
            h_query, dataset.cluster_info.counts, dataset.reordered_data,
            dataset.centroids, dataset.reordered_indices,
            actual_n_query, cfg.dim, cfg.n_clusters, (int)n_total_vectors,
            nprobe, cfg.topk, (int)cfg.dist, cfg.query_batch_size, false,
            h_topk_idx, h_topk_dist, h_coarse_idx,
            dataset_name.c_str(), dataset.vector_l2_norm,
            h_query_u8, dataset.get_row_major_u8(),
            benchmark_mode,
            benchmark,
            combo.name,
            use_aosoa_combo ? aosoa_storage_for_ablation.data : nullptr,
            use_aosoa_combo ? aosoa_storage_for_ablation.offsets : nullptr,
            use_aosoa_combo ? aosoa_storage_for_ablation.tile : 16
        );
    };

    if (!nprobe_values.empty() && !combos_to_run.empty()) {
        FineComboOption warmup_combo{};
        if (!insituann::cpu_fine::lookup_cpu_fine_combo_preset(combos_to_run.front().c_str(), &warmup_combo)) {
            throw std::runtime_error("warmup combo preset missing: " + combos_to_run.front());
        }
        const int warmup_nprobe = std::min(nprobe_values.front(), cfg.n_clusters);
        idx_t* h_topk_idx = (idx_t*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(idx_t));
        float* h_topk_dist = (float*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(float));
        int* h_coarse_idx = (int*)std::aligned_alloc(64, (size_t)actual_n_query * warmup_nprobe * sizeof(int));
        IVFSearchBenchmarkResult warmup_benchmark;
        run_search(warmup_nprobe, warmup_combo, IVF_SEARCH_BENCHMARK_TIME_ONLY,
                   h_topk_idx, h_topk_dist, h_coarse_idx, &warmup_benchmark);
        std::free(h_topk_idx);
        std::free(h_topk_dist);
        std::free(h_coarse_idx);
    }

    for (int nprobe : nprobe_values) {
        cfg.n_probes = nprobe;
        if (!QUIET) {
            COUT_ENDL("========================================");
            COUT_VAL("running nprobe=", cfg.n_probes);
        }
        for (const auto& combo_name : combos_to_run) {
            FineComboOption combo{};
            if (!insituann::cpu_fine::lookup_cpu_fine_combo_preset(combo_name.c_str(), &combo)) {
                throw std::runtime_error("combo preset missing: " + combo_name);
            }
            if (!QUIET) {
                COUT_ENDL("----------------------------------------");
                COUT_VAL("running fine_combo=", combo.name, " combo_id=", combo.combo_id);
            }

            idx_t* h_topk_idx = (idx_t*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(idx_t));
            float* h_topk_dist = (float*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.topk * sizeof(float));
            int* h_coarse_idx = (int*)std::aligned_alloc(64, (size_t)actual_n_query * cfg.n_probes * sizeof(int));

            IVFSearchBenchmarkResult search_benchmark;
            run_search(cfg.n_probes, combo, IVF_SEARCH_BENCHMARK_FULL,
                       h_topk_idx, h_topk_dist, h_coarse_idx, &search_benchmark);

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
            append_csv_row(csv_path, combo, row);

            std::free(h_topk_idx);
            std::free(h_topk_dist);
            std::free(h_coarse_idx);
        }
    }

    aosoa_storage_for_ablation.release();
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
