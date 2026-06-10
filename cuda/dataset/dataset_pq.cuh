#ifndef INSITUANN_CUDA_DATASET_DATASET_PQ_CUH
#define INSITUANN_CUDA_DATASET_DATASET_PQ_CUH

#include "cpu/utils/cpu_affinity.h"
#include "dataset/dataset.cuh"
#include "dataset/common/dataset_spec.h"
#include "dataset/common/residual_pq_cache.h"
#include "search/kernels/fine/cpu_fine/cpu_fine_layout.h"
#include "utils/pch.h"
#include "quantization/pq/residual_pq_trainer.cuh"

#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace insituann {
namespace dataset {

struct PQBuildResult {
    std::vector<uint8_t> pq_codes;
    std::vector<float> pq_codebook;
    int pq_m = 0;
    int pq_k = 0;
    int pq_d_sub = 0;
    double build_ms = 0.0;
};

struct ClusterDatasetPQArtifacts {
    std::vector<uint8_t> pq_codes;
    std::vector<uint8_t> pq_codes_aosoa;
    std::vector<long long> pq_codes_aosoa_offsets;
    std::vector<float> pq_codebook;
    int pq_m = 0;
    int pq_k = 0;
    int pq_d_sub = 0;
    int pq_codes_aosoa_tile = 0;
    double build_ms = 0.0;

    void reset() {
        pq_codes.clear();
        pq_codes_aosoa.clear();
        pq_codes_aosoa_offsets.clear();
        pq_codebook.clear();
        pq_m = 0;
        pq_k = 0;
        pq_d_sub = 0;
        pq_codes_aosoa_tile = 0;
        build_ms = 0.0;
    }
};

inline void build_pq_code_aosoa_artifact(
    const ClusterDataset& dataset,
    ClusterDatasetPQArtifacts& pq_artifacts,
    int tile,
    int num_threads);

inline ResidualPQCacheKey make_cluster_dataset_pq_cache_key(
    const std::string& dataset_key,
    const std::string& kmeans_algo_tag,
    int n_total_vectors,
    int vector_dim,
    int n_clusters,
    int pq_m,
    int pq_k,
    int pq_iters = 25)
{
    if (pq_m <= 0 || pq_k <= 0 || vector_dim <= 0 || (vector_dim % pq_m) != 0 ||
        dataset_key.empty() || kmeans_algo_tag.empty()) {
        throw std::invalid_argument("make_cluster_dataset_pq_cache_key: invalid PQ shape or kmeans key");
    }
    ResidualPQCacheKey key;
    key.dataset_name = dataset_key;
    key.n_vectors = n_total_vectors;
    key.dim = vector_dim;
    key.n_lists = n_clusters;
    key.kmeans_algo_tag = kmeans_algo_tag;
    key.pq_m = pq_m;
    key.pq_k = pq_k;
    key.pq_d_sub = vector_dim / pq_m;
    key.pq_iters = pq_iters;
    key.trainer_tag = "gpu-ooc-v1";
    key.train_tag = "full";
    return key;
}

inline bool load_pq_artifacts_full_cache(
    const ClusterDataset& dataset,
    ClusterDatasetPQArtifacts& pq_artifacts,
    const ResidualPQCacheKey& pq_cache_key,
    const std::string& pq_cache_dir,
    bool build_pq_aosoa = false)
{
    pq_artifacts.reset();
    ResidualPQCache pq_cache(pq_cache_dir);
    auto cached = pq_cache.try_load(pq_cache_key);
    if (cached.status != ResidualPQCacheStatus::FullHit) return false;

    pq_artifacts.pq_codes = std::move(cached.codes);
    pq_artifacts.pq_codebook = std::move(cached.codebook);
    pq_artifacts.pq_m = cached.pq_m;
    pq_artifacts.pq_k = cached.pq_k;
    pq_artifacts.pq_d_sub = cached.pq_d_sub;
    pq_artifacts.build_ms = 0.0;
    if (build_pq_aosoa) {
        build_pq_code_aosoa_artifact(
            dataset,
            pq_artifacts,
            16,
            insituann::resolve_cpu_fine_thread_count());
    }
    return true;
}

inline void build_pq_code_aosoa_artifact(
    const ClusterDataset& dataset,
    ClusterDatasetPQArtifacts& pq_artifacts,
    int tile,
    int num_threads)
{
    if (pq_artifacts.pq_codes.empty() || pq_artifacts.pq_m <= 0 || tile <= 0) return;
    std::vector<long long> row_offsets((size_t)dataset.cluster_info.k + 1u);
    for (int i = 0; i <= dataset.cluster_info.k; ++i) {
        row_offsets[(size_t)i] = static_cast<long long>(dataset.cluster_info.offsets[i]);
    }

    pq_artifacts.pq_codes_aosoa_offsets.assign((size_t)dataset.cluster_info.k + 1u, 0);
    const long long total_bytes = insituann::cpu_fine::plan_pq_codes_aosoa_layout(
        dataset.cluster_info.counts,
        dataset.cluster_info.k,
        pq_artifacts.pq_m,
        tile,
        pq_artifacts.pq_codes_aosoa_offsets.data());
    pq_artifacts.pq_codes_aosoa.assign((size_t)total_bytes, 0);
    insituann::cpu_fine::convert_pq_codes_rowmajor_to_aosoa(
        pq_artifacts.pq_codes.data(),
        row_offsets.data(),
        dataset.cluster_info.counts,
        pq_artifacts.pq_codes_aosoa_offsets.data(),
        dataset.cluster_info.k,
        pq_artifacts.pq_m,
        tile,
        pq_artifacts.pq_codes_aosoa.data(),
        num_threads);
    pq_artifacts.pq_codes_aosoa_tile = tile;
}

inline void build_pq_artifacts_for_cluster_dataset(
    const ClusterDataset& dataset,
    ClusterDatasetPQArtifacts& pq_artifacts,
    const std::string& pq_cache_dir,
    const std::string& dataset_key,
    const std::string& kmeans_algo_tag,
    int pq_m = 16,
    int pq_k = 256,
    float pq_train_sample_ratio = 1.0f,
    int pq_train_max_samples = 0,
    bool use_pq_cache = true,
    bool build_pq_aosoa = false,
    int pq_device_id = 0,
    int pq_max_gpus = 8)
{
    pq_artifacts.reset();

    insituann::quantization::pq::ResidualPQCase pq_case;
    pq_case.n = dataset.n_total_vectors;
    pq_case.dim = dataset.vector_dim;
    pq_case.nlist = dataset.cluster_info.k;
    pq_case.m = pq_m;
    pq_case.k = pq_k;
    pq_case.iters = 25;
    pq_case.num_threads = insituann::resolve_cpu_fine_thread_count();
    pq_case.device_id = pq_device_id;
    pq_case.max_gpus = pq_max_gpus;
    pq_case.train_sample_ratio = pq_train_sample_ratio;
    pq_case.train_max_samples = pq_train_max_samples;
    if (pq_m <= 0 || pq_k <= 0 || (dataset.vector_dim % pq_m) != 0) {
        throw std::invalid_argument("build_pq_artifacts_for_cluster_dataset: invalid PQ shape");
    }
    const int pq_d_sub = dataset.vector_dim / pq_m;
    constexpr const char* kPqTrainerTag = "gpu-ooc-v1";
    constexpr int kPqCodeAosoaTile = 16;

    insituann::quantization::pq::ResidualPQInput pq_input;
    pq_input.data = dataset.reordered_data;
    pq_input.coarse_centroids = dataset.centroids;
    pq_input.cluster_offsets = dataset.cluster_info.offsets;
    pq_input.cluster_counts = dataset.cluster_info.counts;

    ResidualPQCacheKey pq_cache_key = make_cluster_dataset_pq_cache_key(
        dataset_key,
        kmeans_algo_tag,
        dataset.n_total_vectors,
        dataset.vector_dim,
        dataset.cluster_info.k,
        pq_m,
        pq_k,
        pq_case.iters);

    ResidualPQCache pq_cache(pq_cache_dir);
    if (use_pq_cache && !pq_cache_dir.empty()) {
        auto cached = pq_cache.try_load(pq_cache_key);
        if (cached.status == ResidualPQCacheStatus::FullHit) {
            pq_artifacts.pq_codes = std::move(cached.codes);
            pq_artifacts.pq_codebook = std::move(cached.codebook);
            pq_artifacts.pq_m = cached.pq_m;
            pq_artifacts.pq_k = cached.pq_k;
            pq_artifacts.pq_d_sub = cached.pq_d_sub;
            pq_artifacts.build_ms = 0.0;
            if (build_pq_aosoa) {
                build_pq_code_aosoa_artifact(
                    dataset, pq_artifacts, kPqCodeAosoaTile, pq_case.num_threads);
            }
            return;
        }
        if (cached.status == ResidualPQCacheStatus::CodebookHitOnly) {
            const auto enc_t0 = std::chrono::high_resolution_clock::now();
            pq_artifacts.pq_codebook = std::move(cached.codebook);
            pq_artifacts.pq_codes.resize((size_t)dataset.n_total_vectors * (size_t)pq_m);
            pq_artifacts.pq_m = cached.pq_m;
            pq_artifacts.pq_k = cached.pq_k;
            pq_artifacts.pq_d_sub = cached.pq_d_sub;
            insituann::quantization::pq::ResidualPQTrainerCPU encoder(pq_case);
            encoder.encode(
                pq_input,
                pq_artifacts.pq_codebook.data(),
                pq_artifacts.pq_codes.data());
            const auto enc_t1 = std::chrono::high_resolution_clock::now();
            pq_artifacts.build_ms =
                std::chrono::duration<double, std::milli>(enc_t1 - enc_t0).count();
            pq_cache.save(
                pq_cache_key,
                pq_artifacts.pq_codebook.data(),
                pq_artifacts.pq_codes.data());
            if (build_pq_aosoa) {
                build_pq_code_aosoa_artifact(
                    dataset, pq_artifacts, kPqCodeAosoaTile, pq_case.num_threads);
            }
            return;
        }
    }

    std::cerr
        << "[ResidualPQ] trainer=" << kPqTrainerTag
        << " M=" << pq_m
        << " K=" << pq_k
        << " d_sub=" << pq_d_sub
        << std::endl;

    insituann::quantization::pq::ResidualPQTrainerGPU trainer(pq_case);
    const auto result = trainer.fit_encode(pq_input);

    pq_artifacts.pq_codes = result.codes;
    pq_artifacts.pq_codebook = result.codebook;
    pq_artifacts.pq_m = result.m;
    pq_artifacts.pq_k = result.k;
    pq_artifacts.pq_d_sub = result.d_sub;
    pq_artifacts.build_ms = result.total_ms;
    if (build_pq_aosoa) {
        build_pq_code_aosoa_artifact(
            dataset, pq_artifacts, kPqCodeAosoaTile, pq_case.num_threads);
    }

    if (use_pq_cache && !pq_cache_dir.empty()) {
        pq_cache.save(
            pq_cache_key,
            pq_artifacts.pq_codebook.data(),
            pq_artifacts.pq_codes.data());
    }
}

}  // namespace dataset
}  // namespace insituann

#endif
