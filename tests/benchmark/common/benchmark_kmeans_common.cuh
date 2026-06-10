#ifndef INSITUANN_TESTS_BENCHMARK_KMEANS_COMMON_CUH
#define INSITUANN_TESTS_BENCHMARK_KMEANS_COMMON_CUH

#include "cuda/dataset/dataset.cuh"
#include "cuda/dataset/common/dataset_spec.h"
#include "cuda/clustering/kmeans/kmeans_policy.cuh"
#include "cuda/utils/pch.h"

#include <stdexcept>
#include <string>

namespace insituann::bench::kmeans_common {

struct BenchmarkKMeansConfig {
    int kmeans_iters = 10;
    bool use_minibatch = false;
    float train_sample_ratio = 1.0f;
    int train_max_samples = 0;
    KMeansTrainStrategy train_strategy = KMeansTrainStrategy::FullLloyd;
    int progressive_stage1_samples = 50000000;
    int progressive_stage2_samples = 200000000;
    int fast_ivf_train_samples = 50000000;
    KMeansFinalAssignStrategy final_assign_strategy = KMeansFinalAssignStrategy::Exact;
    bool cluster_only = false;
    KMeansReorderPolicy reorder_policy = KMeansReorderPolicy::Standard;
};

inline KMeansTrainStrategy parse_kmeans_train_strategy_arg(const std::string& value) {
    if (value == "full" || value == "full-lloyd") return KMeansTrainStrategy::FullLloyd;
    if (value == "subset") return KMeansTrainStrategy::Subset;
    if (value == "minibatch" || value == "mini-batch") return KMeansTrainStrategy::MiniBatch;
    if (value == "progressive-prefix" || value == "progressive_prefix" || value == "progressive") {
        return KMeansTrainStrategy::ProgressivePrefix;
    }
    if (value == "fast-ivf" || value == "fast_ivf" || value == "fastivf") {
        return KMeansTrainStrategy::FastIVF;
    }
    throw std::invalid_argument("unknown kmeans train strategy: " + value);
}

inline KMeansFinalAssignStrategy parse_kmeans_final_assign_arg(const std::string& value) {
    if (value == "exact") return KMeansFinalAssignStrategy::Exact;
    if (value == "cagra") return KMeansFinalAssignStrategy::Cagra;
    throw std::invalid_argument("unknown kmeans final assign strategy: " + value);
}

inline KMeansSpec make_benchmark_kmeans_spec(const BenchmarkKMeansConfig& cfg) {
    return make_kmeans_spec(
        cfg.use_minibatch,
        cfg.kmeans_iters,
        cfg.train_sample_ratio,
        cfg.train_max_samples,
        KMeansAssignOperator::Kmeans,
        KMeansComputePrecision::Tf32,
        cfg.train_strategy,
        cfg.progressive_stage1_samples,
        cfg.progressive_stage2_samples,
        cfg.fast_ivf_train_samples,
        cfg.final_assign_strategy,
        cfg.cluster_only,
        cfg.reorder_policy);
}

inline std::string benchmark_kmeans_algo_tag(const BenchmarkKMeansConfig& cfg) {
    return make_kmeans_algo_tag(make_benchmark_kmeans_spec(cfg));
}

inline bool parse_cluster_only_arg(const std::string& mode) {
    return mode == "cluster-only" || mode == "cluster_only" ||
           mode == "no-reorder" || mode == "noreorder" || mode == "1";
}

inline void parse_kmeans_cli_tail(
    BenchmarkKMeansConfig& cfg,
    int argc,
    char** argv,
    int& pos)
{
    if (argc > pos) cfg.train_strategy = parse_kmeans_train_strategy_arg(argv[pos++]);
    if (argc > pos) {
        if (cfg.train_strategy == KMeansTrainStrategy::FastIVF) cfg.fast_ivf_train_samples = std::stoi(argv[pos]);
        else cfg.progressive_stage1_samples = std::stoi(argv[pos]);
        ++pos;
    }
    if (argc > pos) {
        if (cfg.train_strategy == KMeansTrainStrategy::FastIVF) cfg.final_assign_strategy = parse_kmeans_final_assign_arg(argv[pos]);
        else cfg.progressive_stage2_samples = std::stoi(argv[pos]);
        ++pos;
    }
    if (argc > pos) cfg.kmeans_iters = std::stoi(argv[pos++]);
    if (argc > pos) cfg.cluster_only = parse_cluster_only_arg(argv[pos++]);
    cfg.use_minibatch = cfg.train_strategy == KMeansTrainStrategy::MiniBatch;
}

inline void build_cluster_dataset_for_benchmark(
    ClusterDataset& dataset,
    int n_total_vectors,
    int vector_dim,
    int n_clusters,
    float* h_objective,
    float* h_data,
    DistanceType distance_mode,
    unsigned int seed,
    int batch_size,
    int device_id,
    insituann::ownership::BufferOwner input_owner,
    const insituann::dataset::DatasetSpec& dataset_spec,
    const BenchmarkKMeansConfig& kmeans_cfg,
    const std::string& raw_base_path = "")
{
    dataset.init_with_kmeans(
        n_total_vectors,
        vector_dim,
        n_clusters,
        h_objective,
        h_data,
        kmeans_cfg.kmeans_iters,
        kmeans_cfg.use_minibatch,
        distance_mode,
        seed,
        batch_size,
        device_id,
        input_owner,
        kmeans_cfg.train_sample_ratio,
        kmeans_cfg.train_max_samples,
        kmeans_cfg.train_strategy,
        kmeans_cfg.progressive_stage1_samples,
        kmeans_cfg.progressive_stage2_samples,
        kmeans_cfg.fast_ivf_train_samples,
        kmeans_cfg.final_assign_strategy,
        kmeans_cfg.cluster_only,
        insituann::dataset::dataset_key_name(dataset_spec),
        benchmark_kmeans_algo_tag(kmeans_cfg),
        true,
        kmeans_cfg.reorder_policy,
        raw_base_path);
}

}  // namespace insituann::bench::kmeans_common

#endif  // INSITUANN_TESTS_BENCHMARK_KMEANS_COMMON_CUH
