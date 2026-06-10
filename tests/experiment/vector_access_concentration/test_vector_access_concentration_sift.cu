#include "dataset/common/dataset_spec.h"
#include "clustering/kmeans/kmeans_cluster_only.cuh"
#include "search/kernels/coarse/topk/coarse_probe_counts.cuh"
#include "sift_dataset.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Config {
    std::string size = "1B";
    std::vector<int> n_lists_values = {524288};
    std::string algo_tag = "kmeans-fast-ivf-train50000000-final-exact-op-kmeans-prec-tf32-iters10";
    std::vector<double> ratios = {0.0078125, 0.015625, 0.03125};
    int max_queries = 10000;
    std::string output_csv =
        "tests/experiment/vector_access_concentration/vector_access_sift1b_fastivf.csv";
    int query_batch = 128;
    int cluster_tile = 0;
    int kmeans_iters = 10;
    int train_samples = 50000000;
};

struct ClusterInputs {
    std::vector<float> centroids;
    std::vector<int> cluster_counts;
    int n_clusters = 0;
    int dim = 0;
    std::string source;
};

std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> values;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const int value = std::stoi(item);
        if (value <= 0) {
            throw std::runtime_error("integer list values must be positive: " + item);
        }
        values.push_back(value);
    }
    if (values.empty()) {
        throw std::runtime_error("integer list is empty");
    }
    return values;
}

std::vector<double> parse_ratios(const std::string& s) {
    std::vector<double> ratios;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const double ratio = std::stod(item);
        if (ratio <= 0.0) {
            throw std::runtime_error("ratio must be positive: " + item);
        }
        ratios.push_back(ratio);
    }
    if (ratios.empty()) {
        throw std::runtime_error("ratio list is empty");
    }
    return ratios;
}

Config parse_args(int argc, char** argv) {
    Config cfg;
    if (argc > 1) cfg.size = argv[1];
    if (argc > 2) cfg.n_lists_values = parse_ints(argv[2]);
    if (argc > 3) cfg.algo_tag = argv[3];
    if (argc > 4) cfg.ratios = parse_ratios(argv[4]);
    if (argc > 5) cfg.max_queries = std::stoi(argv[5]);
    if (argc > 6) cfg.output_csv = argv[6];
    if (argc > 7) cfg.query_batch = std::stoi(argv[7]);
    if (argc > 8) cfg.cluster_tile = std::stoi(argv[8]);
    if (argc > 9) cfg.kmeans_iters = std::stoi(argv[9]);
    if (argc > 10) cfg.train_samples = std::stoi(argv[10]);

    if (cfg.max_queries <= 0 || cfg.query_batch <= 0 ||
        cfg.cluster_tile < 0 || cfg.kmeans_iters <= 0 || cfg.train_samples <= 0) {
        throw std::runtime_error("max_queries/query_batch/kmeans_iters/train_samples must be positive and cluster_tile must be non-negative");
    }
    return cfg;
}

void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog
        << " [size] [n_lists_csv] [algo_tag] [ratios] [max_queries] [output_csv]"
        << " [query_batch] [cluster_tile] [kmeans_iters] [train_samples]\n"
        << "Example: " << prog << " 1B 524288 "
        << "kmeans-fast-ivf-train50000000-final-exact-op-kmeans-prec-tf32-iters10 "
        << "0.0078125,0.015625,0.03125 10000 "
        << "tests/experiment/vector_access_concentration/vector_access_sift1b_fastivf.csv "
        << "128 65536 10 50000000\n"
        << "Example multi-nlist: " << prog << " 1B 524288,262144,131072,65536,32768 "
        << "kmeans-fast-ivf-train100000000-final-exact-op-kmeans-prec-tf32-iters10 "
        << "0.0078125,0.015625,0.03125 10000 "
        << "tests/experiment/vector_access_concentration/vector_access_sift1b_train100m_iters10_all_nlists.csv "
        << "128 65536 10 100000000\n";
}

int nprobe_from_ratio(double ratio, int n_lists) {
    const auto rounded = static_cast<int>(std::llround(ratio * n_lists));
    return std::max(1, std::min(n_lists, rounded));
}

int effective_cluster_tile(const Config& cfg, int n_lists) {
    return cfg.cluster_tile > 0 ? cfg.cluster_tile : n_lists;
}

ClusterInputs build_cluster_inputs(
    const Config& cfg,
    const std::string& dataset_name,
    const insituann::dataset::DatasetSpec& spec,
    const float* h_base,
    size_t n_base,
    int n_lists) {
    std::cout << "[VectorAccess] clustering with InSituANN cluster-only"
              << " n_lists=" << n_lists
              << " iters=" << cfg.kmeans_iters
              << " train_samples=" << cfg.train_samples
              << std::endl;

    KMeansClusterOnlyConfig cluster_cfg;
    cluster_cfg.n = static_cast<int>(n_base);
    cluster_cfg.dim = spec.dim;
    cluster_cfg.k = n_lists;
    cluster_cfg.iters = cfg.kmeans_iters;
    cluster_cfg.seed = 1234;
    cluster_cfg.train_samples = cfg.train_samples;
    cluster_cfg.device_id = 0;
    cluster_cfg.dist = L2_DISTANCE;
    cluster_cfg.precision = KMeansComputePrecision::Tf32;
    cluster_cfg.final_assign_strategy = KMeansFinalAssignStrategy::Exact;

    KMeansClusterOnlyResult cluster_result;
    if (!kmeans_fast_ivf_cluster_only(cluster_cfg, h_base, &cluster_result)) {
        throw std::runtime_error("kmeans_fast_ivf_cluster_only failed");
    }

    ClusterInputs out;
    out.n_clusters = n_lists;
    out.dim = spec.dim;
    out.source = "InSituANNClusterOnly:" + dataset_name;
    out.centroids = std::move(cluster_result.centroids);
    out.cluster_counts = std::move(cluster_result.counts);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);
        const auto spec = insituann::dataset::make_dataset_spec(
            insituann::dataset::DatasetFamily::SIFT,
            cfg.size,
            128,
            L2_DISTANCE);
        const std::string dataset_name = insituann::dataset::dataset_key_name(spec);

        float* h_base = nullptr;
        const std::string base_path = insituann::dataset::SIFTDataset::base_path(cfg.size);
        auto binfo = insituann::dataset::SIFTDataset::load_bvecs_pinned(
            base_path,
            &h_base,
            spec.n_vectors);
        if (!h_base || binfo.n == 0 || binfo.dim != spec.dim) {
            insituann::dataset::SIFTDataset::free_pinned(h_base);
            throw std::runtime_error("failed to load SIFT base from " + base_path);
        }

        float* h_query = nullptr;
        const std::string query_path = insituann::dataset::SIFTDataset::query_path();
        auto qinfo = insituann::dataset::SIFTDataset::load_bvecs_pinned(
            query_path,
            &h_query,
            static_cast<size_t>(cfg.max_queries));
        if (!h_query || qinfo.n == 0 || qinfo.dim != spec.dim) {
            insituann::dataset::SIFTDataset::free_pinned(h_query);
            insituann::dataset::SIFTDataset::free_pinned(h_base);
            throw std::runtime_error("failed to load SIFT queries from " + query_path);
        }

        const std::filesystem::path out_path(cfg.output_csv);
        if (out_path.has_parent_path()) {
            std::filesystem::create_directories(out_path.parent_path());
        }
        std::ofstream out(cfg.output_csv);
        if (!out) {
            insituann::dataset::SIFTDataset::free_pinned(h_query);
            insituann::dataset::SIFTDataset::free_pinned(h_base);
            throw std::runtime_error("cannot open output csv: " + cfg.output_csv);
        }

        out << "dataset,size,n_lists,algo_tag,ratio,n_probes,cluster_id,"
            << "cluster_count,access_count,vector_access\n";

        std::cout << "[VectorAccess] dataset=" << dataset_name
                  << " base=" << binfo.n
                  << " queries=" << qinfo.n
                  << " n_lists_values=";
        for (size_t i = 0; i < cfg.n_lists_values.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << cfg.n_lists_values[i];
        }
        std::cout << " algo_tag=" << cfg.algo_tag << std::endl;

        for (int n_lists : cfg.n_lists_values) {
            ClusterInputs clusters = build_cluster_inputs(
                cfg, dataset_name, spec, h_base, binfo.n, n_lists);
            const int n_clusters = clusters.n_clusters;

            insituann::coarse::CoarseProbeCountConfig probe_cfg;
            probe_cfg.query_batch = cfg.query_batch;
            probe_cfg.cluster_tile = effective_cluster_tile(cfg, n_lists);

            std::cout << "[VectorAccess] n_lists=" << n_lists
                      << " cluster_tile=" << probe_cfg.cluster_tile
                      << " cluster_source=" << clusters.source << std::endl;

            for (double ratio : cfg.ratios) {
                const int n_probes = nprobe_from_ratio(ratio, n_lists);
                auto access_counts = insituann::coarse::coarse_l2_probe_counts(
                    h_query,
                    static_cast<int>(qinfo.n),
                    spec.dim,
                    clusters.centroids.data(),
                    n_clusters,
                    n_probes,
                    probe_cfg);

                long long total_vector_access = 0;
                for (int cid = 0; cid < n_clusters; ++cid) {
                    const long long access_count = access_counts[static_cast<size_t>(cid)];
                    const long long cluster_count = clusters.cluster_counts[static_cast<size_t>(cid)];
                    const long long vector_access = access_count * cluster_count;
                    total_vector_access += vector_access;
                    out << dataset_name << ','
                        << cfg.size << ','
                        << n_lists << ','
                        << cfg.algo_tag << ','
                        << ratio << ','
                        << n_probes << ','
                        << cid << ','
                        << cluster_count << ','
                        << access_count << ','
                        << vector_access << '\n';
                }
                std::cout << "[VectorAccess] n_lists=" << n_lists
                          << " ratio=" << ratio
                          << " n_probes=" << n_probes
                          << " total_vector_access=" << total_vector_access
                          << std::endl;
            }
        }

        insituann::dataset::SIFTDataset::free_pinned(h_query);
        insituann::dataset::SIFTDataset::free_pinned(h_base);
        std::cout << "[VectorAccess] wrote " << cfg.output_csv << std::endl;
        return 0;
    } catch (const std::exception& e) {
        print_usage(argv[0]);
        std::cerr << "[VectorAccess] ERROR: " << e.what() << std::endl;
        return 1;
    }
}
