#ifndef INSITUANN_CUDA_DATASET_COMMON_CLUSTER_CACHE_H
#define INSITUANN_CUDA_DATASET_COMMON_CLUSTER_CACHE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../../utils/pch.h"

namespace insituann {
namespace dataset {

class ClusterCache {
public:
    struct CacheMeta {
        std::string dataset_name;
        int n_lists = 0;
        std::string algo_tag;
        int n_vectors = 0;
        int n_dim = 0;
        int n_clusters_actual = 0;
        double elapsed_sec = 0.0;
        int kmeans_iters = 0;
        bool use_minibatch = false;
        std::string metric = "euclidean";
    };

    struct CacheResult {
        bool hit = false;
        std::string entry_dir;
        std::vector<float> centroids;
        std::vector<idx_t> reordered_indices;
        std::vector<int> cluster_counts;
        std::vector<idx_t> cluster_offsets;
        CacheMeta meta;
    };

    explicit ClusterCache(const std::string& cache_dir = "");

    CacheResult try_load(
        const std::string& dataset_name,
        int n_lists,
        const std::string& algo_tag);

    bool exists(
        const std::string& dataset_name,
        int n_lists,
        const std::string& algo_tag) const;

    void save(
        const std::string& dataset_name,
        int n_lists,
        const std::string& algo_tag,
        const float* centroids,
        const idx_t* reordered_indices,
        const int* cluster_counts,
        const idx_t* cluster_offsets,
        int n_clusters,
        int n_vectors,
        int n_dim,
        const std::string& extra_meta_json = "{}");

    void remove(
        const std::string& dataset_name,
        int n_lists,
        const std::string& algo_tag);

    std::string get_cache_dir() const { return cache_dir_; }

    std::string get_entry_path(
        const std::string& dataset_name,
        int n_lists,
        const std::string& algo_tag) const;

    void list_entries() const;

private:
    std::string cache_dir_;

    std::string safe_tag(const std::string& s) const;
    bool load_fbin_format(const std::string& entry_dir, CacheResult& result);
    bool load_npy_format(const std::string& entry_dir, CacheResult& result);
    bool parse_meta_json(const std::string& meta_path, CacheMeta& meta) const;
};

} // namespace dataset
} // namespace insituann

#endif
