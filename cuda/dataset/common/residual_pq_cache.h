#ifndef INSITUANN_CUDA_DATASET_COMMON_RESIDUAL_PQ_CACHE_H
#define INSITUANN_CUDA_DATASET_COMMON_RESIDUAL_PQ_CACHE_H

#include <cstdint>
#include <string>
#include <vector>

namespace insituann {
namespace dataset {

struct ResidualPQCacheKey {
    std::string dataset_name;
    int n_vectors = 0;
    int dim = 0;
    int n_lists = 0;
    std::string kmeans_algo_tag;
    int pq_m = 0;
    int pq_k = 0;
    int pq_d_sub = 0;
    int pq_iters = 0;
    std::string trainer_tag = "gpu-ooc-v1";
    std::string train_tag = "full";
};

inline std::string make_residual_pq_algo_tag(const ResidualPQCacheKey& key) {
    return "rpq-M" + std::to_string(key.pq_m) +
           "-K" + std::to_string(key.pq_k) +
           "-dsub" + std::to_string(key.pq_d_sub) +
           "-iters" + std::to_string(key.pq_iters) +
           "-" + key.train_tag +
           "-" + key.trainer_tag;
}

enum class ResidualPQCacheStatus {
    Miss,
    CodebookHitOnly,
    FullHit,
};

struct ResidualPQCacheResult {
    ResidualPQCacheStatus status = ResidualPQCacheStatus::Miss;
    std::vector<float> codebook;   // [M, K, d_sub]
    std::vector<uint8_t> codes;    // [N, M], cluster-reordered
    int pq_m = 0;
    int pq_k = 0;
    int pq_d_sub = 0;
};

class ResidualPQCache {
public:
    explicit ResidualPQCache(const std::string& cache_dir = "");

    ResidualPQCacheResult try_load(const ResidualPQCacheKey& key) const;
    void save(
        const ResidualPQCacheKey& key,
        const float* codebook,
        const uint8_t* codes) const;

    std::string get_cache_dir() const { return cache_dir_; }
    std::string get_entry_path(const ResidualPQCacheKey& key) const;

private:
    std::string cache_dir_;

    std::string safe_tag(const std::string& s) const;
    bool validate_meta(const std::string& meta_path, const ResidualPQCacheKey& key) const;
    bool load_codebook(
        const std::string& path,
        const ResidualPQCacheKey& key,
        std::vector<float>& out) const;
    bool load_codes(
        const std::string& path,
        const ResidualPQCacheKey& key,
        std::vector<uint8_t>& out) const;
    void write_meta(
        const std::string& path,
        const ResidualPQCacheKey& key,
        const std::string& pq_algo_tag) const;
};

}  // namespace dataset
}  // namespace insituann

#endif  // INSITUANN_CUDA_DATASET_COMMON_RESIDUAL_PQ_CACHE_H
