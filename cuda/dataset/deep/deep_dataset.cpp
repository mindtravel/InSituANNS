#include "deep_dataset.h"
#include "dataset/common/binary_format.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>

namespace insituann {
namespace dataset {

DEEPDataset::DatasetInfo DEEPDataset::load_fbin_pinned(
    const std::string& filepath,
    float** h_data,
    size_t n_max
) {
    auto info = BinaryFormat::load_fbin_pinned(filepath, h_data, n_max);
    return {info.n, info.dim, info.data_size};
}

DEEPDataset::DatasetInfo DEEPDataset::load_ibin_pinned(
    const std::string& filepath,
    int** h_data,
    size_t n_max
) {
    auto info = BinaryFormat::load_ibin_pinned(filepath, h_data, n_max);
    return {info.n, info.dim, info.data_size};
}

void DEEPDataset::free_pinned(void* h_data) {
    BinaryFormat::free_pinned(h_data);
}

DEEPDataset::DatasetInfo DEEPDataset::get_file_info(const std::string& filepath) {
    auto info = BinaryFormat::get_file_info(filepath);
    return {info.n, info.dim, info.data_size};
}

std::string DEEPDataset::get_base_path(const std::string& data_root) {
    return data_root + "/base.1B.fbin";
}

std::string DEEPDataset::get_query_path(const std::string& data_root) {
    return data_root + "/query.public.10K.fbin";
}

std::string DEEPDataset::get_gt_path(const std::string& data_root, const std::string& size_str) {
    if (size_str == "1B") {
        return data_root + "/groundtruth.public.10K.ibin";
    } else {
        return data_root + "/gnd/idx_" + size_str + ".ibin";
    }
}

bool DEEPDataset::load_ground_truth(
    const std::string& dataset_name,
    int** gt_indices,
    float** gt_distances,
    int& n_queries,
    int& k_gt,
    const std::string& gnd_dir
) {
    *gt_indices = nullptr;
    if (gt_distances) *gt_distances = nullptr;
    n_queries = 0;
    k_gt = 0;

    std::string name_lower = dataset_name;
    for (char& c : name_lower) c = std::tolower(c);

    if (name_lower.find("deep") == std::string::npos) {
        return false;
    }

    std::string size_str;
    if (name_lower.find("deep1b") != std::string::npos ||
        name_lower.find("deep1000m") != std::string::npos) {
        size_str = "1B";
    } else if (name_lower.find("deep100m") != std::string::npos) {
        size_str = "100M";
    } else if (name_lower.find("deep10m") != std::string::npos) {
        size_str = "10M";
    } else if (name_lower.find("deep1m") != std::string::npos) {
        size_str = "1M";
    } else {
        std::cerr << "[DEEPDataset] Unknown DEEP dataset size: " << dataset_name << std::endl;
        return false;
    }

    const char* idx_env_name = nullptr;
    const char* dist_env_name = nullptr;
    if (size_str == "1B") {
        idx_env_name = "INSITUANN_DEEP_GT_1B";
        dist_env_name = "INSITUANN_DEEP_GT_DIST_1B";
    } else if (size_str == "100M") {
        idx_env_name = "INSITUANN_DEEP_GT_100M";
        dist_env_name = "INSITUANN_DEEP_GT_DIST_100M";
    } else if (size_str == "10M") {
        idx_env_name = "INSITUANN_DEEP_GT_10M";
        dist_env_name = "INSITUANN_DEEP_GT_DIST_10M";
    }

    std::string idx_path;
    std::string dis_path;
    if (!gnd_dir.empty()) {
        if (size_str == "1B") {
            idx_path = gnd_dir + "/../groundtruth.public.10K.ibin";
            dis_path = gnd_dir + "/../groundtruth.public.10K.fbin";
        } else {
            idx_path = gnd_dir + "/idx_" + size_str + ".ibin";
            dis_path = gnd_dir + "/dis_" + size_str + ".fbin";
        }
    } else {
        const char* idx_env = idx_env_name ? std::getenv(idx_env_name) : nullptr;
        if (!idx_env || !*idx_env) {
            std::cerr << "[DEEPDataset] Missing ground truth path env "
                      << (idx_env_name ? idx_env_name : "<unknown>")
                      << "; source scripts/env/local_paths.sh or set it explicitly"
                      << std::endl;
            return false;
        }
        idx_path = idx_env;
        const char* dist_env = dist_env_name ? std::getenv(dist_env_name) : nullptr;
        if (dist_env && *dist_env) dis_path = dist_env;
    }

    int idx_n = 0, idx_dim = 0;
    if (!BinaryFormat::load_ibin_to_host(idx_path, gt_indices, idx_n, idx_dim)) {
        std::cerr << "[DEEPDataset] Failed to load ground truth indices from "
                  << (idx_env_name ? idx_env_name : "gnd_dir")
                  << ": " << idx_path << std::endl;
        return false;
    }

    n_queries = idx_n;
    k_gt = idx_dim;

    if (gt_distances) {
        int dis_n = 0, dis_dim = 0;
        if (dis_path.empty()) {
            *gt_distances = nullptr;
        } else if (!BinaryFormat::load_fbin_to_host(dis_path, gt_distances, dis_n, dis_dim)) {
            std::cerr << "[DEEPDataset] Failed to load ground truth distances from "
                      << (dist_env_name ? dist_env_name : "gnd_dir")
                      << ": " << dis_path << std::endl;
            delete[] *gt_indices;
            *gt_indices = nullptr;
            return false;
        } else {
            if (dis_n != n_queries || dis_dim != k_gt) {
                std::cerr << "[DEEPDataset] Mismatch: indices (" << n_queries << "x" << k_gt
                          << ") vs distances (" << dis_n << "x" << dis_dim << ")" << std::endl;
                delete[] *gt_indices;
                delete[] *gt_distances;
                *gt_indices = nullptr;
                *gt_distances = nullptr;
                return false;
            }
        }
    }

    std::cerr << "[DEEPDataset] Loaded ground truth: " << n_queries << " queries, top-" << k_gt
              << " from " << size_str << std::endl;
    return true;
}

} // namespace dataset
} // namespace insituann
