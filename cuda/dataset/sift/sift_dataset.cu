#include "sift_dataset.h"
#include "../common/binary_format.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <iostream>
#include <sys/stat.h>

namespace insituann {
namespace dataset {

namespace {

bool file_exists(const std::string& path) {
    struct stat st;
    return !path.empty() && stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

long long file_size_bytes(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return -1;
    return static_cast<long long>(st.st_size);
}

bool has_suffix(const std::string& path, const std::string& suffix) {
    return path.size() >= suffix.size() &&
           path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string getenv_string(const char* name) {
    const char* value = std::getenv(name);
    return (value && value[0] != '\0') ? std::string(value) : std::string();
}

std::string require_env_string(const char* name) {
    const std::string value = getenv_string(name);
    if (value.empty()) {
        throw std::runtime_error(std::string("Required environment variable is not set: ") + name);
    }
    return value;
}

bool read_u32_header(const std::string& path, uint32_t& n, uint32_t& dim) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    const bool ok = std::fread(&n, sizeof(uint32_t), 1, f) == 1 &&
                    std::fread(&dim, sizeof(uint32_t), 1, f) == 1;
    std::fclose(f);
    return ok;
}

bool is_header_u8bin(const std::string& path) {
    uint32_t n = 0, dim = 0;
    if (!read_u32_header(path, n, dim) || n == 0 || dim == 0) return false;
    const long long size = file_size_bytes(path);
    if (size < 8) return false;
    const unsigned long long expected = 8ULL +
        static_cast<unsigned long long>(n) * static_cast<unsigned long long>(dim);
    return static_cast<unsigned long long>(size) == expected;
}

SIFTDataset::DatasetInfo load_u8bin_as_float_pinned(
    const std::string& filepath,
    float** h_data,
    size_t n_max
) {
    uint32_t n_file = 0, dim_file = 0;
    if (!read_u32_header(filepath, n_file, dim_file)) {
        throw std::runtime_error("Failed to read u8bin header: " + filepath);
    }
    const size_t n = n_max > 0 ? std::min(n_max, static_cast<size_t>(n_file)) : static_cast<size_t>(n_file);
    const int dim = static_cast<int>(dim_file);
    const size_t data_bytes = n * static_cast<size_t>(dim) * sizeof(float);
    *h_data = static_cast<float*>(BinaryFormat::allocate_pinned(data_bytes));

    FILE* f = std::fopen(filepath.c_str(), "rb");
    if (!f) {
        BinaryFormat::free_pinned(*h_data);
        *h_data = nullptr;
        throw std::runtime_error("Cannot open file: " + filepath);
    }
    std::fseek(f, 8, SEEK_SET);

    const size_t chunk_size = 100000;
    std::vector<uint8_t> raw(chunk_size * static_cast<size_t>(dim));
    for (size_t offset = 0; offset < n; offset += chunk_size) {
        const size_t chunk_n = std::min(chunk_size, n - offset);
        const size_t bytes = chunk_n * static_cast<size_t>(dim);
        if (std::fread(raw.data(), 1, bytes, f) != bytes) {
            std::fclose(f);
            BinaryFormat::free_pinned(*h_data);
            *h_data = nullptr;
            throw std::runtime_error("Failed to read u8bin chunk at offset " + std::to_string(offset));
        }
        float* dst = *h_data + offset * static_cast<size_t>(dim);
        for (size_t i = 0; i < chunk_n; ++i) {
            for (int d = 0; d < dim; ++d) {
                dst[i * static_cast<size_t>(dim) + static_cast<size_t>(d)] =
                    static_cast<float>(raw[i * static_cast<size_t>(dim) + static_cast<size_t>(d)]);
            }
        }
    }
    std::fclose(f);
    return {n, dim, data_bytes};
}

SIFTDataset::DatasetInfo load_u8bin_pinned(
    const std::string& filepath,
    uint8_t** h_data,
    size_t n_max
) {
    uint32_t n_file = 0, dim_file = 0;
    if (!read_u32_header(filepath, n_file, dim_file)) {
        throw std::runtime_error("Failed to read u8bin header: " + filepath);
    }
    const size_t n = n_max > 0 ? std::min(n_max, static_cast<size_t>(n_file)) : static_cast<size_t>(n_file);
    const int dim = static_cast<int>(dim_file);
    const size_t data_bytes = n * static_cast<size_t>(dim) * sizeof(uint8_t);
    *h_data = static_cast<uint8_t*>(BinaryFormat::allocate_pinned(data_bytes));

    FILE* f = std::fopen(filepath.c_str(), "rb");
    if (!f) {
        BinaryFormat::free_pinned(*h_data);
        *h_data = nullptr;
        throw std::runtime_error("Cannot open file: " + filepath);
    }
    std::fseek(f, 8, SEEK_SET);
    if (std::fread(*h_data, 1, data_bytes, f) != data_bytes) {
        std::fclose(f);
        BinaryFormat::free_pinned(*h_data);
        *h_data = nullptr;
        throw std::runtime_error("Failed to read u8bin values: " + filepath);
    }
    std::fclose(f);
    return {n, dim, data_bytes};
}

std::string size_env_suffix(const std::string& size_str) {
    if (size_str == "1000M" || size_str == "1B") return "1B";
    return size_str;
}

std::string sift_gt_env_path(const std::string& size_str) {
    const std::string env_name = "INSITUANN_SIFT_GT_" + size_env_suffix(size_str);
    return getenv_string(env_name.c_str());
}

std::string sift_gt_dist_env_path(const std::string& size_str) {
    const std::string env_name = "INSITUANN_SIFT_GT_DIST_" + size_env_suffix(size_str);
    return getenv_string(env_name.c_str());
}

} // namespace



std::string SIFTDataset::default_root() {
    return require_env_string("INSITUANN_SIFT_ROOT");
}

std::string SIFTDataset::base_path(const std::string& size_label, const std::string& data_root) {
    (void)data_root;
    const std::string suffix = size_env_suffix(size_label);

    auto env_path = [](const char* name) {
        return getenv_string(name);
    };

    if (suffix == "1M") {
        const std::string path_100m = env_path("INSITUANN_SIFT_BASE_100M");
        if (!path_100m.empty()) return path_100m;
        return require_env_string("INSITUANN_SIFT_BASE_1B");
    }
    if (suffix == "10M") {
        const std::string path_10m = env_path("INSITUANN_SIFT_BASE_10M");
        if (!path_10m.empty()) return path_10m;
        const std::string path_100m = env_path("INSITUANN_SIFT_BASE_100M");
        if (!path_100m.empty()) return path_100m;
        return require_env_string("INSITUANN_SIFT_BASE_1B");
    }
    if (suffix == "100M") {
        const std::string path_100m = env_path("INSITUANN_SIFT_BASE_100M");
        if (!path_100m.empty()) return path_100m;
        return require_env_string("INSITUANN_SIFT_BASE_1B");
    }
    return require_env_string("INSITUANN_SIFT_BASE_1B");
}

std::string SIFTDataset::query_path(const std::string& data_root) {
    (void)data_root;
    return require_env_string("INSITUANN_SIFT_QUERY");
}

std::string SIFTDataset::groundtruth_path(const std::string& size_label, const std::string& gnd_dir) {
    if (!gnd_dir.empty() && file_exists(gnd_dir)) return gnd_dir;
    std::string env_name = "INSITUANN_SIFT_GT_";
    env_name += size_env_suffix(size_label);
    return require_env_string(env_name.c_str());
}

SIFTDataset::DatasetInfo SIFTDataset::get_file_info(const std::string& filepath) {
    auto info = is_header_u8bin(filepath)
        ? BinaryFormat::read_header_ibin(filepath)
        : BinaryFormat::get_file_info(filepath);
    const size_t bytes = is_header_u8bin(filepath)
        ? info.n * static_cast<size_t>(info.dim) * sizeof(float)
        : info.data_size;
    return {info.n, info.dim, bytes};
}

SIFTDataset::DatasetInfo SIFTDataset::load_bvecs_pinned(
    const std::string& filepath,
    float** h_data,
    size_t n_max
) {
    if (is_header_u8bin(filepath)) {
        return load_u8bin_as_float_pinned(filepath, h_data, n_max);
    }
    auto info = BinaryFormat::load_bvecs_pinned(filepath, h_data, n_max);
    return {info.n, info.dim, info.data_size};
}

SIFTDataset::DatasetInfo SIFTDataset::load_bvecs_u8_pinned(
    const std::string& filepath,
    uint8_t** h_data,
    size_t n_max
) {
    if (is_header_u8bin(filepath)) {
        return load_u8bin_pinned(filepath, h_data, n_max);
    }
    auto info = BinaryFormat::load_bvecs_pinned_u8(filepath, h_data, n_max);
    return {info.n, info.dim, info.data_size};
}

SIFTDataset::DatasetInfo SIFTDataset::load_fvecs_pinned(
    const std::string& filepath,
    float** h_data,
    size_t n_max
) {
    auto info = BinaryFormat::load_fvecs_pinned(filepath, h_data, n_max);
    return {info.n, info.dim, info.data_size};
}

SIFTDataset::DatasetInfo SIFTDataset::load_ivecs_pinned(
    const std::string& filepath,
    int** h_data,
    size_t n_max
) {
    auto info = BinaryFormat::load_ivecs_pinned(filepath, h_data, n_max);
    return {info.n, info.dim, info.data_size};
}

void SIFTDataset::free_pinned(void* h_data) {
    BinaryFormat::free_pinned(h_data);
}

size_t SIFTDataset::load_bvecs_chunk(
    const std::string& filepath,
    float* h_data,
    size_t n_start,
    size_t n_read
) {
    return BinaryFormat::load_bvecs_chunk(filepath, h_data, n_start, n_read);
}

size_t SIFTDataset::load_bvecs_u8_chunk(
    const std::string& filepath,
    uint8_t* h_data,
    size_t n_start,
    size_t n_read
) {
    return BinaryFormat::load_bvecs_chunk_u8(filepath, h_data, n_start, n_read);
}

bool SIFTDataset::load_ground_truth(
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

    // 解析数据集名称，提取尺寸
    std::string size_str;
    std::string name_lower = dataset_name;
    for (char& c : name_lower) c = std::tolower(c);

    if (name_lower.find("sift1b") != std::string::npos ||
        name_lower.find("sift1000m") != std::string::npos) {
        size_str = "1000M";
    } else if (name_lower.find("sift100m") != std::string::npos) {
        size_str = "100M";
    } else if (name_lower.find("sift10m") != std::string::npos) {
        size_str = "10M";
    } else if (name_lower.find("sift1m") != std::string::npos ||
               name_lower.find("sift-128") != std::string::npos) {
        size_str = "1M";
    } else if (name_lower.find("sift500m") != std::string::npos) {
        size_str = "500M";
    } else if (name_lower.find("sift200m") != std::string::npos) {
        size_str = "200M";
    } else if (name_lower.find("sift50m") != std::string::npos) {
        size_str = "50M";
    } else if (name_lower.find("sift20m") != std::string::npos) {
        size_str = "20M";
    } else if (name_lower.find("sift5m") != std::string::npos) {
        size_str = "5M";
    } else if (name_lower.find("sift2m") != std::string::npos) {
        size_str = "2M";
    } else {
        std::cerr << "[SIFTDataset] Unknown SIFT dataset size: " << dataset_name << std::endl;
        return false;
    }

    std::string idx_path = groundtruth_path(size_str, gnd_dir);
    std::string dis_path = sift_gt_dist_env_path(size_str);

    int idx_n = 0, idx_dim = 0;
    const bool gt_is_header_bin = has_suffix(idx_path, ".bin") || has_suffix(idx_path, ".ibin");
    const bool loaded_gt = gt_is_header_bin
        ? BinaryFormat::load_ibin_to_host(idx_path, gt_indices, idx_n, idx_dim)
        : BinaryFormat::load_ivecs_to_host(idx_path, gt_indices, idx_n, idx_dim);
    if (!loaded_gt) {
        std::cerr << "[SIFTDataset] Failed to load ground truth indices: " << idx_path << std::endl;
        return false;
    }

    n_queries = idx_n;
    k_gt = idx_dim;

    // 距离文件是可选的；未配置时只加载 ground-truth indices。
    if (gt_distances && !dis_path.empty()) {
        int dis_n = 0, dis_dim = 0;
        if (!BinaryFormat::load_fvecs_to_host(dis_path, gt_distances, dis_n, dis_dim)) {
            std::cerr << "[SIFTDataset] Failed to load ground truth distances: " << dis_path << std::endl;
            delete[] *gt_indices;
            *gt_indices = nullptr;
            return false;
        }

        // 验证一致性
        if (dis_n != n_queries || dis_dim != k_gt) {
            std::cerr << "[SIFTDataset] Mismatch: indices (" << n_queries << "x" << k_gt
                      << ") vs distances (" << dis_n << "x" << dis_dim << ")" << std::endl;
            delete[] *gt_indices;
            delete[] *gt_distances;
            *gt_indices = nullptr;
            *gt_distances = nullptr;
            return false;
        }
    }

    std::cerr << "[SIFTDataset] Loaded ground truth: " << n_queries << " queries, top-" << k_gt
              << " from " << size_str << std::endl;
    return true;
}

} // namespace dataset
} // namespace insituann
