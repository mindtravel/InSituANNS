#include "cluster_cache.h"

#include "binary_format.h"
#include "cache_fs.h"
#include "npy_file.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sys/stat.h>

namespace insituann {
namespace dataset {

ClusterCache::ClusterCache(const std::string& cache_dir) {
    if (!cache_dir.empty()) {
        cache_dir_ = cache_dir;
        return;
    }
    const char* env_dir = std::getenv("IVF_CLUSTER_CACHE_DIR");
    if (env_dir && *env_dir) {
        cache_dir_ = env_dir;
    }
}

std::string ClusterCache::safe_tag(const std::string& s) const {
    std::string result = s;
    for (char& c : result) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '-' && c != '_') {
            c = '_';
        }
    }
    return result;
}

std::string ClusterCache::get_entry_path(
    const std::string& dataset_name,
    int n_lists,
    const std::string& algo_tag) const {
    return cache_dir_ + "/" + safe_tag(dataset_name) + "__nl" +
           std::to_string(n_lists) + "__" + safe_tag(algo_tag);
}

bool ClusterCache::exists(
    const std::string& dataset_name,
    int n_lists,
    const std::string& algo_tag) const {
    if (cache_dir_.empty()) return false;
    const std::string entry_dir = get_entry_path(dataset_name, n_lists, algo_tag);
    const std::string meta_path = entry_dir + "/meta.json";
    struct stat st;
    if (stat(meta_path.c_str(), &st) != 0) return false;
    return stat((entry_dir + "/centroids.fbin").c_str(), &st) == 0 ||
           stat((entry_dir + "/centroids.npy").c_str(), &st) == 0;
}

bool ClusterCache::parse_meta_json(const std::string& meta_path, CacheMeta& meta) const {
    std::ifstream f(meta_path);
    if (!f.is_open()) return false;
    std::string line;
    while (std::getline(f, line)) {
        auto pos = line.find("\"dataset_name\"");
        if (pos != std::string::npos) {
            auto start = line.find('"', pos + 15);
            auto end = line.find('"', start + 1);
            if (start != std::string::npos && end != std::string::npos) {
                meta.dataset_name = line.substr(start + 1, end - start - 1);
            }
        }

        pos = line.find("\"n_lists\"");
        if (pos != std::string::npos) {
            meta.n_lists = std::stoi(line.substr(line.find(':', pos) + 1));
        }

        pos = line.find("\"algo_tag\"");
        if (pos != std::string::npos) {
            auto start = line.find('"', pos + 11);
            auto end = line.find('"', start + 1);
            if (start != std::string::npos && end != std::string::npos) {
                meta.algo_tag = line.substr(start + 1, end - start - 1);
            }
        }

        pos = line.find("\"n_vectors\"");
        if (pos != std::string::npos) {
            meta.n_vectors = std::stoi(line.substr(line.find(':', pos) + 1));
        }

        pos = line.find("\"n_dim\"");
        if (pos != std::string::npos) {
            meta.n_dim = std::stoi(line.substr(line.find(':', pos) + 1));
        }

        pos = line.find("\"n_clusters_actual\"");
        if (pos != std::string::npos) {
            meta.n_clusters_actual = std::stoi(line.substr(line.find(':', pos) + 1));
        }

        pos = line.find("\"elapsed_sec\"");
        if (pos != std::string::npos) {
            meta.elapsed_sec = std::stod(line.substr(line.find(':', pos) + 1));
        }

        pos = line.find("\"kmeans_iters\"");
        if (pos != std::string::npos) {
            meta.kmeans_iters = std::stoi(line.substr(line.find(':', pos) + 1));
        }

        pos = line.find("\"metric\"");
        if (pos != std::string::npos) {
            auto start = line.find('"', pos + 9);
            auto end = line.find('"', start + 1);
            if (start != std::string::npos && end != std::string::npos) {
                meta.metric = line.substr(start + 1, end - start - 1);
            }
        }
    }
    return true;
}

bool ClusterCache::load_fbin_format(const std::string& entry_dir, CacheResult& result) {
    const std::string centroids_path = entry_dir + "/centroids.fbin";
    const std::string indices_path = entry_dir + "/reordered_indices.ibin";
    const std::string counts_path = entry_dir + "/cluster_counts.ibin";
    const std::string offsets_path = entry_dir + "/cluster_offsets.ibin";
    struct stat st;
    if (stat(centroids_path.c_str(), &st) != 0) return false;

    float* centroids_data = nullptr;
    int centroids_n = 0;
    int centroids_dim = 0;
    if (!BinaryFormat::load_fbin_to_host(centroids_path, &centroids_data, centroids_n, centroids_dim)) {
        return false;
    }
    result.centroids.assign(
        centroids_data,
        centroids_data + static_cast<size_t>(centroids_n) * static_cast<size_t>(centroids_dim));
    delete[] centroids_data;

    FILE* f_idx = fopen(indices_path.c_str(), "rb");
    if (!f_idx) return false;
    uint32_t n_idx = 0;
    uint32_t dim_idx = 0;
    if (fread(&n_idx, sizeof(uint32_t), 1, f_idx) != 1 ||
        fread(&dim_idx, sizeof(uint32_t), 1, f_idx) != 1) {
        fclose(f_idx);
        return false;
    }
    result.reordered_indices.resize(static_cast<size_t>(n_idx) * static_cast<size_t>(dim_idx));
    if (fread(result.reordered_indices.data(), sizeof(idx_t),
              static_cast<size_t>(n_idx) * static_cast<size_t>(dim_idx), f_idx) !=
        static_cast<size_t>(n_idx) * static_cast<size_t>(dim_idx)) {
        fclose(f_idx);
        return false;
    }
    fclose(f_idx);

    int* counts_data = nullptr;
    int counts_n = 0;
    int counts_dim = 0;
    if (!BinaryFormat::load_ibin_to_host(counts_path, &counts_data, counts_n, counts_dim)) {
        return false;
    }
    result.cluster_counts.assign(counts_data, counts_data + counts_n);
    delete[] counts_data;

    FILE* f_offsets = fopen(offsets_path.c_str(), "rb");
    if (!f_offsets) return false;
    uint32_t n = 0;
    uint32_t dim = 0;
    if (fread(&n, sizeof(uint32_t), 1, f_offsets) != 1 ||
        fread(&dim, sizeof(uint32_t), 1, f_offsets) != 1) {
        fclose(f_offsets);
        return false;
    }
    result.cluster_offsets.resize(n);
    if (fread(result.cluster_offsets.data(), sizeof(idx_t), n, f_offsets) != n) {
        fclose(f_offsets);
        return false;
    }
    fclose(f_offsets);

    result.hit = true;
    return true;
}

bool ClusterCache::load_npy_format(const std::string& entry_dir, CacheResult& result) {
    const std::string centroids_path = entry_dir + "/centroids.npy";
    const std::string counts_path = entry_dir + "/cluster_counts.npy";
    const std::string offsets_path = entry_dir + "/cluster_offsets.npy";
    struct stat st;
    if (stat(centroids_path.c_str(), &st) != 0) return false;

    float* centroids_data = nullptr;
    int centroids_n = 0;
    int centroids_dim = 0;
    if (!NpyFile::load_float32(centroids_path, &centroids_data, centroids_n, centroids_dim)) {
        return false;
    }
    result.centroids.assign(
        centroids_data,
        centroids_data + static_cast<size_t>(centroids_n) * static_cast<size_t>(centroids_dim));
    free(centroids_data);

    std::cerr << "[ClusterCache] npy reordered_indices is unsupported, please regenerate cache in fbin format"
              << std::endl;

    int* counts_data = nullptr;
    int counts_n = 0;
    int counts_dim = 0;
    if (!NpyFile::load_int32(counts_path, &counts_data, counts_n, counts_dim)) {
        return false;
    }
    result.cluster_counts.assign(counts_data, counts_data + counts_n);
    free(counts_data);

    long long* offsets_data = nullptr;
    int offsets_n = 0;
    int offsets_dim = 0;
    if (!NpyFile::load_int64(offsets_path, &offsets_data, offsets_n, offsets_dim)) {
        return false;
    }
    result.cluster_offsets.resize(offsets_n);
    for (int i = 0; i < offsets_n; ++i) {
        result.cluster_offsets[i] = static_cast<idx_t>(offsets_data[i]);
    }
    free(offsets_data);

    result.hit = false;
    return false;
}

ClusterCache::CacheResult ClusterCache::try_load(
    const std::string& dataset_name,
    int n_lists,
    const std::string& algo_tag) {
    CacheResult result;
    if (cache_dir_.empty()) return result;

    const std::string entry_dir = get_entry_path(dataset_name, n_lists, algo_tag);
    result.entry_dir = entry_dir;
    const std::string meta_path = entry_dir + "/meta.json";
    struct stat st;
    if (stat(meta_path.c_str(), &st) != 0) return result;
    if (!parse_meta_json(meta_path, result.meta)) return result;

    if (load_fbin_format(entry_dir, result)) {
        std::cout << "[ClusterCache] 命中: " << entry_dir << std::endl;
        return result;
    }
    if (load_npy_format(entry_dir, result)) {
        std::cout << "[ClusterCache] 命中 (npy): " << entry_dir << std::endl;
        return result;
    }
    result.hit = false;
    return result;
}

void ClusterCache::save(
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
    const std::string&) {
    if (cache_dir_.empty()) return;
    const std::string entry_dir = get_entry_path(dataset_name, n_lists, algo_tag);
    if (!cache_fs::ensure_dir_exists(entry_dir)) {
        std::cerr << "[ClusterCache] failed to create cache dir: " << entry_dir << std::endl;
        return;
    }

    const std::string pq_child_dir = entry_dir + "/pq";
    if (!cache_fs::remove_dir_recursive(pq_child_dir)) {
        std::cerr << "[ClusterCache] failed to remove stale PQ cache dir: " << pq_child_dir << std::endl;
        return;
    }

    std::ofstream meta_file(entry_dir + "/meta.json");
    meta_file << "{\n";
    meta_file << "  \"dataset_name\": \"" << dataset_name << "\",\n";
    meta_file << "  \"n_lists\": " << n_lists << ",\n";
    meta_file << "  \"algo_tag\": \"" << algo_tag << "\",\n";
    meta_file << "  \"n_vectors\": " << n_vectors << ",\n";
    meta_file << "  \"n_dim\": " << n_dim << ",\n";
    meta_file << "  \"n_clusters_actual\": " << n_clusters << "\n";
    meta_file << "}\n";
    meta_file.close();

    FILE* f = fopen((entry_dir + "/centroids.fbin").c_str(), "wb");
    if (f) {
        uint32_t n = static_cast<uint32_t>(n_clusters);
        uint32_t dim = static_cast<uint32_t>(n_dim);
        fwrite(&n, sizeof(uint32_t), 1, f);
        fwrite(&dim, sizeof(uint32_t), 1, f);
        fwrite(centroids, sizeof(float), static_cast<size_t>(n_clusters) * static_cast<size_t>(n_dim), f);
        fclose(f);
    }

    f = fopen((entry_dir + "/reordered_indices.ibin").c_str(), "wb");
    if (f) {
        uint32_t n = static_cast<uint32_t>(n_vectors);
        uint32_t dim = 1;
        fwrite(&n, sizeof(uint32_t), 1, f);
        fwrite(&dim, sizeof(uint32_t), 1, f);
        fwrite(reordered_indices, sizeof(idx_t), static_cast<size_t>(n_vectors), f);
        fclose(f);
    }

    f = fopen((entry_dir + "/cluster_counts.ibin").c_str(), "wb");
    if (f) {
        uint32_t n = static_cast<uint32_t>(n_clusters);
        uint32_t dim = 1;
        fwrite(&n, sizeof(uint32_t), 1, f);
        fwrite(&dim, sizeof(uint32_t), 1, f);
        fwrite(cluster_counts, sizeof(int), static_cast<size_t>(n_clusters), f);
        fclose(f);
    }

    f = fopen((entry_dir + "/cluster_offsets.ibin").c_str(), "wb");
    if (f) {
        uint32_t n = static_cast<uint32_t>(n_clusters);
        uint32_t dim = 1;
        fwrite(&n, sizeof(uint32_t), 1, f);
        fwrite(&dim, sizeof(uint32_t), 1, f);
        fwrite(cluster_offsets, sizeof(idx_t), static_cast<size_t>(n_clusters), f);
        fclose(f);
    }

    std::cout << "[ClusterCache] 已保存: " << entry_dir << std::endl;
}

void ClusterCache::remove(
    const std::string& dataset_name,
    int n_lists,
    const std::string& algo_tag) {
    if (cache_dir_.empty()) return;
    const std::string entry_dir = get_entry_path(dataset_name, n_lists, algo_tag);
    if (!cache_fs::remove_dir_recursive(entry_dir)) {
        std::cerr << "[ClusterCache] 删除失败: " << entry_dir << std::endl;
        return;
    }
    std::cout << "[ClusterCache] 已删除: " << entry_dir << std::endl;
}

void ClusterCache::list_entries() const {
    if (cache_dir_.empty()) {
        std::cout << "[ClusterCache] cache dir is empty" << std::endl;
        return;
    }
    DIR* dir = opendir(cache_dir_.c_str());
    if (!dir) {
        std::cout << "[ClusterCache] 缓存目录不存在: " << cache_dir_ << std::endl;
        return;
    }

    std::cout << "[ClusterCache] 缓存目录: " << cache_dir_ << std::endl;
    struct dirent* entry = nullptr;
    int count = 0;
    while ((entry = readdir(dir)) != nullptr) {
        if (entry->d_name[0] == '.') continue;
        const std::string entry_name = entry->d_name;
        const std::string meta_path = cache_dir_ + "/" + entry_name + "/meta.json";
        struct stat st;
        if (stat(meta_path.c_str(), &st) != 0) continue;

        CacheMeta meta;
        parse_meta_json(meta_path, meta);
        std::cout << "  " << entry_name << std::endl;
        std::cout << "    n_vectors=" << meta.n_vectors
                  << " n_dim=" << meta.n_dim
                  << " n_lists=" << meta.n_lists << std::endl;
        ++count;
    }
    closedir(dir);
    if (count == 0) {
        std::cout << "  (空)" << std::endl;
    } else {
        std::cout << "  总计: " << count << " 条" << std::endl;
    }
}

} // namespace dataset
} // namespace insituann
