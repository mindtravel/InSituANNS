#include "residual_pq_cache.h"

#include "cache_fs.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace insituann {
namespace dataset {

namespace {

bool file_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

bool file_size_is(const std::string& path, size_t expected) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return false;
    return (size_t)st.st_size == expected;
}

bool atomic_rename(const std::string& tmp, const std::string& dst) {
    return std::rename(tmp.c_str(), dst.c_str()) == 0;
}

}  // namespace

ResidualPQCache::ResidualPQCache(const std::string& cache_dir) {
    if (!cache_dir.empty()) {
        cache_dir_ = cache_dir;
    } else {
        const char* env_dir = std::getenv("IVF_PQ_CACHE_DIR");
        if (env_dir && *env_dir) {
            cache_dir_ = env_dir;
        } else {
            throw std::runtime_error("IVF_PQ_CACHE_DIR is not set");
        }
    }
}

std::string ResidualPQCache::safe_tag(const std::string& s) const {
    std::string result = s;
    for (char& c : result) {
        if (!std::isalnum((unsigned char)c) && c != '.' && c != '-' && c != '_') {
            c = '_';
        }
    }
    return result;
}

std::string ResidualPQCache::get_entry_path(const ResidualPQCacheKey& key) const {
    return cache_dir_ + "/" + safe_tag(make_residual_pq_algo_tag(key));
}

bool ResidualPQCache::validate_meta(
    const std::string& meta_path,
    const ResidualPQCacheKey& key) const
{
    std::ifstream f(meta_path);
    if (!f.is_open()) return false;
    const std::string content((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
    auto has = [&](const std::string& needle) {
        return content.find(needle) != std::string::npos;
    };

    return has("\"format\": \"insituann-residual-pq-cache-v1\"") &&
           has("\"dataset_name\": \"" + key.dataset_name + "\"") &&
           has("\"n_vectors\": " + std::to_string(key.n_vectors)) &&
           has("\"n_dim\": " + std::to_string(key.dim)) &&
           has("\"n_lists\": " + std::to_string(key.n_lists)) &&
           has("\"kmeans_algo_tag\": \"" + key.kmeans_algo_tag + "\"") &&
           has("\"pq_algo_tag\": \"" + make_residual_pq_algo_tag(key) + "\"") &&
           has("\"pq_m\": " + std::to_string(key.pq_m)) &&
           has("\"pq_k\": " + std::to_string(key.pq_k)) &&
           has("\"pq_d_sub\": " + std::to_string(key.pq_d_sub)) &&
           has("\"pq_iters\": " + std::to_string(key.pq_iters)) &&
           has("\"codes_layout\": \"cluster-reordered-[N,M]\"");
}

bool ResidualPQCache::load_codebook(
    const std::string& path,
    const ResidualPQCacheKey& key,
    std::vector<float>& out) const
{
    constexpr size_t header_bytes = sizeof(uint32_t) * 2;
    const uint32_t expected_n = (uint32_t)(key.pq_m * key.pq_k);
    const uint32_t expected_dim = (uint32_t)key.pq_d_sub;
    const size_t expected_values = (size_t)expected_n * expected_dim;
    const size_t expected_bytes = header_bytes + expected_values * sizeof(float);
    if (!file_size_is(path, expected_bytes)) return false;

    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t n = 0;
    uint32_t dim = 0;
    bool ok = std::fread(&n, sizeof(uint32_t), 1, f) == 1 &&
              std::fread(&dim, sizeof(uint32_t), 1, f) == 1 &&
              n == expected_n &&
              dim == expected_dim;
    if (ok) {
        out.resize(expected_values);
        ok = std::fread(out.data(), sizeof(float), expected_values, f) == expected_values;
    }
    std::fclose(f);
    if (!ok) out.clear();
    return ok;
}

bool ResidualPQCache::load_codes(
    const std::string& path,
    const ResidualPQCacheKey& key,
    std::vector<uint8_t>& out) const
{
    constexpr size_t header_bytes = sizeof(uint32_t) * 2;
    const uint32_t expected_n = (uint32_t)key.n_vectors;
    const uint32_t expected_dim = (uint32_t)key.pq_m;
    const size_t expected_values = (size_t)expected_n * expected_dim;
    const size_t expected_bytes = header_bytes + expected_values * sizeof(uint8_t);
    if (!file_size_is(path, expected_bytes)) return false;

    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t n = 0;
    uint32_t dim = 0;
    bool ok = std::fread(&n, sizeof(uint32_t), 1, f) == 1 &&
              std::fread(&dim, sizeof(uint32_t), 1, f) == 1 &&
              n == expected_n &&
              dim == expected_dim;
    if (ok) {
        out.resize(expected_values);
        ok = std::fread(out.data(), sizeof(uint8_t), expected_values, f) == expected_values;
    }
    std::fclose(f);
    if (!ok) out.clear();
    return ok;
}

ResidualPQCacheResult ResidualPQCache::try_load(const ResidualPQCacheKey& key) const {
    ResidualPQCacheResult result;
    const std::string entry_dir = get_entry_path(key);
    const std::string meta_path = entry_dir + "/meta.json";
    if (!file_exists(meta_path)) {
        return result;
    }
    if (!validate_meta(meta_path, key)) {
        std::cerr << "[ResidualPQCache] meta mismatch: " << entry_dir << std::endl;
        return result;
    }

    const std::string codebook_path = entry_dir + "/codebook.fbin";
    const std::string codes_path = entry_dir + "/codes.u8bin";
    if (!load_codebook(codebook_path, key, result.codebook)) {
        return result;
    }

    result.pq_m = key.pq_m;
    result.pq_k = key.pq_k;
    result.pq_d_sub = key.pq_d_sub;
    result.status = ResidualPQCacheStatus::CodebookHitOnly;

    if (load_codes(codes_path, key, result.codes)) {
        result.status = ResidualPQCacheStatus::FullHit;
        std::cout << "[ResidualPQCache] 命中: " << entry_dir << std::endl;
    } else {
        std::cout << "[ResidualPQCache] codebook hit only: " << entry_dir << std::endl;
    }
    return result;
}

void ResidualPQCache::write_meta(
    const std::string& path,
    const ResidualPQCacheKey& key,
    const std::string& pq_algo_tag) const
{
    std::ofstream meta(path);
    meta << "{\n";
    meta << "  \"format\": \"insituann-residual-pq-cache-v1\",\n";
    meta << "  \"dataset_name\": \"" << key.dataset_name << "\",\n";
    meta << "  \"n_vectors\": " << key.n_vectors << ",\n";
    meta << "  \"n_dim\": " << key.dim << ",\n";
    meta << "  \"n_lists\": " << key.n_lists << ",\n";
    meta << "  \"kmeans_algo_tag\": \"" << key.kmeans_algo_tag << "\",\n";
    meta << "  \"pq_algo_tag\": \"" << pq_algo_tag << "\",\n";
    meta << "  \"pq_type\": \"residual\",\n";
    meta << "  \"pq_m\": " << key.pq_m << ",\n";
    meta << "  \"pq_k\": " << key.pq_k << ",\n";
    meta << "  \"pq_d_sub\": " << key.pq_d_sub << ",\n";
    meta << "  \"pq_iters\": " << key.pq_iters << ",\n";
    meta << "  \"trainer\": \"" << key.trainer_tag << "\",\n";
    meta << "  \"train_tag\": \"" << key.train_tag << "\",\n";
    meta << "  \"codebook_layout\": \"[M,K,dsub]\",\n";
    meta << "  \"codes_layout\": \"cluster-reordered-[N,M]\"\n";
    meta << "}\n";
}

void ResidualPQCache::save(
    const ResidualPQCacheKey& key,
    const float* codebook,
    const uint8_t* codes) const
{
    if (!codebook || !codes) return;

    const std::string entry_dir = get_entry_path(key);
    if (!cache_fs::ensure_dir_exists(entry_dir)) {
        std::cerr << "[ResidualPQCache] failed to create cache dir: " << entry_dir << std::endl;
        return;
    }

    const std::string pq_algo_tag = make_residual_pq_algo_tag(key);
    const std::string meta_path = entry_dir + "/meta.json";
    const std::string codebook_path = entry_dir + "/codebook.fbin";
    const std::string codes_path = entry_dir + "/codes.u8bin";
    const std::string meta_tmp = meta_path + ".tmp";
    const std::string codebook_tmp = codebook_path + ".tmp";
    const std::string codes_tmp = codes_path + ".tmp";

    {
        FILE* f = std::fopen(codebook_tmp.c_str(), "wb");
        if (!f) return;
        const uint32_t n = (uint32_t)(key.pq_m * key.pq_k);
        const uint32_t dim = (uint32_t)key.pq_d_sub;
        const size_t values = (size_t)n * dim;
        std::fwrite(&n, sizeof(uint32_t), 1, f);
        std::fwrite(&dim, sizeof(uint32_t), 1, f);
        std::fwrite(codebook, sizeof(float), values, f);
        std::fclose(f);
    }
    {
        FILE* f = std::fopen(codes_tmp.c_str(), "wb");
        if (!f) return;
        const uint32_t n = (uint32_t)key.n_vectors;
        const uint32_t dim = (uint32_t)key.pq_m;
        const size_t values = (size_t)n * dim;
        std::fwrite(&n, sizeof(uint32_t), 1, f);
        std::fwrite(&dim, sizeof(uint32_t), 1, f);
        std::fwrite(codes, sizeof(uint8_t), values, f);
        std::fclose(f);
    }
    write_meta(meta_tmp, key, pq_algo_tag);

    if (!atomic_rename(codebook_tmp, codebook_path) ||
        !atomic_rename(codes_tmp, codes_path) ||
        !atomic_rename(meta_tmp, meta_path)) {
        std::cerr << "[ResidualPQCache] 保存失败: " << entry_dir << std::endl;
        return;
    }
    std::cout << "[ResidualPQCache] 已保存: " << entry_dir << std::endl;
}

}  // namespace dataset
}  // namespace insituann
