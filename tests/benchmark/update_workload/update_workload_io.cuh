#ifndef INSITUANN_TESTS_BENCHMARK_UPDATE_WORKLOAD_IO_CUH
#define INSITUANN_TESTS_BENCHMARK_UPDATE_WORKLOAD_IO_CUH

#include "cuda/utils/pch.h"
#include "cuda/dataset/common/binary_format.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace insituann::bench::update_workload {

struct WorkloadManifest {
    std::string path;
    std::string dataset;
    std::string insert_vectors_path;
    std::string timepoints_csv;
    std::string static_gt_path;
    size_t base_n = 0;
    int dim = 0;
    int query_n = 0;
    int topk = 10;
    int gt_pool_k = 0;
};

struct TimepointSpec {
    int index = 0;
    int timepoint = 0;
    int active_insert_n = 0;
    int active_delete_n = 0;
    std::string gt_path;
};

struct InsertVectors {
    std::vector<float> fp32;
    std::vector<uint8_t> u8;
    int n = 0;
    int dim = 0;
    bool has_u8 = false;
};

inline int env_int_or_default(const char* name, int fallback) {
    const char* env = std::getenv(name);
    if (!env || !*env) return fallback;
    return std::atoi(env);
}

inline bool env_bool_or_default(const char* name, bool fallback) {
    const char* env = std::getenv(name);
    if (!env || !*env) return fallback;
    const std::string value(env);
    return value == "1" || value == "true" || value == "TRUE" ||
           value == "on" || value == "ON" || value == "yes" || value == "YES";
}

inline std::vector<int> parse_int_list_env(const char* name, const std::vector<int>& fallback) {
    const char* env = std::getenv(name);
    if (!env || !*env) return fallback;
    std::vector<int> values;
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) values.push_back(std::stoi(item));
    }
    return values.empty() ? fallback : values;
}

inline std::string read_text_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

inline std::string dirname_of(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? std::string(".") : path.substr(0, pos);
}

inline bool is_absolute_path(const std::string& path) {
    return !path.empty() && path[0] == '/';
}

inline std::string resolve_manifest_path(const std::string& manifest_path, const std::string& path) {
    if (path.empty() || is_absolute_path(path)) return path;
    std::ifstream direct(path);
    if (direct.good()) return path;
    return dirname_of(manifest_path) + "/" + path;
}

inline std::string json_string_value(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = text.find(needle);
    if (pos == std::string::npos) return {};
    pos = text.find(':', pos + needle.size());
    if (pos == std::string::npos) return {};
    pos = text.find('"', pos + 1);
    if (pos == std::string::npos) return {};
    const size_t end = text.find('"', pos + 1);
    if (end == std::string::npos) return {};
    return text.substr(pos + 1, end - pos - 1);
}

inline long long json_i64_value(const std::string& text, const std::string& key, long long fallback = 0) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = text.find(needle);
    if (pos == std::string::npos) return fallback;
    pos = text.find(':', pos + needle.size());
    if (pos == std::string::npos) return fallback;
    ++pos;
    while (pos < text.size() && std::isspace((unsigned char)text[pos])) ++pos;
    const size_t end = text.find_first_not_of("-0123456789", pos);
    return std::stoll(text.substr(pos, end == std::string::npos ? std::string::npos : end - pos));
}

inline WorkloadManifest load_manifest(const std::string& manifest_path) {
    const std::string text = read_text_file(manifest_path);
    WorkloadManifest out;
    out.path = manifest_path;
    out.dataset = json_string_value(text, "dataset");
    out.insert_vectors_path = resolve_manifest_path(manifest_path, json_string_value(text, "insert_vectors"));
    out.timepoints_csv = resolve_manifest_path(manifest_path, json_string_value(text, "timepoints_csv"));
    out.static_gt_path = resolve_manifest_path(manifest_path, json_string_value(text, "static_gt"));
    out.base_n = (size_t)json_i64_value(text, "base_n");
    out.dim = (int)json_i64_value(text, "dim");
    out.query_n = (int)json_i64_value(text, "query_n");
    out.topk = (int)json_i64_value(text, "topk", 10);
    out.gt_pool_k = (int)json_i64_value(text, "gt_pool_k", 0);
    if (out.base_n == 0 || out.dim <= 0 || out.insert_vectors_path.empty() ||
        out.timepoints_csv.empty()) {
        throw std::runtime_error("invalid update workload manifest: " + manifest_path);
    }
    return out;
}

inline std::string trim_csv_field(std::string value) {
    while (!value.empty() && (value.back() == '\r' || value.back() == '\n' ||
                             value.back() == ' ' || value.back() == '\t')) {
        value.pop_back();
    }
    size_t begin = 0;
    while (begin < value.size() && (value[begin] == ' ' || value[begin] == '\t')) ++begin;
    if (begin > 0) value.erase(0, begin);
    return value;
}

inline std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(trim_csv_field(item));
    return out;
}

inline std::vector<TimepointSpec> load_timepoints(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open timepoints csv: " + path);
    std::vector<TimepointSpec> out;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const auto cols = split_csv_line(line);
        if (cols.size() < 4) throw std::runtime_error("bad timepoint row: " + line);
        TimepointSpec tp;
        tp.index = std::stoi(cols[0]);
        tp.timepoint = std::stoi(cols[1]);
        tp.active_insert_n = std::stoi(cols[2]);
        tp.active_delete_n = std::stoi(cols[3]);
        if (cols.size() >= 5) tp.gt_path = cols[4];
        out.push_back(std::move(tp));
    }
    if (out.empty()) throw std::runtime_error("empty timepoints csv: " + path);
    return out;
}

inline std::vector<TimepointSpec> filter_timepoints_by_env(
    const std::vector<TimepointSpec>& input,
    const char* env_name = "INSITUANN_UPDATE_TIMEPOINT_LIST")
{
    const char* env = std::getenv(env_name);
    if (!env || !*env) return input;
    const std::vector<int> values = parse_int_list_env(env_name, {});
    if (values.empty()) return input;
    std::unordered_set<int> wanted(values.begin(), values.end());
    std::vector<TimepointSpec> out;
    for (const TimepointSpec& tp : input) {
        if (wanted.count(tp.index) || wanted.count(tp.timepoint)) out.push_back(tp);
    }
    if (out.empty()) {
        throw std::runtime_error(std::string("no update workload timepoints selected by ") + env_name);
    }
    return out;
}

inline std::vector<idx_t> load_gt_ibin(const std::string& path, int n_query, int topk) {
    int* raw = nullptr;
    int n = 0;
    int dim = 0;
    if (!insituann::dataset::BinaryFormat::load_ibin_to_host(path, &raw, n, dim)) {
        throw std::runtime_error("failed to load gt ibin: " + path);
    }
    if (n < n_query || dim < topk) {
        delete[] raw;
        throw std::runtime_error("gt shape is smaller than benchmark query/topk: " + path);
    }
    std::vector<idx_t> out((size_t)n_query * topk);
    for (int q = 0; q < n_query; ++q) {
        for (int k = 0; k < topk; ++k) {
            out[(size_t)q * topk + k] = (idx_t)raw[(size_t)q * dim + k];
        }
    }
    delete[] raw;
    return out;
}

inline InsertVectors load_insert_vectors(const std::string& path, int expected_dim, bool materialize_fp32 = true) {
    InsertVectors out;
    if (insituann::dataset::BinaryFormat::is_header_u8bin(path)) {
        const auto info = insituann::dataset::BinaryFormat::read_header_ibin(path);
        if (info.dim != expected_dim) throw std::runtime_error("insert vector dim mismatch: " + path);
        out.n = (int)info.n;
        out.dim = info.dim;
        out.u8.resize((size_t)out.n * out.dim);
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open insert vectors: " + path);
        const size_t bytes = out.u8.size() * sizeof(uint8_t);
        if (std::fseek(f, 8, SEEK_SET) != 0 || std::fread(out.u8.data(), 1, bytes, f) != bytes) {
            std::fclose(f);
            throw std::runtime_error("short read from insert vectors: " + path);
        }
        std::fclose(f);
        if (materialize_fp32) {
            out.fp32.resize(out.u8.size());
            for (size_t i = 0; i < out.u8.size(); ++i) out.fp32[i] = (float)out.u8[i];
        }
        out.has_u8 = true;
        return out;
    }

    float* fp32 = nullptr;
    int n = 0;
    int dim = 0;
    const auto fmt = insituann::dataset::BinaryFormat::detect_format(path);
    bool ok = false;
    if (fmt == insituann::dataset::DatasetFormat::FBIN) {
        ok = insituann::dataset::BinaryFormat::load_fbin_to_host(path, &fp32, n, dim);
    } else if (fmt == insituann::dataset::DatasetFormat::BVECS) {
        ok = insituann::dataset::BinaryFormat::load_bvecs_to_host(path, &fp32, n, dim);
    } else if (fmt == insituann::dataset::DatasetFormat::FVECS) {
        ok = insituann::dataset::BinaryFormat::load_fvecs_to_host(path, &fp32, n, dim);
    }
    if (!ok || !fp32) throw std::runtime_error("unsupported or unreadable insert vector file: " + path);
    if (dim != expected_dim) {
        delete[] fp32;
        throw std::runtime_error("insert vector dim mismatch: " + path);
    }
    out.n = n;
    out.dim = dim;
    out.fp32.assign(fp32, fp32 + (size_t)n * dim);
    delete[] fp32;
    return out;
}

inline std::string extract_manifest_arg(int argc, char** argv, std::vector<std::string>& stripped) {
    std::string manifest;
    stripped.clear();
    stripped.reserve(argc);
    stripped.emplace_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "--workload-manifest" || arg == "--update-workload") && i + 1 < argc) {
            manifest = argv[++i];
            continue;
        }
        stripped.push_back(arg);
    }
    if (manifest.empty()) {
        const char* env = std::getenv("INSITUANN_UPDATE_WORKLOAD_MANIFEST");
        if (env && env[0] != '\0') manifest = env;
    }
    return manifest;
}

}  // namespace insituann::bench::update_workload

#endif  // INSITUANN_TESTS_BENCHMARK_UPDATE_WORKLOAD_IO_CUH
