#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void read_exact(FILE* f, void* dst, size_t bytes, const std::string& what) {
    if (std::fread(dst, 1, bytes, f) != bytes) {
        throw std::runtime_error("failed to read " + what);
    }
}

static void write_exact(FILE* f, const void* src, size_t bytes, const std::string& what) {
    if (std::fwrite(src, 1, bytes, f) != bytes) {
        throw std::runtime_error("failed to write " + what);
    }
}

static uint64_t checked_file_size(const fs::path& path) {
    return static_cast<uint64_t>(fs::file_size(path));
}

static void copy_file_checked(const fs::path& src, const fs::path& dst) {
    fs::copy_file(src, dst, fs::copy_options::none);
    if (checked_file_size(src) != checked_file_size(dst)) {
        throw std::runtime_error("copy size mismatch: " + src.string());
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 8 && argc != 9) {
            std::cerr
                << "usage: " << argv[0]
                << " <centroids.bin> <assign.bin> <cache_root> <dataset_name> <nlist> <dim> <algo_tag> [source_label]\n";
            return 2;
        }

        const fs::path centroids_path = argv[1];
        const fs::path assign_path = argv[2];
        const fs::path cache_root = argv[3];
        const std::string dataset_name = argv[4];
        const int nlist = std::stoi(argv[5]);
        const int dim = std::stoi(argv[6]);
        const std::string algo_tag = argv[7];
        const std::string source_label = (argc > 8) ? argv[8] : "IVFTensor full KMeans iter10";
        const fs::path entry =
            cache_root / (dataset_name + "__nl" + std::to_string(nlist) + "__" + algo_tag);
        const fs::path tmp = cache_root / ("." + entry.filename().string() + ".tmp");

        if (fs::exists(entry)) {
            throw std::runtime_error("target entry already exists: " + entry.string());
        }
        if (fs::exists(tmp)) {
            throw std::runtime_error("temporary entry already exists: " + tmp.string());
        }

        FILE* cf = std::fopen(centroids_path.c_str(), "rb");
        if (!cf) throw std::runtime_error("failed to open centroids: " + centroids_path.string());
        uint32_t centroid_n = 0;
        uint32_t centroid_dim = 0;
        read_exact(cf, &centroid_n, sizeof(centroid_n), "centroid_n");
        read_exact(cf, &centroid_dim, sizeof(centroid_dim), "centroid_dim");
        std::fclose(cf);
        if (centroid_n != static_cast<uint32_t>(nlist) || centroid_dim != static_cast<uint32_t>(dim)) {
            throw std::runtime_error("centroid header mismatch");
        }
        const uint64_t expected_centroid_size =
            8ULL + static_cast<uint64_t>(nlist) * static_cast<uint64_t>(dim) * sizeof(float);
        if (checked_file_size(centroids_path) != expected_centroid_size) {
            throw std::runtime_error("centroid file size mismatch");
        }

        FILE* af = std::fopen(assign_path.c_str(), "rb");
        if (!af) throw std::runtime_error("failed to open assigns: " + assign_path.string());
        uint32_t assign_n = 0;
        uint32_t assign_dim = 0;
        read_exact(af, &assign_n, sizeof(assign_n), "assign_n");
        read_exact(af, &assign_dim, sizeof(assign_dim), "assign_dim");
        if (assign_n == 0) throw std::runtime_error("empty assignment file");
        const uint64_t expected_assign_size = 8ULL + static_cast<uint64_t>(assign_n) * sizeof(int32_t);
        if (checked_file_size(assign_path) != expected_assign_size) {
            std::fclose(af);
            throw std::runtime_error("assignment file size mismatch");
        }

        std::cout << "[convert] target=" << entry << "\n";
        std::cout << "[convert] n=" << assign_n << " dim=" << dim << " nlist=" << nlist << "\n";

        std::vector<int32_t> assigns(assign_n);
        read_exact(
            af,
            assigns.data(),
            static_cast<size_t>(assign_n) * sizeof(int32_t),
            "assignments");
        std::fclose(af);

        std::vector<int32_t> counts(nlist, 0);
        for (uint32_t i = 0; i < assign_n; ++i) {
            const int32_t cid = assigns[i];
            if (cid < 0 || cid >= nlist) {
                throw std::runtime_error("assignment id out of range at row " + std::to_string(i));
            }
            ++counts[cid];
        }

        std::vector<int64_t> offsets(nlist, 0);
        int64_t sum = 0;
        for (int c = 0; c < nlist; ++c) {
            offsets[c] = sum;
            sum += counts[c];
        }
        if (sum != assign_n) throw std::runtime_error("count sum mismatch");

        std::vector<int64_t> cursor = offsets;
        std::vector<int64_t> reordered(assign_n);
        std::cout << "[convert] building reordered indices\n";
        for (uint32_t i = 0; i < assign_n; ++i) {
            reordered[static_cast<size_t>(cursor[assigns[i]]++)] = static_cast<int64_t>(i);
        }

        fs::create_directories(cache_root);
        fs::create_directory(tmp);

        std::cout << "[convert] writing files\n";
        copy_file_checked(centroids_path, tmp / "centroids.fbin");

        {
            FILE* f = std::fopen((tmp / "reordered_indices.ibin").c_str(), "wb");
            if (!f) throw std::runtime_error("failed to open reordered_indices.ibin");
            const uint32_t n = assign_n;
            const uint32_t d = 1;
            write_exact(f, &n, sizeof(n), "reordered header n");
            write_exact(f, &d, sizeof(d), "reordered header dim");
            write_exact(
                f,
                reordered.data(),
                static_cast<size_t>(assign_n) * sizeof(int64_t),
                "reordered data");
            std::fclose(f);
        }

        {
            FILE* f = std::fopen((tmp / "cluster_counts.ibin").c_str(), "wb");
            if (!f) throw std::runtime_error("failed to open cluster_counts.ibin");
            const uint32_t n = static_cast<uint32_t>(nlist);
            const uint32_t d = 1;
            write_exact(f, &n, sizeof(n), "counts header n");
            write_exact(f, &d, sizeof(d), "counts header dim");
            write_exact(f, counts.data(), static_cast<size_t>(nlist) * sizeof(int32_t), "counts data");
            std::fclose(f);
        }

        {
            FILE* f = std::fopen((tmp / "cluster_offsets.ibin").c_str(), "wb");
            if (!f) throw std::runtime_error("failed to open cluster_offsets.ibin");
            const uint32_t n = static_cast<uint32_t>(nlist);
            const uint32_t d = 1;
            write_exact(f, &n, sizeof(n), "offsets header n");
            write_exact(f, &d, sizeof(d), "offsets header dim");
            write_exact(f, offsets.data(), static_cast<size_t>(nlist) * sizeof(int64_t), "offsets data");
            std::fclose(f);
        }

        {
            std::ofstream meta(tmp / "meta.json");
            meta << "{\n";
            meta << "  \"dataset_name\": \"" << dataset_name << "\",\n";
            meta << "  \"n_lists\": " << nlist << ",\n";
            meta << "  \"algo_tag\": \"" << algo_tag << "\",\n";
            meta << "  \"n_vectors\": " << assign_n << ",\n";
            meta << "  \"n_dim\": " << dim << ",\n";
            meta << "  \"n_clusters_actual\": " << nlist << ",\n";
            meta << "  \"kmeans_iters\": 10,\n";
            meta << "  \"metric\": \"euclidean\",\n";
            meta << "  \"source\": \"" << source_label << "\",\n";
            meta << "  \"source_centroids\": \"" << centroids_path.string() << "\",\n";
            meta << "  \"source_assigns\": \"" << assign_path.string() << "\"\n";
            meta << "}\n";
        }

        fs::rename(tmp, entry);
        std::cout << "[convert] done: " << entry << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[convert] error: " << e.what() << "\n";
        return 1;
    }
}
