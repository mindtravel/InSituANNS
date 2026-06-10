#include "groundtruth.h"
#include "cuda/dataset/common/dataset_defaults.h"
#include "cuda/dataset/common/vector_file_io.h"
#include "cuda/dataset/sift/sift_dataset.h"

#include <chrono>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace insituann_io = insituann::dataset::vector_file_io;
using insituann::dataset::dataset_defaults;
using insituann::dataset::DatasetFamily;
using insituann::dataset::DatasetDefaults;
using insituann::dataset::display_dataset_name;
using insituann::dataset::GroundTruthFileFormat;
using insituann::dataset::groundtruth_distance_path;
using insituann::dataset::groundtruth_index_path;
using insituann::dataset::make_default_dataset_spec;
using insituann::dataset::parse_dataset_family;
using insituann::dataset::parse_dataset_size_label;
using insituann::dataset::VectorFileFormat;

struct CliOptions {
    DatasetFamily family = DatasetFamily::DEEP;
    std::string size_label;
    int n_query = -1;
};

constexpr int FIXED_K_GT = 10;

void print_usage(const char* program) {
    std::cerr
        << "Usage:\n"
        << "  " << program << " [sift|deep|text] [1M|10M|100M] [n_query=default]\n"
        << "Ground truth is always generated with k_gt=" << FIXED_K_GT << ".\n";
}

CliOptions parse_cli(int argc, char** argv) {
    if (argc < 3) {
        throw std::runtime_error("missing arguments");
    }
    if (argc > 4) {
        throw std::runtime_error("too many arguments");
    }

    CliOptions options;
    options.family = parse_dataset_family(argv[1]);
    options.size_label = parse_dataset_size_label(argv[2]);
    if (argc > 3) options.n_query = std::atoi(argv[3]);

    if (options.n_query == 0 || options.n_query < -1) {
        throw std::runtime_error("n_query must be positive when specified");
    }
    return options;
}

double elapsed_seconds(std::chrono::high_resolution_clock::time_point begin,
                       std::chrono::high_resolution_clock::time_point end) {
    return std::chrono::duration<double>(end - begin).count();
}

void ensure_output_dir(const std::string& dir) {
    const std::string cmd = "mkdir -p \"" + dir + "\"";
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
        throw std::runtime_error("failed to create output dir: " + dir);
    }
}

VectorData load_vectors_limited(const std::string& path, VectorFileFormat format, size_t n_max) {
    VectorData out;
    if (format == VectorFileFormat::Fbin) {
        insituann_io::load_fbin_into_vector(path, n_max, out.values, out.n, out.dim);
    } else {
        insituann_io::load_bvecs_into_vector(path, n_max, out.values, out.n, out.dim);
    }
    return out;
}

VectorData load_sift_vectors_limited(const std::string& path, size_t n_max) {
    VectorData out;
    float* h_data = nullptr;
    const auto info = insituann::dataset::SIFTDataset::load_bvecs_pinned(path, &h_data, n_max);
    out.n = info.n;
    out.dim = info.dim;
    out.values.assign(h_data, h_data + info.n * static_cast<size_t>(info.dim));
    insituann::dataset::SIFTDataset::free_pinned(h_data);
    return out;
}

void save_groundtruth(
    const DatasetDefaults& defaults,
    const std::string& index_path,
    const std::string& distance_path,
    const GroundTruthResult& gt,
    int n_queries) {
    if (defaults.groundtruth_format == GroundTruthFileFormat::IvecsFvecs) {
        insituann_io::save_ivecs(index_path, gt.indices, n_queries, FIXED_K_GT);
        insituann_io::save_fvecs(distance_path, gt.distances, n_queries, FIXED_K_GT);
    } else {
        insituann_io::save_ibin(index_path, gt.indices, n_queries, FIXED_K_GT);
        insituann_io::save_fbin(distance_path, gt.distances, n_queries, FIXED_K_GT);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const CliOptions options = parse_cli(argc, argv);
        const DatasetDefaults defaults = dataset_defaults(options.family);
        const auto spec = make_default_dataset_spec(options.family, options.size_label);
        const int n_query = (options.n_query > 0) ? options.n_query : defaults.default_n_query;
        const bool is_sift = options.family == DatasetFamily::SIFT;
        const std::string base_path = is_sift
            ? insituann::dataset::SIFTDataset::base_path(options.size_label, defaults.root_dir)
            : defaults.base_path;
        const std::string query_path = is_sift
            ? insituann::dataset::SIFTDataset::query_path(defaults.root_dir)
            : defaults.query_path;

        std::cout << "========================================\n";
        std::cout << "Generating " << display_dataset_name(spec) << " ground truth\n";
        std::cout << "n_base = " << spec.n_vectors << "\n";
        std::cout << "n_query = " << n_query << "\n";
        std::cout << "k_gt = " << FIXED_K_GT << "\n";
        std::cout << "base = " << base_path << "\n";
        std::cout << "query = " << query_path << "\n";
        std::cout << "output_dir = " << defaults.groundtruth_dir << "\n";
        std::cout << "========================================\n";

        std::cout << "\n[1/4] Loading base vectors...\n";
        auto t0 = std::chrono::high_resolution_clock::now();
        VectorData base = is_sift
            ? load_sift_vectors_limited(base_path, spec.n_vectors)
            : load_vectors_limited(base_path, defaults.vector_format, spec.n_vectors);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::cout << "Loaded base: n=" << base.n << " dim=" << base.dim
                  << " time=" << elapsed_seconds(t0, t1) << " sec\n";

        std::cout << "\n[2/4] Loading query vectors...\n";
        t0 = std::chrono::high_resolution_clock::now();
        VectorData queries = is_sift
            ? load_sift_vectors_limited(query_path, static_cast<size_t>(n_query))
            : load_vectors_limited(query_path, defaults.vector_format, static_cast<size_t>(n_query));
        t1 = std::chrono::high_resolution_clock::now();
        std::cout << "Loaded query: n=" << queries.n << " dim=" << queries.dim
                  << " time=" << elapsed_seconds(t0, t1) << " sec\n";

        std::cout << "\n[3/4] Computing exact L2 ground truth...\n";
        t0 = std::chrono::high_resolution_clock::now();
        GroundTruthResult gt = compute_l2_groundtruth(base, queries, FIXED_K_GT);
        t1 = std::chrono::high_resolution_clock::now();
        std::cout << "Compute time=" << elapsed_seconds(t0, t1) << " sec\n";

        std::cout << "\n[4/4] Saving results...\n";
        ensure_output_dir(defaults.groundtruth_dir);
        const std::string idx_path = groundtruth_index_path(defaults, spec.size_label);
        const std::string dis_path = groundtruth_distance_path(defaults, spec.size_label);
        save_groundtruth(defaults, idx_path, dis_path, gt, static_cast<int>(queries.n));

        std::cout << "\nDone!\n";
        std::cout << "  Index file: " << idx_path << "\n";
        std::cout << "  Distance file: " << dis_path << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        print_usage(argv[0]);
        return 1;
    }
}
