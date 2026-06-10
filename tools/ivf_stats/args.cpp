#include "args.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void print_help(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "\n"
        "Options:\n"
        "  --dataset <name>     Dataset name: sift, deep, text (default: sift)\n"
        "  --data-path <path>   Path to data file\n"
        "  --size <S>           Data size: 1M, 10M, 100M, 1B (default: 1M)\n"
        "  --n-clusters <K>     Number of clusters (default: 1024)\n"
        "  --kmeans-iters <I>   KMeans iterations (default: 10)\n"
        "  --dist-type <type>   Distance type: l2 (default), cosine\n"
        "  --output-dir <dir>   Output directory (default: auto-generated)\n"
        "  --help               Show this help\n",
        prog);
}

static size_t parse_size(const std::string& s) {
    if (s == "1M") return 1000000;
    if (s == "10M") return 10000000;
    if (s == "100M") return 100000000;
    if (s == "1B") return 1000000000;
    std::fprintf(stderr, "[ERROR] Invalid size '%s'. Must be one of: 1M, 10M, 100M, 1B\n", s.c_str());
    exit(1);
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_help(argv[0]);
            exit(0);
        } else if (arg == "--dataset" && i + 1 < argc) {
            args.dataset = argv[++i];
        } else if (arg == "--data-path" && i + 1 < argc) {
            args.data_path = argv[++i];
        } else if (arg == "--size" && i + 1 < argc) {
            args.n_vectors = parse_size(argv[++i]);
        } else if (arg == "--n-vectors" && i + 1 < argc) {
            args.n_vectors = std::stoul(argv[++i]);
        } else if (arg == "--n-clusters" && i + 1 < argc) {
            args.n_clusters = std::stoi(argv[++i]);
        } else if (arg == "--kmeans-iters" && i + 1 < argc) {
            args.kmeans_iters = std::stoi(argv[++i]);
        } else if (arg == "--dist-type" && i + 1 < argc) {
            std::string d = argv[++i];
            args.dist_type = (d == "cosine") ? COSINE_DISTANCE : L2_DISTANCE;
        } else if (arg == "--output-dir" && i + 1 < argc) {
            args.output_dir = argv[++i];
        } else {
            std::fprintf(stderr, "[ERROR] Unknown option: %s\n", arg.c_str());
            print_help(argv[0]);
            exit(1);
        }
    }

    // 自动推断数据集类型和路径
    if (args.data_path.empty()) {
        if (args.dataset == "sift" || args.dataset == "sift1m") {
            args.dataset = "sift";
            args.data_path = "/data/raw_dataset/sift1b/bigann_base.bvecs";
            args.dim = 128;
        } else if (args.dataset == "deep" || args.dataset == "deep1b") {
            args.dataset = "deep";
            args.data_path = "/data/raw_dataset/deep1b/base.1B.fbin";
            args.dim = 96;
        } else if (args.dataset == "text" || args.dataset == "text1b") {
            args.dataset = "text";
            args.data_path = "/data/raw_dataset/text1b/base.1B.fbin";
            args.dim = 100;
        } else {
            std::fprintf(stderr, "[ERROR] --data-path required for dataset '%s'\n", args.dataset.c_str());
            exit(1);
        }
    }

    if (args.output_dir.empty()) {
        std::string base_dir = "./experiments/results";
        std::string dist_str = (args.dist_type == L2_DISTANCE) ? "l2" : "cosine";
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s/%s_n%zu_k%d_%s_i%d",
                      base_dir.c_str(),
                      args.dataset.c_str(),
                      args.n_vectors,
                      args.n_clusters,
                      dist_str.c_str(),
                      args.kmeans_iters);
        args.output_dir = std::string(buf);
    }

    return args;
}
