#ifndef IVF_STATS_ARGS_H
#define IVF_STATS_ARGS_H

#include "cuda/utils/pch.h"
#include <string>

struct Args {
    std::string dataset = "sift1m";
    std::string data_path = "";
    size_t n_vectors = 1000000;
    int n_clusters = 1024;
    int kmeans_iters = 10;
    DistanceType dist_type = L2_DISTANCE;
    std::string output_dir = "";
    int dim = 0;  // 0 = auto-detect from dataset
};

Args parse_args(int argc, char** argv);

#endif
