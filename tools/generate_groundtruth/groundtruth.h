#ifndef INSITUANN_TOOLS_GENERATE_GROUNDTRUTH_GROUNDTRUTH_H
#define INSITUANN_TOOLS_GENERATE_GROUNDTRUTH_GROUNDTRUTH_H

#include <cstddef>
#include <vector>

struct VectorData {
    std::vector<float> values;
    size_t n = 0;
    int dim = 0;
};

struct GroundTruthResult {
    std::vector<int> indices;
    std::vector<float> distances;
};

GroundTruthResult compute_l2_groundtruth(
    const VectorData& base,
    const VectorData& queries,
    int k_gt);

#endif
