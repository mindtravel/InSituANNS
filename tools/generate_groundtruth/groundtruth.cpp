#include "groundtruth.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <utility>

#include <omp.h>

namespace {

inline float l2_sq(const float* a, const float* b, int dim) {
    float sum = 0.0f;
    int d = 0;
    for (; d + 4 <= dim; d += 4) {
        const float d0 = a[d] - b[d];
        const float d1 = a[d + 1] - b[d + 1];
        const float d2 = a[d + 2] - b[d + 2];
        const float d3 = a[d + 3] - b[d + 3];
        sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
    for (; d < dim; ++d) {
        const float diff = a[d] - b[d];
        sum += diff * diff;
    }
    return sum;
}

} // namespace

GroundTruthResult compute_l2_groundtruth(
    const VectorData& base,
    const VectorData& queries,
    int k_gt) {
    if (base.dim != queries.dim) {
        throw std::runtime_error("dimension mismatch between base and query");
    }
    if (k_gt <= 0 || static_cast<size_t>(k_gt) > base.n) {
        throw std::runtime_error("invalid k_gt");
    }

    GroundTruthResult result;
    result.indices.resize(queries.n * static_cast<size_t>(k_gt));
    result.distances.resize(queries.n * static_cast<size_t>(k_gt));

    const int dim = base.dim;
    const int n_queries = static_cast<int>(queries.n);
    const float* base_ptr = base.values.data();
    const float* query_ptr = queries.values.data();

    #pragma omp parallel for schedule(dynamic, 16)
    for (int q = 0; q < n_queries; ++q) {
        std::priority_queue<std::pair<float, int>> topk;
        const float* query_vec = query_ptr + static_cast<size_t>(q) * dim;

        for (size_t i = 0; i < base.n; ++i) {
            const float* base_vec = base_ptr + i * static_cast<size_t>(dim);
            const float dist = l2_sq(query_vec, base_vec, dim);
            if (static_cast<int>(topk.size()) < k_gt) {
                topk.emplace(dist, static_cast<int>(i));
            } else if (dist < topk.top().first) {
                topk.pop();
                topk.emplace(dist, static_cast<int>(i));
            }
        }

        std::vector<std::pair<float, int>> row;
        row.reserve(k_gt);
        while (!topk.empty()) {
            row.push_back(topk.top());
            topk.pop();
        }
        std::sort(row.begin(), row.end());

        for (int i = 0; i < k_gt; ++i) {
            result.distances[static_cast<size_t>(q) * k_gt + i] = row[i].first;
            result.indices[static_cast<size_t>(q) * k_gt + i] = row[i].second;
        }

        if (q % 1000 == 0) {
            #pragma omp critical
            {
                std::cout << "  Processed " << q << "/" << n_queries << " queries" << std::endl;
            }
        }
    }

    return result;
}
