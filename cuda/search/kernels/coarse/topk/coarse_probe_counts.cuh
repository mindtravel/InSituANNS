#ifndef INSITUANN_CUDA_SEARCH_COARSE_PROBE_COUNTS_CUH
#define INSITUANN_CUDA_SEARCH_COARSE_PROBE_COUNTS_CUH

#include "utils/pch.h"

#include <vector>

namespace insituann {
namespace coarse {

struct CoarseProbeCountConfig {
    int query_batch = 128;
    int cluster_tile = 65536;
    int device_id = 0;
};

std::vector<long long> coarse_l2_probe_counts(
    const float* h_queries,
    int n_query,
    int dim,
    const float* h_centroids,
    int n_clusters,
    int n_probes,
    const CoarseProbeCountConfig& cfg = CoarseProbeCountConfig{});

}  // namespace coarse
}  // namespace insituann

#endif  // INSITUANN_CUDA_SEARCH_COARSE_PROBE_COUNTS_CUH
