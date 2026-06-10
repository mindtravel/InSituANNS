#ifndef INSITUANN_TESTS_BENCHMARK_UPDATE_WORKLOAD_IVF_DELTA_CUH
#define INSITUANN_TESTS_BENCHMARK_UPDATE_WORKLOAD_IVF_DELTA_CUH

#include "update_workload_overlay.cuh"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace insituann::bench::update_workload {

struct IvfDeltaSegment {
    int active_n = 0;
    int nlist = 0;
    int dim = 0;
    bool use_u8 = false;
    size_t base_id = 0;
    std::vector<int> counts;
    std::vector<size_t> offsets;
    std::vector<uint8_t> vectors_u8;
    std::vector<float> vectors_fp32;
    std::vector<idx_t> ids;
};

inline int hash_delta_cluster(int local_id, int nlist) {
    if (nlist <= 0) return 0;
    const uint64_t x = (uint64_t)(uint32_t)local_id * 11400714819323198485ull;
    return (int)(x % (uint64_t)nlist);
}

inline IvfDeltaSegment build_ivf_delta_segment_hash_publish(
    const WorkloadManifest& manifest,
    const InsertVectors& inserts,
    int active_n,
    int nlist,
    int dim)
{
    IvfDeltaSegment seg;
    const int take = std::min(active_n, inserts.n);
    if (take <= 0) return seg;
    if (nlist <= 0 || dim <= 0) throw std::runtime_error("invalid IVF delta segment shape");
    if (inserts.dim != dim) throw std::runtime_error("insert vector dim mismatch for IVF delta");
    if (!inserts.has_u8 && inserts.fp32.empty()) {
        throw std::runtime_error("IVF delta segment requires loaded insert vectors");
    }

    seg.active_n = take;
    seg.nlist = nlist;
    seg.dim = dim;
    seg.use_u8 = inserts.has_u8;
    seg.base_id = manifest.base_n;
    seg.counts.assign((size_t)nlist, 0);
    seg.offsets.assign((size_t)nlist, 0);

    std::vector<std::vector<int>> mutable_lists((size_t)nlist);
    for (int row = 0; row < take; ++row) {
        const int cid = hash_delta_cluster(row, nlist);
        mutable_lists[(size_t)cid].push_back(row);
    }

    size_t total = 0;
    int max_list = 0;
    long long nonempty = 0;
    for (int cid = 0; cid < nlist; ++cid) {
        const int cnt = (int)mutable_lists[(size_t)cid].size();
        seg.counts[(size_t)cid] = cnt;
        seg.offsets[(size_t)cid] = total;
        total += (size_t)cnt;
        max_list = std::max(max_list, cnt);
        nonempty += cnt > 0;
    }

    if (seg.use_u8) {
        seg.vectors_u8.assign((size_t)take * dim, 0);
    } else {
        seg.vectors_fp32.assign((size_t)take * dim, 0.0f);
    }
    seg.ids.assign((size_t)take, (idx_t)-1);

    for (int cid = 0; cid < nlist; ++cid) {
        size_t dst = seg.offsets[(size_t)cid];
        for (int row : mutable_lists[(size_t)cid]) {
            if (seg.use_u8) {
                std::memcpy(seg.vectors_u8.data() + dst * (size_t)dim,
                            inserts.u8.data() + (size_t)row * dim,
                            (size_t)dim * sizeof(uint8_t));
            } else {
                std::memcpy(seg.vectors_fp32.data() + dst * (size_t)dim,
                            inserts.fp32.data() + (size_t)row * dim,
                            (size_t)dim * sizeof(float));
            }
            seg.ids[dst] = (idx_t)(manifest.base_n + (size_t)row);
            ++dst;
        }
    }

    std::cout << "[insituann:update_delta_ivf:publish]"
              << " active_n=" << take
              << " nlist=" << nlist
              << " nonempty_lists=" << nonempty
              << " max_list=" << max_list
              << " storage=" << (seg.use_u8 ? "u8" : "fp32")
              << std::endl;
    return seg;
}

inline const IvfDeltaSegment* find_ivf_delta_segment(
    const std::vector<IvfDeltaSegment>& segments,
    int active_n)
{
    for (const IvfDeltaSegment& seg : segments) {
        if (seg.active_n == active_n) return &seg;
    }
    return nullptr;
}

inline void scan_ivf_delta_segment(
    const IvfDeltaSegment* seg,
    const float* queries_fp32,
    const uint8_t* queries_u8,
    const int* coarse_idx,
    int n_query,
    int nprobe,
    int dim,
    int topk,
    std::vector<idx_t>& delta_idx,
    std::vector<float>& delta_dist)
{
    delta_idx.assign((size_t)n_query * topk, (idx_t)-1);
    delta_dist.assign((size_t)n_query * topk, std::numeric_limits<float>::infinity());
    if (!seg || seg->active_n <= 0) return;
    if (seg->dim != dim) throw std::runtime_error("IVF delta segment dim mismatch");
    if (seg->use_u8 && !queries_u8) throw std::runtime_error("u8 IVF delta scan requires u8 queries");

    for (int q = 0; q < n_query; ++q) {
        std::vector<std::pair<float, idx_t>> best;
        best.reserve((size_t)topk);
        const float* q_fp32 = queries_fp32 ? queries_fp32 + (size_t)q * dim : nullptr;
        const uint8_t* q_u8 = queries_u8 ? queries_u8 + (size_t)q * dim : nullptr;
        for (int pidx = 0; pidx < nprobe; ++pidx) {
            const int cid = coarse_idx[(size_t)q * nprobe + pidx];
            if (cid < 0 || cid >= seg->nlist) continue;
            const size_t start = seg->offsets[(size_t)cid];
            const int len = seg->counts[(size_t)cid];
            for (int j = 0; j < len; ++j) {
                const size_t pos = start + (size_t)j;
                const idx_t id = seg->ids[pos];
                if (id < 0) continue;
                float dist = 0.0f;
                if (seg->use_u8) {
                    dist = l2_distance_u8_query(q_u8, seg->vectors_u8.data() + pos * (size_t)dim, dim);
                } else {
                    dist = (float)l2_distance(q_fp32, seg->vectors_fp32.data() + pos * (size_t)dim, dim);
                }
                insert_candidate(best, topk, dist, id);
            }
        }
        std::sort(best.begin(), best.end());
        for (int k = 0; k < (int)best.size(); ++k) {
            delta_dist[(size_t)q * topk + k] = best[(size_t)k].first;
            delta_idx[(size_t)q * topk + k] = best[(size_t)k].second;
        }
    }
}

}  // namespace insituann::bench::update_workload

#endif  // INSITUANN_TESTS_BENCHMARK_UPDATE_WORKLOAD_IVF_DELTA_CUH
