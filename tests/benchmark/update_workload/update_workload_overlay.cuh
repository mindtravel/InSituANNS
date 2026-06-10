#ifndef INSITUANN_TESTS_BENCHMARK_UPDATE_WORKLOAD_OVERLAY_CUH
#define INSITUANN_TESTS_BENCHMARK_UPDATE_WORKLOAD_OVERLAY_CUH

#include "update_workload_io.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace insituann::bench::update_workload {


struct StaticGtPool {
    std::vector<idx_t> ids;
    std::vector<float> dists;
    int n_query = 0;
    int k = 0;
};

inline uint64_t splitmix64_update(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline bool is_hash_deleted_id(idx_t id, size_t base_n, int active_delete_n) {
    if (active_delete_n <= 0 || id < 0 || (size_t)id >= base_n || base_n == 0) return false;
    const long double ratio = std::min<long double>(
        1.0L, (long double)active_delete_n / (long double)base_n);
    const long double threshold =
        ratio * (long double)std::numeric_limits<uint64_t>::max();
    return (long double)splitmix64_update((uint64_t)id) < threshold;
}

struct TombstoneView {
    size_t base_n = 0;
    int active_delete_n = 0;
    bool hash_ratio = false;

    bool contains(idx_t id) const {
        if (hash_ratio) return is_hash_deleted_id(id, base_n, active_delete_n);
        return false;
    }
};

inline TombstoneView hash_ratio_tombstone_view(size_t base_n, int active_delete_n) {
    TombstoneView view;
    view.base_n = base_n;
    view.active_delete_n = active_delete_n;
    view.hash_ratio = active_delete_n > 0;
    return view;
}

inline double l2_distance(const float* a, const float* b, int dim) {
    double sum = 0.0;
    for (int d = 0; d < dim; ++d) {
        const double diff = (double)a[d] - (double)b[d];
        sum += diff * diff;
    }
    return sum;
}

inline StaticGtPool load_static_gt_pool_ids(const std::string& path, int n_query, int requested_k) {
    int* raw = nullptr;
    int n = 0;
    int dim = 0;
    if (!insituann::dataset::BinaryFormat::load_ibin_to_host(path, &raw, n, dim)) {
        throw std::runtime_error("failed to load static gt pool: " + path);
    }
    if (n < n_query || dim <= 0) {
        delete[] raw;
        throw std::runtime_error("static gt pool shape is smaller than benchmark query count: " + path);
    }
    const int pool_k = requested_k > 0 ? std::min(requested_k, dim) : dim;
    StaticGtPool out;
    out.n_query = n_query;
    out.k = pool_k;
    out.ids.assign((size_t)n_query * pool_k, (idx_t)-1);
    out.dists.assign((size_t)n_query * pool_k, std::numeric_limits<float>::infinity());
    for (int q = 0; q < n_query; ++q) {
        for (int k = 0; k < pool_k; ++k) {
            out.ids[(size_t)q * pool_k + k] = (idx_t)raw[(size_t)q * dim + k];
        }
    }
    delete[] raw;
    return out;
}

inline float l2_distance_u8_query(const uint8_t* query, const uint8_t* vec, int dim) {
    int sum = 0;
    for (int d = 0; d < dim; ++d) {
        const int diff = (int)query[d] - (int)vec[d];
        sum += diff * diff;
    }
    return (float)sum;
}

inline void fill_static_gt_pool_distances(
    StaticGtPool& pool,
    const float* queries_fp32,
    const uint8_t* queries_u8,
    const idx_t* reordered_indices,
    const float* reordered_fp32,
    const uint8_t* reordered_u8,
    size_t n_total_vectors,
    int dim)
{
    if (pool.n_query <= 0 || pool.k <= 0) return;
    if (!queries_fp32) throw std::runtime_error("dynamic GT requires fp32 queries");
    if (!reordered_fp32 && !reordered_u8) {
        throw std::runtime_error("dynamic GT requires reordered base vectors");
    }

    std::unordered_map<idx_t, int> id_to_loc;
    id_to_loc.reserve(pool.ids.size() * 2 + 1);
    for (idx_t id : pool.ids) {
        if (id >= 0 && (size_t)id < n_total_vectors) id_to_loc.emplace(id, -1);
    }

    size_t unresolved = id_to_loc.size();
    for (size_t loc = 0; loc < n_total_vectors && unresolved > 0; ++loc) {
        const idx_t id = reordered_indices ? reordered_indices[loc] : (idx_t)loc;
        auto it = id_to_loc.find(id);
        if (it != id_to_loc.end() && it->second < 0) {
            it->second = (int)loc;
            --unresolved;
        }
    }

    for (int q = 0; q < pool.n_query; ++q) {
        const float* q_fp32 = queries_fp32 + (size_t)q * dim;
        const uint8_t* q_u8 = queries_u8 ? queries_u8 + (size_t)q * dim : nullptr;
        for (int k = 0; k < pool.k; ++k) {
            const size_t pos = (size_t)q * pool.k + k;
            const idx_t id = pool.ids[pos];
            auto it = id_to_loc.find(id);
            if (it == id_to_loc.end() || it->second < 0) continue;
            const size_t loc = (size_t)it->second;
            if (reordered_u8 && q_u8) {
                pool.dists[pos] = l2_distance_u8_query(q_u8, reordered_u8 + loc * (size_t)dim, dim);
            } else {
                pool.dists[pos] = (float)l2_distance(q_fp32, reordered_fp32 + loc * (size_t)dim, dim);
            }
        }
    }
}

inline void build_dynamic_gt(
    const StaticGtPool& static_pool,
    const std::vector<idx_t>& delta_idx,
    const std::vector<float>& delta_dist,
    const TombstoneView& tombstones,
    int n_query,
    int topk,
    int delta_k,
    std::vector<idx_t>& gt_ids)
{
    gt_ids.assign((size_t)n_query * topk, (idx_t)-1);
    for (int q = 0; q < n_query; ++q) {
        std::vector<std::pair<float, idx_t>> candidates;
        candidates.reserve((size_t)static_pool.k + (size_t)delta_k);
        for (int k = 0; k < static_pool.k; ++k) {
            const size_t pos = (size_t)q * static_pool.k + k;
            const idx_t id = static_pool.ids[pos];
            if (id < 0 || tombstones.contains(id)) continue;
            const float dist = static_pool.dists[pos];
            if (!std::isfinite(dist)) continue;
            candidates.emplace_back(dist, id);
        }
        for (int k = 0; k < delta_k; ++k) {
            const size_t pos = (size_t)q * delta_k + k;
            const idx_t id = delta_idx[pos];
            if (id < 0) continue;
            candidates.emplace_back(delta_dist[pos], id);
        }
        const int keep = std::min(topk, (int)candidates.size());
        if (keep > 0) std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end());
        for (int k = 0; k < keep; ++k) gt_ids[(size_t)q * topk + k] = candidates[k].second;
    }
}

struct RecallSummary {
    double recall1 = -1.0;
    double recall5 = -1.0;
    double recall10 = -1.0;
};

struct RunTiming {
    double wall_ms = 0.0;
    double main_ms = 0.0;
    double delta_ms = 0.0;
    double merge_ms = 0.0;
};

inline double elapsed_ms(std::chrono::high_resolution_clock::time_point start) {
    const auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

inline TombstoneView make_hash_tombstones(size_t base_n, const TimepointSpec& tp) {
    return hash_ratio_tombstone_view(base_n, tp.active_delete_n);
}

inline void insert_candidate(
    std::vector<std::pair<float, idx_t>>& heap,
    int limit,
    float dist,
    idx_t id)
{
    if (limit <= 0) return;
    if ((int)heap.size() < limit) {
        heap.emplace_back(dist, id);
        if ((int)heap.size() == limit) std::make_heap(heap.begin(), heap.end());
        return;
    }
    if (dist < heap.front().first) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = {dist, id};
        std::push_heap(heap.begin(), heap.end());
    }
}

inline void scan_delta_exact(
    const WorkloadManifest& manifest,
    const InsertVectors& inserts,
    int n_query,
    int dim,
    int active_insert_n,
    int merge_k,
    const float* queries,
    std::vector<idx_t>& delta_idx,
    std::vector<float>& delta_dist)
{
    const int scan_n = std::min(active_insert_n, inserts.n);
    delta_idx.assign((size_t)n_query * merge_k, (idx_t)-1);
    delta_dist.assign((size_t)n_query * merge_k, std::numeric_limits<float>::max());
    if (scan_n <= 0) return;

    for (int q = 0; q < n_query; ++q) {
        std::vector<std::pair<float, idx_t>> best;
        best.reserve(merge_k);
        const float* query = queries + (size_t)q * dim;
        for (int row = 0; row < scan_n; ++row) {
            const float* vec = inserts.fp32.data() + (size_t)row * dim;
            const float dist = (float)l2_distance(query, vec, dim);
            insert_candidate(best, merge_k, dist, (idx_t)(manifest.base_n + (size_t)row));
        }
        std::sort(best.begin(), best.end());
        for (int k = 0; k < (int)best.size(); ++k) {
            delta_dist[(size_t)q * merge_k + k] = best[k].first;
            delta_idx[(size_t)q * merge_k + k] = best[k].second;
        }
    }
}

inline void merge_static_delta(
    const std::vector<idx_t>& static_idx,
    const std::vector<float>& static_dist,
    const std::vector<idx_t>& delta_idx,
    const std::vector<float>& delta_dist,
    const TombstoneView& tombstones,
    int n_query,
    int static_k,
    int delta_k,
    int topk,
    std::vector<idx_t>& merged_idx)
{
    merged_idx.assign((size_t)n_query * topk, (idx_t)-1);
    for (int q = 0; q < n_query; ++q) {
        std::vector<std::pair<float, idx_t>> candidates;
        candidates.reserve(static_k + delta_k);
        for (int k = 0; k < static_k; ++k) {
            const idx_t id = static_idx[(size_t)q * static_k + k];
            if (id < 0 || tombstones.contains(id)) continue;
            candidates.emplace_back(static_dist[(size_t)q * static_k + k], id);
        }
        for (int k = 0; k < delta_k; ++k) {
            const idx_t id = delta_idx[(size_t)q * delta_k + k];
            if (id < 0) continue;
            candidates.emplace_back(delta_dist[(size_t)q * delta_k + k], id);
        }
        const int keep = std::min(topk, (int)candidates.size());
        if (keep > 0) std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end());
        for (int k = 0; k < keep; ++k) merged_idx[(size_t)q * topk + k] = candidates[k].second;
    }
}

inline double recall_at_k(
    const std::vector<idx_t>& result,
    const std::vector<idx_t>& gt,
    int n_query,
    int result_k,
    int gt_k,
    int k_eval)
{
    if (k_eval > result_k || k_eval > gt_k) return -1.0;
    long long hits = 0;
    for (int q = 0; q < n_query; ++q) {
        std::unordered_set<idx_t> truth;
        for (int k = 0; k < k_eval; ++k) {
            const idx_t id = gt[(size_t)q * gt_k + k];
            if (id >= 0) truth.insert(id);
        }
        for (int k = 0; k < k_eval; ++k) {
            if (truth.count(result[(size_t)q * result_k + k])) ++hits;
        }
    }
    return (double)hits / (double)((long long)n_query * k_eval);
}

inline RecallSummary compute_recall(
    const std::vector<idx_t>& result,
    const std::vector<idx_t>& gt,
    int n_query,
    int topk)
{
    RecallSummary out;
    out.recall1 = recall_at_k(result, gt, n_query, topk, topk, 1);
    out.recall5 = recall_at_k(result, gt, n_query, topk, topk, 5);
    out.recall10 = recall_at_k(result, gt, n_query, topk, topk, 10);
    return out;
}

}  // namespace insituann::bench::update_workload

#endif  // INSITUANN_TESTS_BENCHMARK_UPDATE_WORKLOAD_OVERLAY_CUH
