#include "cpu/utils/cpu_affinity.h"
#include "cuda/search/kernels/fine/cpu_fine/kernels/kernel_u8_v3.h"
#include "cuda/search/kernels/fine/cpu_fine/topk_local.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <string>
#include <vector>

namespace {

constexpr int kTopK = 10;

enum class BenchMode {
    ScanOnly,
    ScanU64Stream,
    ScanQueryXor,
    DistanceL1Abs,
    DistanceOnly,
    DistanceCompareThreshold,
    AppendOnly,
    LocalTopKHeap,
    LocalTopKThreshold,
    FullMergeHeap,
    FullMergeThreshold,
};

struct BenchResult {
    const char* label = "";
    BenchMode mode = BenchMode::ScanOnly;
    int reader_node = 0;
    int memory_node = 0;
    int threads = 0;
    int n_query = 0;
    int n_candidates = 0;
    int dim = 0;
    double ms = 0.0;
    double scan_ms = 0.0;
    double merge_ms = 0.0;
    double comps_per_s = 0.0;
    unsigned long long checksum = 0;
};

struct ThresholdTopK10 {
    float d[kTopK];
    int idx[kTopK];
    int size = 0;
    float threshold = 0.0f;

    inline void push(float dist, int id) {
        if (size < kTopK) {
            d[size] = dist;
            idx[size] = id;
            ++size;
            if (size == kTopK) {
                for (int i = 1; i < size; ++i) {
                    float dv = d[i];
                    int iv = idx[i];
                    int j = i - 1;
                    while (j >= 0 && d[j] > dv) {
                        d[j + 1] = d[j];
                        idx[j + 1] = idx[j];
                        --j;
                    }
                    d[j + 1] = dv;
                    idx[j + 1] = iv;
                }
                threshold = d[kTopK - 1];
            }
            return;
        }
        if (dist >= threshold) return;
        d[kTopK - 1] = dist;
        idx[kTopK - 1] = id;
        int pos = kTopK - 1;
        while (pos > 0 && d[pos] < d[pos - 1]) {
            const float td = d[pos - 1];
            d[pos - 1] = d[pos];
            d[pos] = td;
            const int ti = idx[pos - 1];
            idx[pos - 1] = idx[pos];
            idx[pos] = ti;
            --pos;
        }
        threshold = d[kTopK - 1];
    }
};

int parse_arg(int argc, char** argv, int idx, int fallback) {
    if (argc > idx) {
        const long v = std::strtol(argv[idx], nullptr, 10);
        if (v > 0) return static_cast<int>(v);
    }
    return fallback;
}

void first_touch(unsigned char* data, size_t bytes, int node, int threads) {
    const size_t page = 4096;
    const size_t pages = (bytes + page - 1) / page;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([=]() {
            insituann::pin_thread_to_numa_core(node, t);
            for (size_t p = static_cast<size_t>(t); p < pages; p += static_cast<size_t>(threads)) {
                const size_t off = p * page;
                if (off < bytes) data[off] = static_cast<unsigned char>(node + 1);
            }
        });
    }
    for (auto& worker : workers) worker.join();
}

void init_u8(unsigned char* data, size_t n_rows, int dim, int node, int threads) {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([=]() {
            insituann::pin_thread_to_numa_core(node, t);
            const size_t begin = n_rows * static_cast<size_t>(t) / static_cast<size_t>(threads);
            const size_t end = n_rows * static_cast<size_t>(t + 1) / static_cast<size_t>(threads);
            for (size_t i = begin; i < end; ++i) {
                unsigned char* row = data + i * static_cast<size_t>(dim);
                for (int d = 0; d < dim; ++d) {
                    row[d] = static_cast<unsigned char>((i * 131 + d * 17 + node * 29) & 255);
                }
            }
        });
    }
    for (auto& worker : workers) worker.join();
}

void finalize_topk(
    const std::vector<float>& src_dist,
    const std::vector<int>& src_idx,
    int n_threads,
    int n_query,
    int topk,
    unsigned long long* checksum_out)
{
    unsigned long long checksum = 0;
    for (int qi = 0; qi < n_query; ++qi) {
        float out_dist[16];
        int out_idx[16];
        insituann::cpu_fine::LocalTopK heap{};
        heap.size = 0;
        heap.dists = out_dist;
        heap.idxs = out_idx;
        for (int t = 0; t < n_threads; ++t) {
            const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(n_query) +
                                 static_cast<size_t>(qi)) * static_cast<size_t>(topk);
            for (int j = 0; j < topk; ++j) {
                const int idx = src_idx[base + static_cast<size_t>(j)];
                if (idx < 0) continue;
                heap.push(src_dist[base + static_cast<size_t>(j)], idx, topk);
            }
        }
        for (int j = 0; j < heap.size; ++j) {
            checksum += static_cast<unsigned long long>(heap.idxs[j]);
            checksum += static_cast<unsigned long long>(heap.dists[j]);
        }
    }
    if (checksum_out) *checksum_out = checksum;
}

BenchResult run_case(
    const char* label,
    BenchMode mode,
    const unsigned char* base,
    const unsigned char* queries,
    size_t n_base,
    int n_query,
    int n_candidates,
    int dim,
    int threads,
    int reader_node,
    int memory_node)
{
    std::vector<std::thread> workers;
    std::vector<unsigned long long> partial(static_cast<size_t>(threads), 0);
    std::vector<float> local_dist;
    std::vector<int> local_idx;
    if (mode != BenchMode::ScanOnly &&
        mode != BenchMode::ScanU64Stream &&
        mode != BenchMode::ScanQueryXor &&
        mode != BenchMode::DistanceL1Abs &&
        mode != BenchMode::DistanceOnly &&
        mode != BenchMode::DistanceCompareThreshold) {
        local_dist.assign(static_cast<size_t>(threads) * static_cast<size_t>(n_query) * kTopK, 0.0f);
        local_idx.assign(static_cast<size_t>(threads) * static_cast<size_t>(n_query) * kTopK, -1);
    }

    const auto start = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            insituann::pin_thread_to_numa_core(reader_node, t);
            const int q_begin = n_query * t / threads;
            const int q_end = n_query * (t + 1) / threads;
            unsigned long long checksum = 0;
            for (int q = q_begin; q < q_end; ++q) {
                const unsigned char* query = queries + static_cast<size_t>(q) * static_cast<size_t>(dim);
                const size_t start_idx =
                    (static_cast<size_t>(q) * 1000003ull) % (n_base - static_cast<size_t>(n_candidates));
                const unsigned char* ptr = base + start_idx * static_cast<size_t>(dim);
                insituann::cpu_fine::LocalTopK heap_topk{};
                ThresholdTopK10 threshold_topk{};
                float* append_dist = nullptr;
                int* append_idx = nullptr;
                int append_size = 0;
                float threshold = 0.0f;
                bool threshold_valid = false;
                if (mode != BenchMode::ScanOnly &&
                    mode != BenchMode::ScanU64Stream &&
                    mode != BenchMode::ScanQueryXor &&
                    mode != BenchMode::DistanceL1Abs &&
                    mode != BenchMode::DistanceOnly &&
                    mode != BenchMode::DistanceCompareThreshold) {
                    const size_t scratch_base =
                        (static_cast<size_t>(t) * static_cast<size_t>(n_query) +
                         static_cast<size_t>(q)) * static_cast<size_t>(kTopK);
                    append_dist = local_dist.data() + scratch_base;
                    append_idx = local_idx.data() + scratch_base;
                    for (int i = 0; i < kTopK; ++i) append_idx[i] = -1;
                    if (mode == BenchMode::LocalTopKHeap || mode == BenchMode::FullMergeHeap) {
                        heap_topk.size = 0;
                        heap_topk.dists = append_dist;
                        heap_topk.idxs = append_idx;
                    }
                }

                int i = 0;
                for (; i + 4 <= n_candidates; i += 4) {
                    const unsigned char* v0 = ptr + static_cast<size_t>(i + 0) * static_cast<size_t>(dim);
                    const unsigned char* v1 = ptr + static_cast<size_t>(i + 1) * static_cast<size_t>(dim);
                    const unsigned char* v2 = ptr + static_cast<size_t>(i + 2) * static_cast<size_t>(dim);
                    const unsigned char* v3 = ptr + static_cast<size_t>(i + 3) * static_cast<size_t>(dim);
                    if (mode == BenchMode::ScanOnly) {
                        uint32_t s0 = 0;
                        uint32_t s1 = 0;
                        uint32_t s2 = 0;
                        uint32_t s3 = 0;
                        for (int dd = 0; dd < dim; ++dd) {
                            s0 += static_cast<uint32_t>(v0[dd]);
                            s1 += static_cast<uint32_t>(v1[dd]);
                            s2 += static_cast<uint32_t>(v2[dd]);
                            s3 += static_cast<uint32_t>(v3[dd]);
                        }
                        checksum += static_cast<unsigned long long>(s0 + s1 + s2 + s3);
                        continue;
                    }
                    if (mode == BenchMode::ScanU64Stream) {
                        const auto* p0 = reinterpret_cast<const uint64_t*>(v0);
                        const auto* p1 = reinterpret_cast<const uint64_t*>(v1);
                        const auto* p2 = reinterpret_cast<const uint64_t*>(v2);
                        const auto* p3 = reinterpret_cast<const uint64_t*>(v3);
                        uint64_t s0 = 0;
                        uint64_t s1 = 0;
                        uint64_t s2 = 0;
                        uint64_t s3 = 0;
                        int dd = 0;
                        for (; dd + 8 <= dim; dd += 8) {
                            const int word = dd / 8;
                            s0 += p0[word];
                            s1 += p1[word];
                            s2 += p2[word];
                            s3 += p3[word];
                        }
                        for (; dd < dim; ++dd) {
                            s0 += static_cast<uint64_t>(v0[dd]);
                            s1 += static_cast<uint64_t>(v1[dd]);
                            s2 += static_cast<uint64_t>(v2[dd]);
                            s3 += static_cast<uint64_t>(v3[dd]);
                        }
                        checksum += static_cast<unsigned long long>(s0 + s1 + s2 + s3);
                        continue;
                    }
                    if (mode == BenchMode::ScanQueryXor) {
                        uint32_t s0 = 0;
                        uint32_t s1 = 0;
                        uint32_t s2 = 0;
                        uint32_t s3 = 0;
                        for (int dd = 0; dd < dim; ++dd) {
                            const uint32_t qv = static_cast<uint32_t>(query[dd]);
                            s0 += static_cast<uint32_t>(v0[dd]) ^ qv;
                            s1 += static_cast<uint32_t>(v1[dd]) ^ qv;
                            s2 += static_cast<uint32_t>(v2[dd]) ^ qv;
                            s3 += static_cast<uint32_t>(v3[dd]) ^ qv;
                        }
                        checksum += static_cast<unsigned long long>(s0 + s1 + s2 + s3);
                        continue;
                    }
                    if (mode == BenchMode::DistanceL1Abs) {
                        int32_t d0 = 0;
                        int32_t d1 = 0;
                        int32_t d2 = 0;
                        int32_t d3 = 0;
                        for (int dd = 0; dd < dim; ++dd) {
                            const int qv = static_cast<int>(query[dd]);
                            d0 += std::abs(static_cast<int>(v0[dd]) - qv);
                            d1 += std::abs(static_cast<int>(v1[dd]) - qv);
                            d2 += std::abs(static_cast<int>(v2[dd]) - qv);
                            d3 += std::abs(static_cast<int>(v3[dd]) - qv);
                        }
                        checksum += static_cast<unsigned long long>(d0 + d1 + d2 + d3);
                        continue;
                    }
                    const int32_t d0 = insituann::cpu_fine::U8V3Kernel::distance_q1(query, v0, dim);
                    const int32_t d1 = insituann::cpu_fine::U8V3Kernel::distance_q1(query, v1, dim);
                    const int32_t d2 = insituann::cpu_fine::U8V3Kernel::distance_q1(query, v2, dim);
                    const int32_t d3 = insituann::cpu_fine::U8V3Kernel::distance_q1(query, v3, dim);
                    if (mode == BenchMode::DistanceOnly) {
                        checksum += static_cast<unsigned long long>(d0 + d1 + d2 + d3);
                    } else if (mode == BenchMode::DistanceCompareThreshold) {
                        const int32_t vals[4] = {d0, d1, d2, d3};
                        for (int kk = 0; kk < 4; ++kk) {
                            const float dv = static_cast<float>(vals[kk]);
                            if (!threshold_valid) {
                                threshold = dv;
                                threshold_valid = true;
                                checksum += static_cast<unsigned long long>(vals[kk]);
                            } else if (dv < threshold) {
                                threshold = dv;
                                checksum += static_cast<unsigned long long>(vals[kk]);
                            }
                        }
                    } else if (mode == BenchMode::AppendOnly) {
                        if (append_size < kTopK) { append_dist[append_size] = static_cast<float>(d0); append_idx[append_size++] = i + 0; }
                        if (append_size < kTopK) { append_dist[append_size] = static_cast<float>(d1); append_idx[append_size++] = i + 1; }
                        if (append_size < kTopK) { append_dist[append_size] = static_cast<float>(d2); append_idx[append_size++] = i + 2; }
                        if (append_size < kTopK) { append_dist[append_size] = static_cast<float>(d3); append_idx[append_size++] = i + 3; }
                    } else if (mode == BenchMode::LocalTopKHeap || mode == BenchMode::FullMergeHeap) {
                        heap_topk.push(static_cast<float>(d0), i + 0, kTopK);
                        heap_topk.push(static_cast<float>(d1), i + 1, kTopK);
                        heap_topk.push(static_cast<float>(d2), i + 2, kTopK);
                        heap_topk.push(static_cast<float>(d3), i + 3, kTopK);
                    } else {
                        threshold_topk.push(static_cast<float>(d0), i + 0);
                        threshold_topk.push(static_cast<float>(d1), i + 1);
                        threshold_topk.push(static_cast<float>(d2), i + 2);
                        threshold_topk.push(static_cast<float>(d3), i + 3);
                    }
                }
                for (; i < n_candidates; ++i) {
                    const unsigned char* v = ptr + static_cast<size_t>(i) * static_cast<size_t>(dim);
                    if (mode == BenchMode::ScanOnly) {
                        uint32_t s = 0;
                        for (int dd = 0; dd < dim; ++dd) {
                            s += static_cast<uint32_t>(v[dd]);
                        }
                        checksum += static_cast<unsigned long long>(s);
                        continue;
                    }
                    if (mode == BenchMode::ScanU64Stream) {
                        const auto* p64 = reinterpret_cast<const uint64_t*>(v);
                        uint64_t s = 0;
                        int dd = 0;
                        for (; dd + 8 <= dim; dd += 8) {
                            s += p64[dd / 8];
                        }
                        for (; dd < dim; ++dd) {
                            s += static_cast<uint64_t>(v[dd]);
                        }
                        checksum += static_cast<unsigned long long>(s);
                        continue;
                    }
                    if (mode == BenchMode::ScanQueryXor) {
                        uint32_t s = 0;
                        for (int dd = 0; dd < dim; ++dd) {
                            s += static_cast<uint32_t>(v[dd]) ^ static_cast<uint32_t>(query[dd]);
                        }
                        checksum += static_cast<unsigned long long>(s);
                        continue;
                    }
                    if (mode == BenchMode::DistanceL1Abs) {
                        int32_t d = 0;
                        for (int dd = 0; dd < dim; ++dd) {
                            d += std::abs(static_cast<int>(v[dd]) - static_cast<int>(query[dd]));
                        }
                        checksum += static_cast<unsigned long long>(d);
                        continue;
                    }
                    const int32_t d = insituann::cpu_fine::U8V3Kernel::distance_q1(query, v, dim);
                    if (mode == BenchMode::DistanceOnly) {
                        checksum += static_cast<unsigned long long>(d);
                    } else if (mode == BenchMode::DistanceCompareThreshold) {
                        const float dv = static_cast<float>(d);
                        if (!threshold_valid) {
                            threshold = dv;
                            threshold_valid = true;
                            checksum += static_cast<unsigned long long>(d);
                        } else if (dv < threshold) {
                            threshold = dv;
                            checksum += static_cast<unsigned long long>(d);
                        }
                    } else if (mode == BenchMode::AppendOnly) {
                        if (append_size < kTopK) {
                            append_dist[append_size] = static_cast<float>(d);
                            append_idx[append_size++] = i;
                        }
                    } else if (mode == BenchMode::LocalTopKHeap || mode == BenchMode::FullMergeHeap) {
                        heap_topk.push(static_cast<float>(d), i, kTopK);
                    } else {
                        threshold_topk.push(static_cast<float>(d), i);
                    }
                }
                if (mode == BenchMode::AppendOnly) {
                    for (int j = 0; j < append_size; ++j) {
                        checksum += static_cast<unsigned long long>(append_idx[j]);
                        checksum += static_cast<unsigned long long>(append_dist[j]);
                    }
                }
                if (mode == BenchMode::LocalTopKHeap) {
                    for (int j = 0; j < heap_topk.size; ++j) {
                        checksum += static_cast<unsigned long long>(heap_topk.idxs[j]);
                        checksum += static_cast<unsigned long long>(heap_topk.dists[j]);
                    }
                }
                if (mode == BenchMode::LocalTopKThreshold) {
                    for (int j = 0; j < threshold_topk.size; ++j) {
                        checksum += static_cast<unsigned long long>(threshold_topk.idx[j]);
                        checksum += static_cast<unsigned long long>(threshold_topk.d[j]);
                    }
                }
                if (mode == BenchMode::FullMergeThreshold) {
                    for (int j = 0; j < threshold_topk.size; ++j) {
                        append_dist[j] = threshold_topk.d[j];
                        append_idx[j] = threshold_topk.idx[j];
                    }
                }
            }
            partial[static_cast<size_t>(t)] = checksum;
        });
    }
    for (auto& worker : workers) worker.join();
    const auto scan_stop = std::chrono::steady_clock::now();

    unsigned long long checksum = 0;
    for (auto v : partial) checksum += v;
    double merge_ms = 0.0;
    if (mode == BenchMode::FullMergeHeap || mode == BenchMode::FullMergeThreshold) {
        unsigned long long merge_checksum = 0;
        const auto merge_start = std::chrono::steady_clock::now();
        finalize_topk(local_dist, local_idx, threads, n_query, kTopK, &merge_checksum);
        const auto merge_stop = std::chrono::steady_clock::now();
        merge_ms = std::chrono::duration<double, std::milli>(merge_stop - merge_start).count();
        checksum += merge_checksum;
    }
    const auto stop = std::chrono::steady_clock::now();

    const double scan_ms = std::chrono::duration<double, std::milli>(scan_stop - start).count();
    const double ms = std::chrono::duration<double, std::milli>(stop - start).count();
    const double comparisons = static_cast<double>(n_query) * static_cast<double>(n_candidates);
    BenchResult result{};
    result.label = label;
    result.mode = mode;
    result.reader_node = reader_node;
    result.memory_node = memory_node;
    result.threads = threads;
    result.n_query = n_query;
    result.n_candidates = n_candidates;
    result.dim = dim;
    result.ms = ms;
    result.scan_ms = scan_ms;
    result.merge_ms = merge_ms;
    result.comps_per_s = ms > 0.0 ? comparisons / (ms / 1000.0) : 0.0;
    result.checksum = checksum;
    return result;
}

void print_result(const BenchResult& result) {
    const char* mode = "scan_only";
    if (result.mode == BenchMode::ScanU64Stream) mode = "scan_u64_stream";
    if (result.mode == BenchMode::ScanQueryXor) mode = "scan_query_xor";
    if (result.mode == BenchMode::DistanceL1Abs) mode = "distance_l1_abs";
    if (result.mode == BenchMode::DistanceOnly) mode = "distance_only";
    if (result.mode == BenchMode::DistanceCompareThreshold) mode = "distance_compare_threshold";
    if (result.mode == BenchMode::AppendOnly) mode = "append_only";
    if (result.mode == BenchMode::LocalTopKHeap) mode = "local_topk_heap";
    if (result.mode == BenchMode::LocalTopKThreshold) mode = "local_topk_threshold";
    if (result.mode == BenchMode::FullMergeHeap) mode = "full_merge_heap";
    if (result.mode == BenchMode::FullMergeThreshold) mode = "full_merge_threshold";
    std::printf(
        "[numa_u8_breakdown] %s mode=%s reader_node=%d memory_node=%d "
        "threads=%d n_query=%d n_candidates=%d dim=%d ms=%.3f scan_ms=%.3f merge_ms=%.3f comps_per_s=%.3e checksum=%llu\n",
        result.label,
        mode,
        result.reader_node,
        result.memory_node,
        result.threads,
        result.n_query,
        result.n_candidates,
        result.dim,
        result.ms,
        result.scan_ms,
        result.merge_ms,
        result.comps_per_s,
        result.checksum);
}

std::string mode_name(BenchMode mode) {
    switch (mode) {
        case BenchMode::ScanOnly: return "scan_only";
        case BenchMode::ScanU64Stream: return "scan_u64_stream";
        case BenchMode::ScanQueryXor: return "scan_query_xor";
        case BenchMode::DistanceL1Abs: return "distance_l1_abs";
        case BenchMode::DistanceOnly: return "distance_only";
        case BenchMode::DistanceCompareThreshold: return "distance_compare_threshold";
        case BenchMode::AppendOnly: return "append_only";
        case BenchMode::LocalTopKHeap: return "local_topk_heap";
        case BenchMode::LocalTopKThreshold: return "local_topk_threshold";
        case BenchMode::FullMergeHeap: return "full_merge_heap";
        case BenchMode::FullMergeThreshold: return "full_merge_threshold";
    }
    return "unknown";
}

void append_csv_row(
    const std::string& path,
    const BenchResult& local,
    const BenchResult& remote)
{
    const bool exists = std::ifstream(path).good();
    std::ofstream out(path, std::ios::app);
    if (!out) {
        std::fprintf(stderr, "[numa_u8_breakdown] failed to open csv: %s\n", path.c_str());
        return;
    }
    if (!exists) {
        out << "mode,threads,n_query,n_candidates,dim,"
            << "local_ms,remote_ms,remote_over_local,"
            << "local_scan_ms,remote_scan_ms,local_merge_ms,remote_merge_ms,"
            << "local_cps,remote_cps,cps_remote_over_local,"
            << "local_checksum,remote_checksum\n";
    }
    const double remote_over_local = local.ms > 0.0 ? remote.ms / local.ms : 0.0;
    const double cps_remote_over_local =
        local.comps_per_s > 0.0 ? remote.comps_per_s / local.comps_per_s : 0.0;
    out << mode_name(local.mode) << ','
        << local.threads << ','
        << local.n_query << ','
        << local.n_candidates << ','
        << local.dim << ','
        << local.ms << ','
        << remote.ms << ','
        << remote_over_local << ','
        << local.scan_ms << ','
        << remote.scan_ms << ','
        << local.merge_ms << ','
        << remote.merge_ms << ','
        << local.comps_per_s << ','
        << remote.comps_per_s << ','
        << cps_remote_over_local << ','
        << local.checksum << ','
        << remote.checksum << '\n';
}

void print_ratio(const char* tag, const BenchResult& local, const BenchResult& remote) {
    const double ratio = local.ms > 0.0 ? remote.ms / local.ms : 0.0;
    const double cps_ratio = local.comps_per_s > 0.0 ? remote.comps_per_s / local.comps_per_s : 0.0;
    std::printf(
        "[numa_u8_breakdown] %s local_ms=%.3f remote_ms=%.3f remote_over_local=%.4f "
        "local_cps=%.3e remote_cps=%.3e cps_remote_over_local=%.4f\n",
        tag,
        local.ms,
        remote.ms,
        ratio,
        local.comps_per_s,
        remote.comps_per_s,
        cps_ratio);
}

}  // namespace

int main(int argc, char** argv) {
    const int nodes = insituann::get_numa_node_count();
    if (nodes < 2) {
        std::printf("[numa_u8_breakdown] SKIP nodes=%d; need at least 2 NUMA nodes\n", nodes);
        return 0;
    }

    const auto per_node = insituann::get_numa_node_physical_cpu_ids_all();
    const int default_threads = std::max<int>(1, std::min(per_node[0].size(), per_node[1].size()));
    const int n_query = parse_arg(argc, argv, 1, 1024);
    const int n_candidates = parse_arg(argc, argv, 2, 65536);
    const int dim = parse_arg(argc, argv, 3, 128);
    const int threads = parse_arg(argc, argv, 4, std::min(32, default_threads));
    const std::string csv_path = argc > 5 ? argv[5] : "numa_u8_kernel_breakdown.csv";
    const size_t n_base = static_cast<size_t>(std::max(n_candidates + 1, n_candidates * 16));
    const size_t base_bytes = n_base * static_cast<size_t>(dim);
    const size_t query_bytes = static_cast<size_t>(n_query) * static_cast<size_t>(dim);

    std::printf(
        "[numa_u8_breakdown] nodes=%d node0_cpus=%zu node1_cpus=%zu n_base=%zu base_mib=%.1f "
        "query_mib=%.1f threads=%d\n",
        nodes,
        per_node[0].size(),
        per_node[1].size(),
        n_base,
        static_cast<double>(base_bytes) / 1024.0 / 1024.0,
        static_cast<double>(query_bytes) / 1024.0 / 1024.0,
        threads);

    unsigned char* base0 = nullptr;
    unsigned char* base1 = nullptr;
    unsigned char* query0 = nullptr;
    unsigned char* query1 = nullptr;
    if (posix_memalign(reinterpret_cast<void**>(&base0), 4096, base_bytes) != 0 ||
        posix_memalign(reinterpret_cast<void**>(&base1), 4096, base_bytes) != 0 ||
        posix_memalign(reinterpret_cast<void**>(&query0), 4096, query_bytes) != 0 ||
        posix_memalign(reinterpret_cast<void**>(&query1), 4096, query_bytes) != 0) {
        std::fprintf(stderr, "[numa_u8_breakdown] allocation failed\n");
        std::free(base0);
        std::free(base1);
        std::free(query0);
        std::free(query1);
        return 1;
    }

    first_touch(base0, base_bytes, 0, threads);
    first_touch(base1, base_bytes, 1, threads);
    first_touch(query0, query_bytes, 0, threads);
    first_touch(query1, query_bytes, 1, threads);
    init_u8(base0, n_base, dim, 0, threads);
    init_u8(base1, n_base, dim, 1, threads);
    init_u8(query0, static_cast<size_t>(n_query), dim, 0, threads);
    init_u8(query1, static_cast<size_t>(n_query), dim, 1, threads);

    const BenchResult s_local = run_case(
        "local0", BenchMode::ScanOnly, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult s_remote = run_case(
        "remote0", BenchMode::ScanOnly, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult su_local = run_case(
        "local0", BenchMode::ScanU64Stream, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult su_remote = run_case(
        "remote0", BenchMode::ScanU64Stream, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult sx_local = run_case(
        "local0", BenchMode::ScanQueryXor, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult sx_remote = run_case(
        "remote0", BenchMode::ScanQueryXor, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult l1_local = run_case(
        "local0", BenchMode::DistanceL1Abs, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult l1_remote = run_case(
        "remote0", BenchMode::DistanceL1Abs, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult d_local = run_case(
        "local0", BenchMode::DistanceOnly, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult d_remote = run_case(
        "remote0", BenchMode::DistanceOnly, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult dc_local = run_case(
        "local0", BenchMode::DistanceCompareThreshold, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult dc_remote = run_case(
        "remote0", BenchMode::DistanceCompareThreshold, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult a_local = run_case(
        "local0", BenchMode::AppendOnly, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult a_remote = run_case(
        "remote0", BenchMode::AppendOnly, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult th_local = run_case(
        "local0", BenchMode::LocalTopKHeap, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult th_remote = run_case(
        "remote0", BenchMode::LocalTopKHeap, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult tt_local = run_case(
        "local0", BenchMode::LocalTopKThreshold, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult tt_remote = run_case(
        "remote0", BenchMode::LocalTopKThreshold, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult fh_local = run_case(
        "local0", BenchMode::FullMergeHeap, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult fh_remote = run_case(
        "remote0", BenchMode::FullMergeHeap, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const BenchResult ft_local = run_case(
        "local0", BenchMode::FullMergeThreshold, base0, query0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const BenchResult ft_remote = run_case(
        "remote0", BenchMode::FullMergeThreshold, base1, query0, n_base, n_query, n_candidates, dim, threads, 0, 1);

    print_ratio("scan_only", s_local, s_remote);
    print_ratio("scan_u64_stream", su_local, su_remote);
    print_ratio("scan_query_xor", sx_local, sx_remote);
    print_ratio("distance_l1_abs", l1_local, l1_remote);
    print_ratio("distance_only", d_local, d_remote);
    print_ratio("distance_compare_threshold", dc_local, dc_remote);
    print_ratio("append_only", a_local, a_remote);
    print_ratio("local_topk_heap", th_local, th_remote);
    print_ratio("local_topk_threshold", tt_local, tt_remote);
    print_ratio("full_merge_heap", fh_local, fh_remote);
    print_ratio("full_merge_threshold", ft_local, ft_remote);

    append_csv_row(csv_path, s_local, s_remote);
    append_csv_row(csv_path, su_local, su_remote);
    append_csv_row(csv_path, sx_local, sx_remote);
    append_csv_row(csv_path, l1_local, l1_remote);
    append_csv_row(csv_path, d_local, d_remote);
    append_csv_row(csv_path, dc_local, dc_remote);
    append_csv_row(csv_path, a_local, a_remote);
    append_csv_row(csv_path, th_local, th_remote);
    append_csv_row(csv_path, tt_local, tt_remote);
    append_csv_row(csv_path, fh_local, fh_remote);
    append_csv_row(csv_path, ft_local, ft_remote);
    std::printf("[numa_u8_breakdown] csv=%s\n", csv_path.c_str());

    std::free(base0);
    std::free(base1);
    std::free(query0);
    std::free(query1);
    return 0;
}
