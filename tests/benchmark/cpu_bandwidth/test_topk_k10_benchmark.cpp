#include "cuda/search/kernels/fine/cpu_fine/topk_local.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kTopK = 10;

enum class Algo {
    Heap,
    AppendSort,
    ThresholdBuffer,
};

struct Result {
    const char* name = "";
    int n_streams = 0;
    int n_values = 0;
    double ms = 0.0;
    double values_per_s = 0.0;
    unsigned long long checksum = 0;
};

int parse_arg(int argc, char** argv, int idx, int fallback) {
    if (argc > idx) {
        const long v = std::strtol(argv[idx], nullptr, 10);
        if (v > 0) return static_cast<int>(v);
    }
    return fallback;
}

struct Pair {
    float dist;
    int idx;
};

inline void sort_pairs(Pair* a, int n) {
    for (int i = 1; i < n; ++i) {
        Pair x = a[i];
        int j = i - 1;
        while (j >= 0 && a[j].dist > x.dist) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = x;
    }
}

unsigned long long run_heap(const float* values, int n_streams, int n_values) {
    unsigned long long checksum = 0;
    std::vector<float> dist(static_cast<size_t>(n_streams) * kTopK, 0.0f);
    std::vector<int> idx(static_cast<size_t>(n_streams) * kTopK, -1);
    for (int s = 0; s < n_streams; ++s) {
        insituann::cpu_fine::LocalTopK topk{};
        topk.size = 0;
        topk.dists = dist.data() + static_cast<size_t>(s) * kTopK;
        topk.idxs = idx.data() + static_cast<size_t>(s) * kTopK;
        const float* stream = values + static_cast<size_t>(s) * static_cast<size_t>(n_values);
        for (int i = 0; i < n_values; ++i) {
            topk.push(stream[i], i, kTopK);
        }
        for (int j = 0; j < topk.size; ++j) {
            checksum += static_cast<unsigned long long>(topk.idxs[j]);
            checksum += static_cast<unsigned long long>(topk.dists[j]);
        }
    }
    return checksum;
}

unsigned long long run_append_sort(const float* values, int n_streams, int n_values) {
    unsigned long long checksum = 0;
    for (int s = 0; s < n_streams; ++s) {
        Pair best[kTopK + 1];
        int size = 0;
        const float* stream = values + static_cast<size_t>(s) * static_cast<size_t>(n_values);
        for (int i = 0; i < n_values; ++i) {
            const float v = stream[i];
            if (size < kTopK) {
                best[size++] = {v, i};
                if (size == kTopK) sort_pairs(best, size);
                continue;
            }
            if (v >= best[kTopK - 1].dist) continue;
            best[kTopK] = {v, i};
            sort_pairs(best, kTopK + 1);
            size = kTopK;
        }
        for (int j = 0; j < size; ++j) {
            checksum += static_cast<unsigned long long>(best[j].idx);
            checksum += static_cast<unsigned long long>(best[j].dist);
        }
    }
    return checksum;
}

unsigned long long run_threshold_buffer(const float* values, int n_streams, int n_values) {
    unsigned long long checksum = 0;
    for (int s = 0; s < n_streams; ++s) {
        Pair best[kTopK];
        int size = 0;
        float threshold = INFINITY;
        const float* stream = values + static_cast<size_t>(s) * static_cast<size_t>(n_values);
        for (int i = 0; i < n_values; ++i) {
            const float v = stream[i];
            if (size < kTopK) {
                best[size++] = {v, i};
                if (size == kTopK) {
                    sort_pairs(best, size);
                    threshold = best[kTopK - 1].dist;
                }
                continue;
            }
            if (v >= threshold) continue;
            best[kTopK - 1] = {v, i};
            int pos = kTopK - 1;
            while (pos > 0 && best[pos].dist < best[pos - 1].dist) {
                const Pair tmp = best[pos - 1];
                best[pos - 1] = best[pos];
                best[pos] = tmp;
                --pos;
            }
            threshold = best[kTopK - 1].dist;
        }
        for (int j = 0; j < size; ++j) {
            checksum += static_cast<unsigned long long>(best[j].idx);
            checksum += static_cast<unsigned long long>(best[j].dist);
        }
    }
    return checksum;
}

Result run_algo(Algo algo, const float* values, int n_streams, int n_values) {
    const auto start = std::chrono::steady_clock::now();
    unsigned long long checksum = 0;
    const char* name = "heap";
    switch (algo) {
        case Algo::Heap:
            checksum = run_heap(values, n_streams, n_values);
            name = "heap";
            break;
        case Algo::AppendSort:
            checksum = run_append_sort(values, n_streams, n_values);
            name = "append_sort";
            break;
        case Algo::ThresholdBuffer:
            checksum = run_threshold_buffer(values, n_streams, n_values);
            name = "threshold_buffer";
            break;
    }
    const auto stop = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(stop - start).count();
    const double total_values = static_cast<double>(n_streams) * static_cast<double>(n_values);
    Result r{};
    r.name = name;
    r.n_streams = n_streams;
    r.n_values = n_values;
    r.ms = ms;
    r.values_per_s = ms > 0.0 ? total_values / (ms / 1000.0) : 0.0;
    r.checksum = checksum;
    return r;
}

void print_result(const Result& r) {
    std::printf("[topk_k10] algo=%s streams=%d values=%d ms=%.3f values_per_s=%.3e checksum=%llu\n",
                r.name, r.n_streams, r.n_values, r.ms, r.values_per_s, r.checksum);
}

void print_speedup(const Result& base, const Result& other) {
    std::printf("[topk_k10] compare base=%s other=%s other_over_base=%.4f speedup=%.4f\n",
                base.name, other.name,
                base.ms > 0.0 ? other.ms / base.ms : 0.0,
                other.ms > 0.0 ? base.ms / other.ms : 0.0);
}

}  // namespace

int main(int argc, char** argv) {
    const int n_streams = parse_arg(argc, argv, 1, 8192);
    const int n_values = parse_arg(argc, argv, 2, 65536);
    const int seed = parse_arg(argc, argv, 3, 1234);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> values(static_cast<size_t>(n_streams) * static_cast<size_t>(n_values));
    for (float& v : values) v = dist(rng);

    const Result heap = run_algo(Algo::Heap, values.data(), n_streams, n_values);
    const Result append_sort = run_algo(Algo::AppendSort, values.data(), n_streams, n_values);
    const Result threshold_buffer = run_algo(Algo::ThresholdBuffer, values.data(), n_streams, n_values);

    print_result(heap);
    print_result(append_sort);
    print_result(threshold_buffer);
    print_speedup(heap, append_sort);
    print_speedup(heap, threshold_buffer);
    return 0;
}
