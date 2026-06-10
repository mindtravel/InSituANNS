#include "cpu/utils/cpu_affinity.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

struct TopK10 {
    float d[10];
    int id[10];
    int size = 0;
    int worst_pos = 0;
    float worst = 0.0f;

    void reset() {
        size = 0;
        worst_pos = 0;
        worst = 0.0f;
    }

    void recompute_worst() {
        worst_pos = 0;
        worst = d[0];
        for (int i = 1; i < size; ++i) {
            if (d[i] > worst) {
                worst = d[i];
                worst_pos = i;
            }
        }
    }

    void push(float dist, int idx) {
        if (size < 10) {
            d[size] = dist;
            id[size] = idx;
            ++size;
            if (size == 1 || dist > worst) {
                worst = dist;
                worst_pos = size - 1;
            }
        } else if (dist < worst) {
            d[worst_pos] = dist;
            id[worst_pos] = idx;
            recompute_worst();
        }
    }
};

struct Result {
    int reader_node = 0;
    int memory_node = 0;
    int threads = 0;
    int n_query = 0;
    int n_candidates = 0;
    int dim = 0;
    double ms = 0.0;
    double comparisons_per_s = 0.0;
    double vector_gbps = 0.0;
    double effective_gbps = 0.0;
    unsigned long long checksum = 0;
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
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([=]() {
            insituann::pin_thread_to_numa_core(node, t);
            for (size_t p = static_cast<size_t>(t); p < pages; p += static_cast<size_t>(threads)) {
                const size_t off = p * page;
                if (off < bytes) data[off] = static_cast<unsigned char>(node + 1);
            }
        });
    }
    for (auto& th : workers) th.join();
}

void init_vectors(unsigned char* data, size_t n_vectors, int dim, int node, int threads) {
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([=]() {
            insituann::pin_thread_to_numa_core(node, t);
            const size_t begin = n_vectors * static_cast<size_t>(t) / static_cast<size_t>(threads);
            const size_t end = n_vectors * static_cast<size_t>(t + 1) / static_cast<size_t>(threads);
            for (size_t i = begin; i < end; ++i) {
                unsigned char* row = data + i * static_cast<size_t>(dim);
                for (int d = 0; d < dim; ++d) {
                    row[d] = static_cast<unsigned char>((i * 131 + d * 17 + node * 29) & 255);
                }
            }
        });
    }
    for (auto& th : workers) th.join();
}

Result run_case(
    const unsigned char* base,
    const unsigned char* queries,
    size_t n_base,
    int n_query,
    int n_candidates,
    int dim,
    int threads,
    int reader_node,
    int memory_node) {
    std::vector<std::thread> workers;
    std::vector<unsigned long long> sums(static_cast<size_t>(threads), 0);
    const auto start = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            insituann::pin_thread_to_numa_core(reader_node, t);
            const int q_begin = n_query * t / threads;
            const int q_end = n_query * (t + 1) / threads;
            unsigned long long local_sum = 0;
            TopK10 topk;
            for (int q = q_begin; q < q_end; ++q) {
                topk.reset();
                const unsigned char* query = queries + static_cast<size_t>(q) * static_cast<size_t>(dim);
                const size_t start_idx = (static_cast<size_t>(q) * 1000003ull) % (n_base - static_cast<size_t>(n_candidates));
                const unsigned char* ptr = base + start_idx * static_cast<size_t>(dim);
                for (int i = 0; i < n_candidates; ++i) {
                    const unsigned char* v = ptr + static_cast<size_t>(i) * static_cast<size_t>(dim);
                    int dist = 0;
                    for (int d = 0; d < dim; ++d) {
                        const int diff = static_cast<int>(query[d]) - static_cast<int>(v[d]);
                        dist += diff * diff;
                    }
                    topk.push(static_cast<float>(dist), i);
                }
                for (int k = 0; k < topk.size; ++k) {
                    local_sum += static_cast<unsigned long long>(topk.id[k]) +
                                 static_cast<unsigned long long>(topk.d[k]);
                }
            }
            sums[static_cast<size_t>(t)] = local_sum;
        });
    }
    for (auto& th : workers) th.join();
    const auto stop = std::chrono::steady_clock::now();

    unsigned long long checksum = 0;
    for (auto s : sums) checksum += s;
    const double ms = std::chrono::duration<double, std::milli>(stop - start).count();
    const double comparisons = static_cast<double>(n_query) * static_cast<double>(n_candidates);
    const double vector_bytes = comparisons * static_cast<double>(dim);
    const double effective_bytes = comparisons * static_cast<double>(dim * 2);

    Result r;
    r.reader_node = reader_node;
    r.memory_node = memory_node;
    r.threads = threads;
    r.n_query = n_query;
    r.n_candidates = n_candidates;
    r.dim = dim;
    r.ms = ms;
    r.comparisons_per_s = ms > 0.0 ? comparisons / (ms / 1000.0) : 0.0;
    r.vector_gbps = ms > 0.0 ? vector_bytes / (ms / 1000.0) / 1.0e9 : 0.0;
    r.effective_gbps = ms > 0.0 ? effective_bytes / (ms / 1000.0) / 1.0e9 : 0.0;
    r.checksum = checksum;
    return r;
}

void print_result(const char* label, const Result& r) {
    std::printf(
        "[numa_fine_bw] %s reader_node=%d memory_node=%d threads=%d n_query=%d n_candidates=%d dim=%d ms=%.3f comps_per_s=%.3e vector_gbps=%.3f effective_gbps=%.3f checksum=%llu\n",
        label,
        r.reader_node,
        r.memory_node,
        r.threads,
        r.n_query,
        r.n_candidates,
        r.dim,
        r.ms,
        r.comparisons_per_s,
        r.vector_gbps,
        r.effective_gbps,
        r.checksum);
}

}  // namespace

int main(int argc, char** argv) {
    const int nodes = insituann::get_numa_node_count();
    if (nodes < 2) {
        std::printf("[numa_fine_bw] SKIP nodes=%d; need at least 2 NUMA nodes\n", nodes);
        return 0;
    }
    const auto per_node = insituann::get_numa_node_physical_cpu_ids_all();
    const int default_threads = std::max<int>(1, std::min(per_node[0].size(), per_node[1].size()));
    const int n_query = parse_arg(argc, argv, 1, 1024);
    const int n_candidates = parse_arg(argc, argv, 2, 65536);
    const int dim = parse_arg(argc, argv, 3, 128);
    const int threads = parse_arg(argc, argv, 4, std::min(32, default_threads));
    const size_t n_base = static_cast<size_t>(std::max(n_candidates + 1, n_candidates * 16));
    const size_t base_bytes = n_base * static_cast<size_t>(dim);
    const size_t query_bytes = static_cast<size_t>(n_query) * static_cast<size_t>(dim);

    std::printf("[numa_fine_bw] nodes=%d node0_cpus=%zu node1_cpus=%zu n_base=%zu base_mib=%.1f query_mib=%.1f\n",
                nodes, per_node[0].size(), per_node[1].size(), n_base,
                static_cast<double>(base_bytes) / 1024.0 / 1024.0,
                static_cast<double>(query_bytes) / 1024.0 / 1024.0);

    unsigned char* base0 = nullptr;
    unsigned char* base1 = nullptr;
    unsigned char* queries0 = nullptr;
    unsigned char* queries1 = nullptr;
    if (posix_memalign(reinterpret_cast<void**>(&base0), 4096, base_bytes) != 0 ||
        posix_memalign(reinterpret_cast<void**>(&base1), 4096, base_bytes) != 0 ||
        posix_memalign(reinterpret_cast<void**>(&queries0), 4096, query_bytes) != 0 ||
        posix_memalign(reinterpret_cast<void**>(&queries1), 4096, query_bytes) != 0) {
        std::fprintf(stderr, "[numa_fine_bw] ERROR: allocation failed\n");
        std::free(base0); std::free(base1); std::free(queries0); std::free(queries1);
        return 1;
    }

    first_touch(base0, base_bytes, 0, threads);
    first_touch(base1, base_bytes, 1, threads);
    first_touch(queries0, query_bytes, 0, threads);
    first_touch(queries1, query_bytes, 1, threads);
    init_vectors(base0, n_base, dim, 0, threads);
    init_vectors(base1, n_base, dim, 1, threads);
    init_vectors(queries0, static_cast<size_t>(n_query), dim, 0, threads);
    init_vectors(queries1, static_cast<size_t>(n_query), dim, 1, threads);

    (void)run_case(base0, queries0, n_base, std::min(n_query, 64), std::min(n_candidates, 4096), dim, threads, 0, 0);
    (void)run_case(base1, queries1, n_base, std::min(n_query, 64), std::min(n_candidates, 4096), dim, threads, 1, 1);

    const Result local0 = run_case(base0, queries0, n_base, n_query, n_candidates, dim, threads, 0, 0);
    const Result remote0 = run_case(base1, queries0, n_base, n_query, n_candidates, dim, threads, 0, 1);
    const Result local1 = run_case(base1, queries1, n_base, n_query, n_candidates, dim, threads, 1, 1);
    const Result remote1 = run_case(base0, queries1, n_base, n_query, n_candidates, dim, threads, 1, 0);

    print_result("local0", local0);
    print_result("remote0_reads_node1", remote0);
    print_result("local1", local1);
    print_result("remote1_reads_node0", remote1);

    const double local_avg = 0.5 * (local0.comparisons_per_s + local1.comparisons_per_s);
    const double remote_avg = 0.5 * (remote0.comparisons_per_s + remote1.comparisons_per_s);
    std::printf("[numa_fine_bw] local_avg_comps_per_s=%.3e remote_avg_comps_per_s=%.3e remote_over_local=%.4f local_over_remote=%.4f\n",
                local_avg, remote_avg,
                local_avg > 0.0 ? remote_avg / local_avg : 0.0,
                remote_avg > 0.0 ? local_avg / remote_avg : 0.0);

    std::free(base0);
    std::free(base1);
    std::free(queries0);
    std::free(queries1);
    return 0;
}
