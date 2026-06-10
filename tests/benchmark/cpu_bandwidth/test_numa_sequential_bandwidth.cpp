#include "cpu/utils/cpu_affinity.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

struct CaseResult {
    int reader_node = 0;
    int memory_node = 0;
    int threads = 0;
    size_t bytes = 0;
    int repeats = 0;
    double ms = 0.0;
    double gbps = 0.0;
    unsigned long long checksum = 0;
};

size_t parse_size_mib(int argc, char** argv) {
    if (argc > 1) {
        const long v = std::strtol(argv[1], nullptr, 10);
        if (v > 0) return static_cast<size_t>(v) * 1024u * 1024u;
    }
    return 512ull * 1024ull * 1024ull;
}

int parse_positive_arg(int argc, char** argv, int idx, int fallback) {
    if (argc > idx) {
        const long v = std::strtol(argv[idx], nullptr, 10);
        if (v > 0) return static_cast<int>(v);
    }
    return fallback;
}

void first_touch_on_node(unsigned char* data, size_t bytes, int node, int threads) {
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
    for (auto& th : workers) th.join();
}

CaseResult measure_read(
    const unsigned char* data,
    size_t bytes,
    int reader_node,
    int memory_node,
    int threads,
    int repeats) {
    std::vector<std::thread> workers;
    std::vector<unsigned long long> sums(static_cast<size_t>(threads), 0);
    workers.reserve(static_cast<size_t>(threads));

    const auto start = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            insituann::pin_thread_to_numa_core(reader_node, t);
            const size_t begin = bytes * static_cast<size_t>(t) / static_cast<size_t>(threads);
            const size_t end = bytes * static_cast<size_t>(t + 1) / static_cast<size_t>(threads);
            const uint64_t* ptr = reinterpret_cast<const uint64_t*>(data + begin);
            const uint64_t* last = reinterpret_cast<const uint64_t*>(data + (end & ~(size_t)63));
            unsigned long long local = 0;
            for (int r = 0; r < repeats; ++r) {
                const uint64_t* p = ptr;
                for (; p + 8 <= last; p += 8) {
                    local += p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + p[7];
                }
            }
            sums[static_cast<size_t>(t)] = local;
        });
    }
    for (auto& th : workers) th.join();
    const auto stop = std::chrono::steady_clock::now();

    unsigned long long checksum = 0;
    for (auto v : sums) checksum += v;
    const double ms = std::chrono::duration<double, std::milli>(stop - start).count();
    const double gb = static_cast<double>(bytes) * static_cast<double>(repeats) / 1.0e9;
    CaseResult res;
    res.reader_node = reader_node;
    res.memory_node = memory_node;
    res.threads = threads;
    res.bytes = bytes;
    res.repeats = repeats;
    res.ms = ms;
    res.gbps = ms > 0.0 ? gb / (ms / 1000.0) : 0.0;
    res.checksum = checksum;
    return res;
}

void print_result(const CaseResult& r, const char* label) {
    std::printf(
        "[numa_seq_bw] %s reader_node=%d memory_node=%d threads=%d bytes=%zu repeats=%d ms=%.3f gbps=%.3f checksum=%llu\n",
        label,
        r.reader_node,
        r.memory_node,
        r.threads,
        r.bytes,
        r.repeats,
        r.ms,
        r.gbps,
        r.checksum);
}

}  // namespace

int main(int argc, char** argv) {
    const int nodes = insituann::get_numa_node_count();
    if (nodes < 2) {
        std::printf("[numa_seq_bw] SKIP nodes=%d; need at least 2 NUMA nodes\n", nodes);
        return 0;
    }

    const auto per_node_cpus = insituann::get_numa_node_physical_cpu_ids_all();
    const int default_threads = std::max<int>(1, std::min(per_node_cpus[0].size(), per_node_cpus[1].size()));
    const size_t bytes = parse_size_mib(argc, argv);
    const int threads = std::max(1, parse_positive_arg(argc, argv, 2, default_threads));
    const int repeats = std::max(1, parse_positive_arg(argc, argv, 3, 4));

    std::printf("[numa_seq_bw] nodes=%d size_mib=%.1f threads=%d repeats=%d\n",
                nodes, static_cast<double>(bytes) / 1024.0 / 1024.0, threads, repeats);
    for (int node = 0; node < std::min(nodes, 2); ++node) {
        std::printf("[numa_seq_bw] node=%d physical_cpus=%zu\n", node, per_node_cpus[static_cast<size_t>(node)].size());
    }

    unsigned char* mem0 = nullptr;
    unsigned char* mem1 = nullptr;
    if (posix_memalign(reinterpret_cast<void**>(&mem0), 4096, bytes) != 0 ||
        posix_memalign(reinterpret_cast<void**>(&mem1), 4096, bytes) != 0) {
        std::fprintf(stderr, "[numa_seq_bw] ERROR: allocation failed bytes=%zu\n", bytes);
        std::free(mem0);
        std::free(mem1);
        return 1;
    }

    first_touch_on_node(mem0, bytes, 0, threads);
    first_touch_on_node(mem1, bytes, 1, threads);

    // Warm up TLB/cache state without using these timings.
    (void)measure_read(mem0, bytes, 0, 0, threads, 1);
    (void)measure_read(mem1, bytes, 1, 1, threads, 1);

    const CaseResult local0 = measure_read(mem0, bytes, 0, 0, threads, repeats);
    const CaseResult remote0 = measure_read(mem1, bytes, 0, 1, threads, repeats);
    const CaseResult local1 = measure_read(mem1, bytes, 1, 1, threads, repeats);
    const CaseResult remote1 = measure_read(mem0, bytes, 1, 0, threads, repeats);

    print_result(local0, "local0");
    print_result(remote0, "remote0_reads_node1");
    print_result(local1, "local1");
    print_result(remote1, "remote1_reads_node0");

    const double local_avg = 0.5 * (local0.gbps + local1.gbps);
    const double remote_avg = 0.5 * (remote0.gbps + remote1.gbps);
    const double remote_over_local = local_avg > 0.0 ? remote_avg / local_avg : 0.0;
    std::printf("[numa_seq_bw] local_avg_gbps=%.3f remote_avg_gbps=%.3f remote_over_local=%.4f local_over_remote=%.4f\n",
                local_avg, remote_avg, remote_over_local,
                remote_avg > 0.0 ? local_avg / remote_avg : 0.0);

    std::free(mem0);
    std::free(mem1);
    return local_avg > 0.0 && remote_avg > 0.0 ? 0 : 1;
}
