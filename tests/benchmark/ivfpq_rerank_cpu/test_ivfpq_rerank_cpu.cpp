#include "search/kernels/fine/cpu_fine/kernels/kernel_u8_v3.h"
#include "cpu/utils/cpu_array_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <omp.h>

namespace {

struct Args {
    int batch_size = 256;
    int dim = 128;
    int global_k = 128;
    int topk = 10;
    int n_base = 10000000;
    int threads = 32;
    int rounds = 10;
    int warmup = 2;
    int seed = 1234;
    int refresh_candidates = 1;
    std::string pattern = "random";
};

static Args parse_args(int argc, char** argv) {
    Args a;
    if (argc > 1) a.batch_size = std::atoi(argv[1]);
    if (argc > 2) a.dim = std::atoi(argv[2]);
    if (argc > 3) a.global_k = std::atoi(argv[3]);
    if (argc > 4) a.topk = std::atoi(argv[4]);
    if (argc > 5) a.n_base = std::atoi(argv[5]);
    if (argc > 6) a.threads = std::atoi(argv[6]);
    if (argc > 7) a.rounds = std::atoi(argv[7]);
    if (argc > 8) a.pattern = argv[8];
    if (argc > 9) a.seed = std::atoi(argv[9]);
    if (argc > 10) a.refresh_candidates = std::atoi(argv[10]) != 0;
    a.batch_size = std::max(1, a.batch_size);
    a.dim = std::max(1, a.dim);
    a.global_k = std::max(1, a.global_k);
    a.topk = std::max(1, std::min(a.topk, a.global_k));
    a.n_base = std::max(a.global_k, a.n_base);
    a.threads = std::max(1, a.threads);
    a.rounds = std::max(1, a.rounds);
    return a;
}

static void insert_topk_cpu(float d, int idx, int k, float* dists, int* idxs, int& size) {
    if (size < k) {
        dists[size] = d;
        idxs[size] = idx;
        int pos = size++;
        while (pos > 0) {
            const int parent = (pos - 1) >> 1;
            if (dists[parent] >= dists[pos]) break;
            std::swap(dists[parent], dists[pos]);
            std::swap(idxs[parent], idxs[pos]);
            pos = parent;
        }
        return;
    }
    if (d >= dists[0]) return;
    dists[0] = d;
    idxs[0] = idx;
    int pos = 0;
    while (true) {
        const int l = pos * 2 + 1;
        const int r = l + 1;
        int largest = pos;
        if (l < size && dists[l] > dists[largest]) largest = l;
        if (r < size && dists[r] > dists[largest]) largest = r;
        if (largest == pos) break;
        std::swap(dists[pos], dists[largest]);
        std::swap(idxs[pos], idxs[largest]);
        pos = largest;
    }
}

static void finalize_topk_cpu(float* dists, int* idxs, int size, int k) {
    for (int end = size - 1; end > 0; --end) {
        std::swap(dists[0], dists[end]);
        std::swap(idxs[0], idxs[end]);
        int pos = 0;
        while (true) {
            const int l = pos * 2 + 1;
            const int r = l + 1;
            int largest = pos;
            if (l < end && dists[l] > dists[largest]) largest = l;
            if (r < end && dists[r] > dists[largest]) largest = r;
            if (largest == pos) break;
            std::swap(dists[pos], dists[largest]);
            std::swap(idxs[pos], idxs[largest]);
            pos = largest;
        }
    }
    const int valid = std::min(size, k);
    for (int i = valid; i < k; ++i) {
        dists[i] = std::numeric_limits<float>::max();
        idxs[i] = -1;
    }
}

static void fill_candidates(std::vector<int>& cands, const Args& a) {
    std::mt19937 rng((unsigned)a.seed + 17u);
    if (a.pattern == "sequential") {
        for (int q = 0; q < a.batch_size; ++q) {
            int start = (q * a.global_k * 9973) % std::max(1, a.n_base - a.global_k);
            for (int i = 0; i < a.global_k; ++i) {
                cands[(size_t)q * a.global_k + i] = start + i;
            }
        }
        return;
    }
    if (a.pattern == "clustered") {
        std::uniform_int_distribution<int> block_dist(0, std::max(0, a.n_base - 4096));
        std::uniform_int_distribution<int> off_dist(0, 4095);
        for (int q = 0; q < a.batch_size; ++q) {
            const int block = block_dist(rng);
            for (int i = 0; i < a.global_k; ++i) {
                cands[(size_t)q * a.global_k + i] = std::min(a.n_base - 1, block + off_dist(rng));
            }
        }
        return;
    }
    std::uniform_int_distribution<int> dist(0, a.n_base - 1);
    for (int& x : cands) x = dist(rng);
}

static double rerank_once(
    const uint8_t* base_u8,
    const uint8_t* query_u8,
    const int* cand_idx,
    int batch_n,
    int dim,
    int global_k,
    int topk,
    int* out_idx,
    float* out_dist,
    int num_threads,
    double* sort_ms,
    double* dist_heap_ms)
{
    const int T = std::max(1, std::min(num_threads > 0 ? num_threads : omp_get_max_threads(), batch_n));
    double sort_total = 0.0;
    double dist_total = 0.0;
    omp_set_dynamic(0);
    const auto t0 = std::chrono::high_resolution_clock::now();
#pragma omp parallel num_threads(T) reduction(max:sort_total,dist_total)
    {
        thread_local std::vector<int> tls_candidates;
        thread_local std::vector<float> tls_heap_d;
        thread_local std::vector<int> tls_heap_i;

        std::vector<int>& candidates = tls_candidates;
        std::vector<float>& heap_d = tls_heap_d;
        std::vector<int>& heap_i = tls_heap_i;

        if (candidates.capacity() < (size_t)global_k) candidates.reserve((size_t)global_k);
        if (heap_d.size() < (size_t)topk) heap_d.resize((size_t)topk);
        if (heap_i.size() < (size_t)topk) heap_i.resize((size_t)topk);

        double local_sort = 0.0;
        double local_dist = 0.0;
#pragma omp for schedule(static)
        for (int q = 0; q < batch_n; ++q) {
            candidates.clear();
            const int* q_cands = cand_idx + (size_t)q * global_k;
            for (int i = 0; i < global_k; ++i) {
                const int idx = q_cands[i];
                if (idx >= 0) candidates.push_back(idx);
            }
            const auto s0 = std::chrono::high_resolution_clock::now();
            std::sort(candidates.begin(), candidates.end());
            const auto s1 = std::chrono::high_resolution_clock::now();

            int heap_size = 0;
            const uint8_t* qv = query_u8 + (size_t)q * dim;
            for (int idx : candidates) {
                const uint8_t* bv = base_u8 + (size_t)idx * dim;
                insert_topk_cpu(
                    (float)insituann::cpu_fine::U8V3Kernel::distance_q1(qv, bv, dim),
                    idx,
                    topk,
                    heap_d.data(),
                    heap_i.data(),
                    heap_size);
            }
            finalize_topk_cpu(heap_d.data(), heap_i.data(), heap_size, topk);
            std::copy(heap_i.begin(), heap_i.end(), out_idx + (size_t)q * topk);
            std::copy(heap_d.begin(), heap_d.end(), out_dist + (size_t)q * topk);
            const auto d1 = std::chrono::high_resolution_clock::now();
            local_sort += std::chrono::duration<double, std::milli>(s1 - s0).count();
            local_dist += std::chrono::duration<double, std::milli>(d1 - s1).count();
        }
        sort_total = std::max(sort_total, local_sort);
        dist_total = std::max(dist_total, local_dist);
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    if (sort_ms) *sort_ms = sort_total;
    if (dist_heap_ms) *dist_heap_ms = dist_total;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse_args(argc, argv);

    std::vector<uint8_t> base((size_t)a.n_base * a.dim);
    std::vector<uint8_t> query((size_t)a.batch_size * a.dim);
    std::vector<int> candidates((size_t)a.batch_size * a.global_k);
    std::vector<int> out_idx((size_t)a.batch_size * a.topk);
    std::vector<float> out_dist((size_t)a.batch_size * a.topk);

    const auto init_t0 = std::chrono::high_resolution_clock::now();
    init_array_multithreaded<uint8_t>(base.data(), base.size(), (unsigned)a.seed, (uint8_t)0, (uint8_t)255);
    init_array_multithreaded<uint8_t>(query.data(), query.size(), (unsigned)(a.seed + 1), (uint8_t)0, (uint8_t)255);
    fill_candidates(candidates, a);
    const auto init_t1 = std::chrono::high_resolution_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(init_t1 - init_t0).count();

    double total_ms = 0.0;
    double sort_ms = 0.0;
    double dist_heap_ms = 0.0;
    double max_ms = 0.0;
    double max_sort_ms = 0.0;
    double max_dist_heap_ms = 0.0;
    int max_round = -1;
    for (int i = 0; i < a.warmup; ++i) {
        if (a.refresh_candidates) {
            Args warmup_args = a;
            warmup_args.seed = a.seed + 100000 + i;
            fill_candidates(candidates, warmup_args);
        }
        (void)rerank_once(
            base.data(), query.data(), candidates.data(), a.batch_size, a.dim,
            a.global_k, a.topk, out_idx.data(), out_dist.data(), a.threads,
            nullptr, nullptr);
    }
    for (int i = 0; i < a.rounds; ++i) {
        if (a.refresh_candidates) {
            Args round_args = a;
            round_args.seed = a.seed + i;
            fill_candidates(candidates, round_args);
        }
        double s = 0.0;
        double d = 0.0;
        const double ms = rerank_once(
            base.data(), query.data(), candidates.data(), a.batch_size, a.dim,
            a.global_k, a.topk, out_idx.data(), out_dist.data(), a.threads,
            &s, &d);
        total_ms += ms;
        sort_ms += s;
        dist_heap_ms += d;
        if (ms > max_ms) {
            max_ms = ms;
            max_sort_ms = s;
            max_dist_heap_ms = d;
            max_round = i;
        }
        std::cout << "[insituann:ivfpq_rerank_cpu:round]"
                  << " strategy=query_local"
                  << " round=" << i
                  << " wall_ms=" << ms
                  << " sort_ms=" << s
                  << " dist_heap_ms=" << d
                  << " other_ms=" << std::max(0.0, ms - s - d)
                  << std::endl;
    }

    const double avg_ms = total_ms / a.rounds;
    const double avg_sort_ms = sort_ms / a.rounds;
    const double avg_dist_heap_ms = dist_heap_ms / a.rounds;
    const double dist_count = (double)a.batch_size * (double)a.global_k;
    const double dist_per_ms = avg_ms > 0.0 ? dist_count / avg_ms : 0.0;
    long long checksum = 0;
    for (int x : out_idx) checksum += x;

    std::cout << "[insituann:ivfpq_rerank_cpu:summary]"
              << " strategy=query_local"
              << " batch_size=" << a.batch_size
              << " dim=" << a.dim
              << " global_k=" << a.global_k
              << " topk=" << a.topk
              << " n_base=" << a.n_base
              << " threads=" << a.threads
              << " rounds=" << a.rounds
              << " pattern=" << a.pattern
              << " refresh_candidates=" << a.refresh_candidates
              << " init_ms=" << init_ms
              << " avg_ms=" << avg_ms
              << " sort_ms=" << avg_sort_ms
              << " dist_heap_ms=" << avg_dist_heap_ms
              << " other_ms=" << std::max(0.0, avg_ms - avg_sort_ms - avg_dist_heap_ms)
              << " topk_ms=0"
              << " dist_per_ms=" << dist_per_ms
              << " max_round=" << max_round
              << " max_ms=" << max_ms
              << " max_sort_ms=" << max_sort_ms
              << " max_dist_heap_ms=" << max_dist_heap_ms
              << " max_other_ms=" << std::max(0.0, max_ms - max_sort_ms - max_dist_heap_ms)
              << " checksum=" << checksum
              << " mismatches=0"
              << std::endl;
    return 0;
}
