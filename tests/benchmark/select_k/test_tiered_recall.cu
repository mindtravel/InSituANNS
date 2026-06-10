#include "search/coarse/topk_reducer.cuh"
#include "benchmark/search_benchmark.h"
#include "cpu_utils.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct Pair {
    float dist;
    int idx;
};

struct CaseConfig {
    std::string distribution;
    int rows;
    int sources;
    int local_k;
    int global_k;
};

struct RunCase {
    CaseConfig cfg;
    int thread_topk;
};

enum class FaultVariant {
    kNone,
    kSwapIdxDistPair,
    kPerturbDistance,
    kReplaceWithLoser,
    kDropBest,
    kReverseOrder,
    kPermuteTies,
    kReplaceEqualDistance,
};

void check_cuda(cudaError_t err, const char* expr, const char* file, int line)
{
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s:%d: %s -> %s\n",
                     file, line, expr, cudaGetErrorString(err));
        std::exit(2);
    }
}

#define CHECK_CUDA(call) check_cuda((call), #call, __FILE__, __LINE__)

int parse_positive_env_int(const char* name)
{
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') return 0;
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    return (end != value && parsed > 0 && parsed <= 4096) ? int(parsed) : 0;
}

void configure_openmp_threads()
{
    int threads = parse_positive_env_int("OMP_NUM_THREADS");
    if (threads <= 0) {
        threads = std::max(1u, std::thread::hardware_concurrency());
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        std::printf("[tiered-recall] OMP_NUM_THREADS not set, using %d CPU check threads\n", threads);
    }
}

bool less_pair(const Pair& a, const Pair& b)
{
    if (a.dist != b.dist) return a.dist < b.dist;
    return a.idx < b.idx;
}

void pad_to_k(std::vector<Pair>* vals, int k)
{
    while ((int)vals->size() < k) vals->push_back({FLT_MAX, -1});
}

void sort_each_source(std::vector<int>* idx, std::vector<float>* dist, int rows, int sources, int local_k)
{
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < sources; ++s) {
            const size_t base = ((size_t)r * sources + s) * local_k;
            std::vector<Pair> vals;
            vals.reserve(local_k);
            for (int j = 0; j < local_k; ++j) {
                vals.push_back({(*dist)[base + j], (*idx)[base + j]});
            }
            std::sort(vals.begin(), vals.end(), less_pair);
            for (int j = 0; j < local_k; ++j) {
                (*dist)[base + j] = vals[j].dist;
                (*idx)[base + j] = vals[j].idx;
            }
        }
    }
}

void make_candidate_input(
    const std::string& distribution,
    int rows,
    int sources,
    int local_k,
    int global_k,
    unsigned seed,
    std::vector<int>* idx,
    std::vector<float>* dist)
{
    const int width = sources * local_k;
    idx->assign((size_t)rows * width, -1);
    dist->assign((size_t)rows * width, FLT_MAX);

    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < width; ++j) {
            const int id = r * 1000000 + j;
            (*idx)[(size_t)r * width + j] = id;
            (*dist)[(size_t)r * width + j] =
                1.0f + 0.0001f * float((r * 131 + j * 257 + 11) % 10007);
        }
    }

    if (distribution == "uniform_random") {
        std::mt19937 rng(seed + (unsigned)rows * 131u + (unsigned)width * 17u);
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < width; ++j) {
                // Continuous i.i.d. distances make top-k locations independent
                // of the 4-warp tiered layout used in the probability model.
                (*dist)[(size_t)r * width + j] = uniform(rng);
            }
        }
        return;
    }

    if (distribution == "concentrated_winners") {
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < global_k && j < local_k; ++j) {
                const size_t off = (size_t)r * width + j;
                (*dist)[off] = 0.001f * float(j + 1);
            }
        }
        sort_each_source(idx, dist, rows, sources, local_k);
        return;
    }

    if (distribution == "block_hotspot") {
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < global_k && j < local_k; ++j) {
                const size_t off = (size_t)r * width + j;
                (*dist)[off] = 0.001f * float(j + 1);
            }
            for (int j = global_k; j < std::min(local_k, global_k * 2); ++j) {
                const size_t off = (size_t)r * width + j;
                (*dist)[off] = 0.1f + 0.001f * float(j);
            }
        }
        sort_each_source(idx, dist, rows, sources, local_k);
        return;
    }

    if (distribution == "clustered_by_source") {
        for (int r = 0; r < rows; ++r) {
            for (int s = 0; s < sources; ++s) {
                const float mean = 0.1f * float(s + 1);
                for (int j = 0; j < local_k; ++j) {
                    const size_t off = ((size_t)r * sources + s) * local_k + j;
                    (*dist)[off] = mean + 0.0001f * float((j * 17 + r * 3) % 97);
                }
            }
        }
        sort_each_source(idx, dist, rows, sources, local_k);
        return;
    }

    if (distribution == "adversarial_keep_plus_one") {
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < global_k && j < width; ++j) {
                const size_t off = (size_t)r * width + j;
                (*dist)[off] = 0.001f * float(j + 1);
            }
            if (global_k < width) {
                const size_t off = (size_t)r * width + global_k;
                (*dist)[off] = 0.001f * float(global_k + 1);
            }
        }
        sort_each_source(idx, dist, rows, sources, local_k);
        return;
    }

    if (distribution == "duplicates_and_ties") {
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < width; ++j) {
                const size_t off = (size_t)r * width + j;
                (*dist)[off] = float((j + r) % 8);
            }
        }
        sort_each_source(idx, dist, rows, sources, local_k);
        return;
    }

    std::fprintf(stderr, "unknown distribution: %s\n", distribution.c_str());
    std::exit(2);
}

struct Oracle {
    std::vector<std::vector<int>> topk_ids;
    std::vector<float> kth_dist;
    std::vector<std::vector<float>> id_dist;
};

struct PolicyOracle {
    std::vector<int> idx;
    std::vector<float> dist;
};

Oracle make_oracle(
    const std::vector<int>& idx,
    const std::vector<float>& dist,
    int rows,
    int width,
    int k)
{
    Oracle oracle;
    oracle.topk_ids.resize(rows);
    oracle.kth_dist.assign(rows, FLT_MAX);
    oracle.id_dist.resize(rows);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        std::vector<Pair> vals;
        vals.reserve(width);
        int max_id = -1;
        for (int j = 0; j < width; ++j) {
            const int id = idx[(size_t)r * width + j];
            if (id >= 0) {
                vals.push_back({dist[(size_t)r * width + j], id});
                max_id = std::max(max_id, id - r * 1000000);
            }
        }
        oracle.id_dist[r].assign((size_t)max_id + 1, FLT_MAX);
        for (int j = 0; j < width; ++j) {
            const int id = idx[(size_t)r * width + j];
            if (id >= 0) oracle.id_dist[r][(size_t)(id - r * 1000000)] = dist[(size_t)r * width + j];
        }
        const int take = std::min(k, (int)vals.size());
        if ((int)vals.size() > take) {
            std::partial_sort(vals.begin(), vals.begin() + take, vals.end(), less_pair);
        } else {
            std::sort(vals.begin(), vals.end(), less_pair);
        }
        oracle.topk_ids[r].reserve(take);
        for (int j = 0; j < take; ++j) oracle.topk_ids[r].push_back(vals[j].idx);
        if (take > 0) oracle.kth_dist[r] = vals[take - 1].dist;
        std::sort(oracle.topk_ids[r].begin(), oracle.topk_ids[r].end());
    }
    return oracle;
}

struct RecallResult {
    double recall = 0.0;
    double idx_recall = 0.0;
    int source_mismatch = 0;
    int policy_mismatch = 0;
};

const std::string kRecallCsvPath = "tests/results/tiered_recall/recall.csv";

const std::vector<std::string> kRecallCsvColumns = {
    "trial",
    "distribution",
    "rows",
    "sources",
    "local_k",
    "global_k",
    "thread_topk",
    "backend",
    "variant",
    "latency_ms",
    "qps",
    "recall_at_k",
    "idx_recall_at_k",
    "missing_count",
    "source_mismatch",
    "policy_mismatch_count",
    "policy_match",
    "pass",
    "expected_pass",
    "detected",
};

struct BackendOutput {
    std::vector<int> idx;
    std::vector<float> dist;
    double latency_ms = 0.0;
};

const char* fault_variant_name(FaultVariant variant)
{
    switch (variant) {
        case FaultVariant::kNone:
            return "none";
        case FaultVariant::kSwapIdxDistPair:
            return "swap_idx_dist_pair";
        case FaultVariant::kPerturbDistance:
            return "perturb_distance";
        case FaultVariant::kReplaceWithLoser:
            return "replace_with_loser";
        case FaultVariant::kDropBest:
            return "drop_best";
        case FaultVariant::kReverseOrder:
            return "reverse_order";
        case FaultVariant::kPermuteTies:
            return "permute_ties";
        case FaultVariant::kReplaceEqualDistance:
            return "replace_equal_distance";
    }
    return "unknown";
}

std::vector<FaultVariant> make_fault_variants(const char* mode)
{
    if (std::strcmp(mode, "none") == 0) {
        return {FaultVariant::kNone};
    }
    if (std::strcmp(mode, "suite") == 0) {
        return {
            FaultVariant::kNone,
            FaultVariant::kSwapIdxDistPair,
            FaultVariant::kPerturbDistance,
            FaultVariant::kReplaceWithLoser,
            FaultVariant::kDropBest,
            FaultVariant::kReverseOrder,
            FaultVariant::kPermuteTies,
            FaultVariant::kReplaceEqualDistance,
        };
    }
    std::fprintf(stderr, "unknown fault mode: %s\n", mode);
    std::exit(2);
}

bool variant_should_pass(FaultVariant variant)
{
    return variant == FaultVariant::kNone ||
           variant == FaultVariant::kReverseOrder ||
           variant == FaultVariant::kPermuteTies ||
           variant == FaultVariant::kReplaceEqualDistance;
}

std::vector<Pair> topk_pairs(std::vector<Pair> vals, int k)
{
    vals.erase(
        std::remove_if(vals.begin(), vals.end(), [](const Pair& p) { return p.idx < 0; }),
        vals.end());
    if ((int)vals.size() > k) {
        std::partial_sort(vals.begin(), vals.begin() + k, vals.end(), less_pair);
        vals.resize(k);
    } else {
        std::sort(vals.begin(), vals.end(), less_pair);
    }
    return vals;
}

std::vector<Pair> cpu_policy_row_tiered(
    const std::vector<int>& idx,
    const std::vector<float>& dist,
    int row,
    int width,
    int global_k,
    int thread_topk)
{
    constexpr int warps = 4;
    std::vector<Pair> merge_input;
    merge_input.reserve((size_t)warps * thread_topk);
    const size_t base = (size_t)row * width;
    for (int warp = 0; warp < warps; ++warp) {
        std::vector<Pair> local;
        for (int lane = 0; lane < 32; ++lane) {
            for (int col = warp * 32 + lane; col < width; col += warps * 32) {
                local.push_back({dist[base + col], idx[base + col]});
            }
        }
        const auto kept = topk_pairs(local, thread_topk);
        merge_input.insert(merge_input.end(), kept.begin(), kept.end());
    }
    auto out = topk_pairs(merge_input, global_k);
    pad_to_k(&out, global_k);
    return out;
}

PolicyOracle make_policy_oracle(
    const std::vector<int>& in_idx,
    const std::vector<float>& in_dist,
    const CaseConfig& cfg,
    int thread_topk)
{
    const int width = cfg.sources * cfg.local_k;
    PolicyOracle oracle;
    oracle.idx.assign((size_t)cfg.rows * cfg.global_k, -1);
    oracle.dist.assign((size_t)cfg.rows * cfg.global_k, FLT_MAX);
#pragma omp parallel for schedule(static)
    for (int row = 0; row < cfg.rows; ++row) {
        // tiered_fusion is intended to be a lossless optimization of tiered, so
        // both CUDA backends are checked against the same CPU tiered policy.
        const auto expected = cpu_policy_row_tiered(
            in_idx, in_dist, row, width, cfg.global_k, thread_topk);
        for (int j = 0; j < cfg.global_k; ++j) {
            const size_t off = (size_t)row * cfg.global_k + j;
            oracle.idx[off] = expected[j].idx;
            oracle.dist[off] = expected[j].dist;
        }
    }
    return oracle;
}

void apply_fault_variant(
    FaultVariant variant,
    const CaseConfig& cfg,
    const std::vector<int>& in_idx,
    const std::vector<float>& in_dist,
    std::vector<int>* out_idx,
    std::vector<float>* out_dist)
{
    if (variant == FaultVariant::kNone) {
        return;
    }
    const int width = cfg.sources * cfg.local_k;
#pragma omp parallel for schedule(static)
    for (int row = 0; row < cfg.rows; ++row) {
        const size_t base = (size_t)row * cfg.global_k;
        if (variant == FaultVariant::kSwapIdxDistPair) {
            if (cfg.global_k >= 2) {
                std::swap((*out_idx)[base], (*out_idx)[base + 1]);
            }
            continue;
        }
        if (variant == FaultVariant::kPerturbDistance) {
            if ((*out_idx)[base] >= 0 && (*out_dist)[base] < FLT_MAX) {
                (*out_dist)[base] += 0.01f;
            }
            continue;
        }
        if (variant == FaultVariant::kReplaceWithLoser) {
            const size_t loser = (size_t)row * width + (width - 1);
            (*out_idx)[base] = in_idx[loser];
            (*out_dist)[base] = in_dist[loser];
            continue;
        }
        if (variant == FaultVariant::kDropBest) {
            for (int j = 0; j < cfg.global_k; ++j) {
                const size_t off = base + j;
                if ((*out_idx)[off] >= 0 && (*out_dist)[off] < FLT_MAX) {
                    (*out_idx)[off] = -1;
                    (*out_dist)[off] = FLT_MAX;
                    break;
                }
            }
            continue;
        }
        if (variant == FaultVariant::kReverseOrder) {
            std::reverse(out_idx->begin() + base, out_idx->begin() + base + cfg.global_k);
            std::reverse(out_dist->begin() + base, out_dist->begin() + base + cfg.global_k);
            continue;
        }
        if (variant == FaultVariant::kPermuteTies) {
            bool changed = false;
            for (int i = 0; i < cfg.global_k && !changed; ++i) {
                for (int j = i + 1; j < cfg.global_k; ++j) {
                    const size_t a = base + i;
                    const size_t b = base + j;
                    if ((*out_idx)[a] >= 0 &&
                        (*out_idx)[b] >= 0 &&
                        std::fabs((*out_dist)[a] - (*out_dist)[b]) <= 1e-5f) {
                        std::swap((*out_idx)[a], (*out_idx)[b]);
                        std::swap((*out_dist)[a], (*out_dist)[b]);
                        changed = true;
                        break;
                    }
                }
            }
            continue;
        }
        if (variant == FaultVariant::kReplaceEqualDistance) {
            bool changed = false;
            for (int i = 0; i < cfg.global_k && !changed; ++i) {
                const size_t out_off = base + i;
                if ((*out_idx)[out_off] < 0 || (*out_dist)[out_off] == FLT_MAX) continue;
                for (int col = 0; col < width; ++col) {
                    const size_t in_off = (size_t)row * width + col;
                    if (in_idx[in_off] != (*out_idx)[out_off] &&
                        std::fabs(in_dist[in_off] - (*out_dist)[out_off]) <= 1e-5f) {
                        (*out_idx)[out_off] = in_idx[in_off];
                        (*out_dist)[out_off] = in_dist[in_off];
                        changed = true;
                        break;
                    }
                }
            }
            continue;
        }
    }
}

BackendOutput run_backend_raw(
    const CaseConfig& cfg,
    insituann::coarse::TopKReducerBackend backend,
    int thread_topk,
    const std::vector<int>& h_idx,
    const std::vector<float>& h_dist)
{
    const int width = cfg.sources * cfg.local_k;
    int* d_idx = nullptr;
    float* d_dist = nullptr;
    int* d_out_idx = nullptr;
    float* d_out_dist = nullptr;
    void* d_workspace = nullptr;
    std::vector<int> h_out_idx((size_t)cfg.rows * cfg.global_k, -1);
    std::vector<float> h_out_dist((size_t)cfg.rows * cfg.global_k, FLT_MAX);

    CHECK_CUDA(cudaMalloc(&d_idx, h_idx.size() * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_dist, h_dist.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_idx, h_out_idx.size() * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_out_dist, h_out_dist.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dist, h_dist.data(), h_dist.size() * sizeof(float), cudaMemcpyHostToDevice));

    insituann::coarse::CandidateTopKArgs args;
    args.candidate_idx = d_idx;
    args.candidate_dist = d_dist;
    args.n_rows = cfg.rows;
    args.n_sources = cfg.sources;
    args.local_k = cfg.local_k;
    args.global_k = cfg.global_k;
    args.thread_topk = thread_topk;
    args.out_idx = d_out_idx;
    args.out_dist = d_out_dist;
    args.stream = 0;

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    const size_t workspace_bytes = insituann::coarse::candidate_topk_workspace_bytes(args, backend);
    if (workspace_bytes > 0) {
        CHECK_CUDA(cudaMalloc(&d_workspace, workspace_bytes));
        args.workspace = d_workspace;
        args.workspace_bytes = workspace_bytes;
    }

    CHECK_CUDA(insituann::coarse::candidate_topk_reduce(args, backend));
    CHECK_CUDA(cudaDeviceSynchronize());
    constexpr int repeats = 20;
    CHECK_CUDA(cudaEventRecord(start, 0));
    for (int i = 0; i < repeats; ++i) {
        CHECK_CUDA(insituann::coarse::candidate_topk_reduce(args, backend));
    }
    CHECK_CUDA(cudaEventRecord(stop, 0));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));
    CHECK_CUDA(cudaMemcpy(h_out_idx.data(), d_out_idx, h_out_idx.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out_dist.data(), d_out_dist, h_out_dist.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    if (d_workspace) CHECK_CUDA(cudaFree(d_workspace));
    CHECK_CUDA(cudaFree(d_idx));
    CHECK_CUDA(cudaFree(d_dist));
    CHECK_CUDA(cudaFree(d_out_idx));
    CHECK_CUDA(cudaFree(d_out_dist));
    (void)width;

    BackendOutput output;
    output.idx = std::move(h_out_idx);
    output.dist = std::move(h_out_dist);
    output.latency_ms = double(total_ms) / double(repeats);
    return output;
}

RecallResult evaluate_output(
    const CaseConfig& cfg,
    const Oracle& oracle,
    const PolicyOracle& policy_oracle,
    const BackendOutput& output)
{
    constexpr float eps = 1e-5f;
    int hits = 0;
    int idx_hits = 0;
    int source_mismatch = 0;
    int policy_mismatch = 0;
#pragma omp parallel for reduction(+:hits,idx_hits,source_mismatch,policy_mismatch) schedule(static)
    for (int r = 0; r < cfg.rows; ++r) {
        std::vector<int> got_ids;
        got_ids.reserve(cfg.global_k);
        std::vector<Pair> got_pairs;
        got_pairs.reserve(cfg.global_k);
        for (int j = 0; j < cfg.global_k; ++j) {
            const size_t off = (size_t)r * cfg.global_k + j;
            const int id = output.idx[off];
            const float out_dist = output.dist[off];
            got_pairs.push_back({out_dist, id});
            if (id >= 0) got_ids.push_back(id);
            if (id < 0 && out_dist == FLT_MAX) {
                continue;
            }
            const int local_id = id - r * 1000000;
            if (id < 0 || local_id < 0 || local_id >= (int)oracle.id_dist[r].size()) {
                source_mismatch++;
                continue;
            }
            const float actual_dist = oracle.id_dist[r][(size_t)local_id];
            if (std::fabs(actual_dist - out_dist) > eps) {
                source_mismatch++;
                continue;
            }
            if (actual_dist <= oracle.kth_dist[r] + eps) {
                hits++;
            }
        }

        std::sort(got_ids.begin(), got_ids.end());
        std::vector<int> inter;
        std::set_intersection(
            got_ids.begin(), got_ids.end(),
            oracle.topk_ids[r].begin(), oracle.topk_ids[r].end(),
            std::back_inserter(inter));
        idx_hits += (int)inter.size();

        std::sort(got_pairs.begin(), got_pairs.end(), less_pair);
        pad_to_k(&got_pairs, cfg.global_k);
        for (int j = 0; j < cfg.global_k; ++j) {
            const size_t off = (size_t)r * cfg.global_k + j;
            if (std::fabs(policy_oracle.dist[off] - got_pairs[j].dist) > eps) {
                policy_mismatch++;
            }
        }
    }

    RecallResult result;
    result.recall = double(hits) / double(cfg.rows * cfg.global_k);
    result.idx_recall = double(idx_hits) / double(cfg.rows * cfg.global_k);
    result.source_mismatch = source_mismatch;
    result.policy_mismatch = policy_mismatch;
    return result;
}

void ensure_output_dir()
{
    std::system("mkdir -p tests/results/tiered_recall");
}

std::vector<CaseConfig> make_cases(const char* scale)
{
    std::vector<CaseConfig> cases = {
        {"uniform_random", 64, 256, 8, 8},
        {"concentrated_winners", 64, 256, 16, 8},
        {"block_hotspot", 64, 256, 16, 8},
        {"clustered_by_source", 64, 256, 8, 8},
        {"adversarial_keep_plus_one", 64, 256, 8, 8},
        {"duplicates_and_ties", 64, 256, 8, 8},
    };
    if (std::strcmp(scale, "basic") == 0) {
        return cases;
    }
    if (std::strcmp(scale, "prob_k20") == 0) {
        return {
            {"uniform_random", 1024, 1024, 32, 20},
        };
    }
    if (std::strcmp(scale, "expanded") != 0) {
        std::fprintf(stderr, "unknown scale: %s\n", scale);
        std::exit(2);
    }

    const std::vector<CaseConfig> expanded = {
        {"uniform_random", 1, 33, 7, 4},
        {"uniform_random", 7, 127, 8, 8},
        {"uniform_random", 257, 511, 16, 16},
        {"uniform_random", 1024, 1024, 16, 32},
        {"uniform_random", 128, 1024, 32, 64},

        {"concentrated_winners", 1, 33, 16, 8},
        {"concentrated_winners", 257, 511, 32, 16},
        {"concentrated_winners", 1024, 1024, 64, 32},
        {"concentrated_winners", 128, 2048, 64, 64},

        {"block_hotspot", 7, 127, 16, 8},
        {"block_hotspot", 257, 511, 32, 16},
        {"block_hotspot", 1024, 1024, 64, 32},
        {"block_hotspot", 128, 2048, 64, 64},

        {"clustered_by_source", 7, 127, 8, 8},
        {"clustered_by_source", 257, 511, 16, 16},
        {"clustered_by_source", 1024, 1024, 32, 32},
        {"clustered_by_source", 128, 2048, 64, 64},

        {"adversarial_keep_plus_one", 7, 127, 8, 8},
        {"adversarial_keep_plus_one", 257, 511, 16, 16},
        {"adversarial_keep_plus_one", 1024, 1024, 32, 32},
        {"adversarial_keep_plus_one", 128, 2048, 64, 64},

        {"duplicates_and_ties", 7, 127, 8, 8},
        {"duplicates_and_ties", 257, 511, 16, 16},
        {"duplicates_and_ties", 1024, 1024, 32, 32},
    };
    cases.insert(cases.end(), expanded.begin(), expanded.end());
    return cases;
}

CaseConfig parse_single_case(int argc, char** argv)
{
    if (argc < 9) {
        std::fprintf(
            stderr,
            "usage: test_tiered_recall single <distribution> <rows> <sources> <local_k> <global_k> [thread_topk] [warpsort|cub_block|tiered|tiered_fusion|compare|all] [none|suite] [trials] [seed]\n");
        std::exit(2);
    }
    CaseConfig cfg{};
    cfg.distribution = argv[2];
    cfg.rows = std::atoi(argv[3]);
    cfg.sources = std::atoi(argv[4]);
    cfg.local_k = std::atoi(argv[5]);
    cfg.global_k = std::atoi(argv[6]);
    if (cfg.rows <= 0 || cfg.sources <= 0 || cfg.local_k <= 0 || cfg.global_k <= 0) {
        std::fprintf(stderr, "single-case args must be positive\n");
        std::exit(2);
    }
    return cfg;
}

std::vector<std::string> split_csv_line(const std::string& line)
{
    std::vector<std::string> fields;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) fields.push_back(item);
    return fields;
}

std::string case_group_key(const RunCase& rc)
{
    std::ostringstream out;
    out << rc.cfg.distribution << ':'
        << rc.cfg.rows << ':'
        << rc.cfg.sources << ':'
        << rc.cfg.local_k << ':'
        << rc.cfg.global_k;
    return out.str();
}

bool less_run_case(const RunCase& a, const RunCase& b)
{
    if (a.cfg.distribution != b.cfg.distribution) return a.cfg.distribution < b.cfg.distribution;
    if (a.cfg.rows != b.cfg.rows) return a.cfg.rows < b.cfg.rows;
    if (a.cfg.sources != b.cfg.sources) return a.cfg.sources < b.cfg.sources;
    if (a.cfg.local_k != b.cfg.local_k) return a.cfg.local_k < b.cfg.local_k;
    if (a.cfg.global_k != b.cfg.global_k) return a.cfg.global_k < b.cfg.global_k;
    return a.thread_topk < b.thread_topk;
}

bool valid_batch_case(const RunCase& rc, std::string* reason)
{
    const int width = rc.cfg.sources * rc.cfg.local_k;
    if (rc.cfg.rows <= 0 || rc.cfg.sources <= 0 || rc.cfg.local_k <= 0 ||
        rc.cfg.global_k <= 0 || rc.thread_topk <= 0) {
        *reason = "non-positive parameter";
        return false;
    }
    if (rc.cfg.rows >= 2147) {
        *reason = "row id range exceeds int index encoding";
        return false;
    }
    if (rc.cfg.local_k > rc.cfg.global_k) {
        *reason = "local_k > global_k";
        return false;
    }
    if (rc.cfg.global_k > width || rc.cfg.global_k > 512) {
        *reason = "global_k exceeds candidate width or tiered capacity";
        return false;
    }
    if (rc.thread_topk > rc.cfg.local_k) {
        *reason = "thread_topk > local_k";
        return false;
    }
    if (rc.cfg.global_k > 4 * rc.thread_topk) {
        *reason = "global_k > 4 * thread_topk";
        return false;
    }
    return true;
}

bool skip_slow_backend_case(
    insituann::coarse::TopKReducerBackend backend,
    const CaseConfig& cfg)
{
    const long long width = (long long)cfg.sources * (long long)cfg.local_k;
    const long long items = (long long)cfg.rows * width;
    if (backend == insituann::coarse::TopKReducerBackend::kWarpSort) {
        return cfg.global_k >= 128 || width >= 131072 || items >= 134217728LL;
    }
    if (backend == insituann::coarse::TopKReducerBackend::kCubBlock) {
        return items >= 1073741824LL;
    }
    return false;
}

std::vector<RunCase> parse_batch_cases(const char* path)
{
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot open batch case CSV: %s\n", path);
        std::exit(2);
    }

    std::vector<RunCase> cases;
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const auto fields = split_csv_line(line);
        if (first) {
            first = false;
            if (!fields.empty() && fields[0] == "distribution") continue;
        }
        if (fields.size() != 6) {
            std::fprintf(stderr, "bad batch case row, expected 6 fields: %s\n", line.c_str());
            std::exit(2);
        }
        RunCase rc;
        rc.cfg.distribution = fields[0];
        rc.cfg.rows = std::atoi(fields[1].c_str());
        rc.cfg.sources = std::atoi(fields[2].c_str());
        rc.cfg.local_k = std::atoi(fields[3].c_str());
        rc.cfg.global_k = std::atoi(fields[4].c_str());
        rc.thread_topk = std::atoi(fields[5].c_str());
        std::string reason;
        if (!valid_batch_case(rc, &reason)) {
            continue;
        }
        cases.push_back(std::move(rc));
    }
    if (cases.empty()) {
        std::fprintf(stderr, "empty batch case CSV: %s\n", path);
        std::exit(2);
    }
    std::sort(cases.begin(), cases.end(), less_run_case);
    return cases;
}

std::vector<RunCase> attach_thread_topk(const std::vector<CaseConfig>& cases, int thread_topk)
{
    std::vector<RunCase> run_cases;
    run_cases.reserve(cases.size());
    for (const auto& cfg : cases) run_cases.push_back({cfg, thread_topk});
    return run_cases;
}

std::vector<insituann::coarse::TopKReducerBackend> make_backends(const char* mode)
{
    if (std::strcmp(mode, "warpsort") == 0) {
        return {insituann::coarse::TopKReducerBackend::kWarpSort};
    }
    if (std::strcmp(mode, "cub") == 0 || std::strcmp(mode, "cub_block") == 0) {
        return {insituann::coarse::TopKReducerBackend::kCubBlock};
    }
    if (std::strcmp(mode, "tiered") == 0) {
        return {insituann::coarse::TopKReducerBackend::kTiered};
    }
    if (std::strcmp(mode, "tiered_fusion") == 0) {
        return {insituann::coarse::TopKReducerBackend::kTieredFusion};
    }
    if (std::strcmp(mode, "compare") == 0) {
        return {
            insituann::coarse::TopKReducerBackend::kWarpSort,
            insituann::coarse::TopKReducerBackend::kTiered,
            insituann::coarse::TopKReducerBackend::kCubBlock,
        };
    }
    if (std::strcmp(mode, "all") == 0) {
        return {
            insituann::coarse::TopKReducerBackend::kTiered,
            insituann::coarse::TopKReducerBackend::kTieredFusion,
        };
    }
    std::fprintf(stderr, "unknown backend mode: %s\n", mode);
    std::exit(2);
}

}  // namespace

int main(int argc, char** argv)
{
    configure_openmp_threads();
    bool single_case = argc >= 2 && std::strcmp(argv[1], "single") == 0;
    bool batch_case = argc >= 2 && std::strcmp(argv[1], "batch") == 0;
    int thread_topk = 8;
    const char* backend_mode = "all";
    const char* scale = "basic";
    const char* fault_mode = "none";
    int trials = 1;
    unsigned base_seed = 0x715517u;
    std::vector<RunCase> run_cases;

    if (batch_case) {
        if (argc < 3) {
            std::fprintf(stderr, "usage: test_tiered_recall batch <case_csv> [warpsort|cub_block|tiered|tiered_fusion|compare|all] [none|suite] [trials] [seed]\n");
            return 2;
        }
        run_cases = parse_batch_cases(argv[2]);
        backend_mode = argc >= 4 ? argv[3] : "tiered";
        fault_mode = argc >= 5 ? argv[4] : "none";
        trials = argc >= 6 ? std::atoi(argv[5]) : 1;
        base_seed = argc >= 7 ? (unsigned)std::strtoul(argv[6], nullptr, 10) : 0x715517u;
    } else if (single_case) {
        const CaseConfig cfg = parse_single_case(argc, argv);
        thread_topk = argc >= 8 ? std::atoi(argv[7]) : 8;
        backend_mode = argc >= 9 ? argv[8] : "tiered";
        fault_mode = argc >= 10 ? argv[9] : "none";
        trials = argc >= 11 ? std::atoi(argv[10]) : 1;
        base_seed = argc >= 12 ? (unsigned)std::strtoul(argv[11], nullptr, 10) : 0x715517u;
        run_cases.push_back({cfg, thread_topk});
    } else {
        thread_topk = argc >= 2 ? std::atoi(argv[1]) : 8;
        backend_mode = argc >= 3 ? argv[2] : "all";
        scale = argc >= 4 ? argv[3] : "basic";
        fault_mode = argc >= 5 ? argv[4] : "none";
        trials = argc >= 6 ? std::atoi(argv[5]) : 1;
        base_seed = argc >= 7 ? (unsigned)std::strtoul(argv[6], nullptr, 10) : 0x715517u;
        run_cases = attach_thread_topk(make_cases(scale), thread_topk);
    }
    if (run_cases.empty()) {
        std::fprintf(stderr, "no cases to run\n");
        return 2;
    }
    if (!batch_case && thread_topk <= 0) {
        std::fprintf(stderr, "usage: test_tiered_recall [thread_topk] [warpsort|cub_block|tiered|tiered_fusion|compare|all] [basic|expanded|prob_k20] [none|suite] [trials] [seed]\n");
        std::fprintf(stderr, "   or: test_tiered_recall single <distribution> <rows> <sources> <local_k> <global_k> [thread_topk] [warpsort|cub_block|tiered|tiered_fusion|compare|all] [none|suite] [trials] [seed]\n");
        std::fprintf(stderr, "   or: test_tiered_recall batch <case_csv> [warpsort|cub_block|tiered|tiered_fusion|compare|all] [none|suite] [trials] [seed]\n");
        return 2;
    }
    if (trials <= 0) {
        std::fprintf(stderr, "trials must be positive\n");
        return 2;
    }

    ensure_output_dir();
    if (!insituann::SearchBenchmark::resetCsv(kRecallCsvPath)) {
        return 2;
    }

    const std::vector<insituann::coarse::TopKReducerBackend> backends = make_backends(backend_mode);
    const std::vector<FaultVariant> variants = make_fault_variants(fault_mode);
    const bool stop_after_full_recall =
        batch_case && backends.size() == 1 &&
        backends[0] == insituann::coarse::TopKReducerBackend::kTiered &&
        variants.size() == 1 && variants[0] == FaultVariant::kNone;

    bool all_pass = true;
    for (int trial = 0; trial < trials; ++trial) {
        std::unordered_set<std::string> full_recall_groups;
        const unsigned trial_seed = base_seed + 0x9e3779b9u * (unsigned)trial;
        for (const auto& run_case : run_cases) {
            const auto& cfg = run_case.cfg;
            const int case_thread_topk = run_case.thread_topk;
            const std::string group_key = case_group_key(run_case);
            if (stop_after_full_recall && full_recall_groups.count(group_key) != 0) {
                continue;
            }
            std::vector<int> h_idx;
            std::vector<float> h_dist;
            make_candidate_input(
                cfg.distribution.c_str(),
                cfg.rows,
                cfg.sources,
                cfg.local_k,
                cfg.global_k,
                trial_seed,
                &h_idx,
                &h_dist);
            const auto oracle = make_oracle(h_idx, h_dist, cfg.rows, cfg.sources * cfg.local_k, cfg.global_k);
            const auto policy_oracle = make_policy_oracle(h_idx, h_dist, cfg, case_thread_topk);

            for (const auto backend : backends) {
                if (skip_slow_backend_case(backend, cfg)) {
                    continue;
                }
                const BackendOutput raw = run_backend_raw(cfg, backend, case_thread_topk, h_idx, h_dist);
                const char* backend_name = insituann::coarse::topk_reducer_backend_name(backend);
                for (const auto variant : variants) {
                    BackendOutput output = raw;
                    apply_fault_variant(variant, cfg, h_idx, h_dist, &output.idx, &output.dist);
                    const RecallResult recall = evaluate_output(cfg, oracle, policy_oracle, output);
                    const int missing = (int)std::llround((1.0 - recall.recall) * double(cfg.rows * cfg.global_k));
                    const bool policy_match = recall.policy_mismatch == 0;
                    const bool pass = policy_match && recall.source_mismatch == 0;
                    const bool expected_pass = variant_should_pass(variant);
                    const bool detected = expected_pass ? pass : !pass;
                    all_pass &= detected;
                    std::unordered_map<std::string, std::string> string_fields = {
                        {"distribution", cfg.distribution},
                        {"backend", backend_name},
                        {"variant", fault_variant_name(variant)},
                    };
                    std::unordered_map<std::string, double> numeric_fields = {
                        {"trial", double(trial)},
                        {"rows", double(cfg.rows)},
                        {"sources", double(cfg.sources)},
                        {"local_k", double(cfg.local_k)},
                        {"global_k", double(cfg.global_k)},
                        {"thread_topk", double(case_thread_topk)},
                        {"latency_ms", raw.latency_ms},
                        {"qps", raw.latency_ms > 0.0 ? (double(cfg.rows) * 1000.0 / raw.latency_ms) : 0.0},
                        {"recall_at_k", recall.recall},
                        {"idx_recall_at_k", recall.idx_recall},
                        {"missing_count", double(missing)},
                        {"source_mismatch", double(recall.source_mismatch)},
                        {"policy_mismatch_count", double(recall.policy_mismatch)},
                        {"policy_match", policy_match ? 1.0 : 0.0},
                        {"pass", pass ? 1.0 : 0.0},
                        {"expected_pass", expected_pass ? 1.0 : 0.0},
                        {"detected", detected ? 1.0 : 0.0},
                    };
                    if (!insituann::SearchBenchmark::appendCsvRow(
                            kRecallCsvPath, kRecallCsvColumns, numeric_fields, string_fields)) {
                        return 2;
                    }
                    std::printf("[tiered-recall] trial=%d dist=%s backend=%s variant=%s thread_topk=%d recall=%.6f idx_recall=%.6f missing=%d source_mismatch=%d policy_mismatch=%d pass=%d detected=%d\n",
                                trial, cfg.distribution.c_str(), backend_name, fault_variant_name(variant), case_thread_topk,
                                recall.recall, recall.idx_recall, missing,
                                recall.source_mismatch, recall.policy_mismatch,
                                pass ? 1 : 0, detected ? 1 : 0);
                    if (stop_after_full_recall && recall.recall >= 1.0 - 1e-12) {
                        full_recall_groups.insert(group_key);
                    }
                }
            }
        }
    }

    std::printf("CSV exported: %s\n", kRecallCsvPath.c_str());
    return all_pass ? 0 : 1;
}
