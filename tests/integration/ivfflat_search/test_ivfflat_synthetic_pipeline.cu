#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <sstream>
#include <vector>

#include "common/test_context.cuh"
#include "common/test_utils.cuh"
#include "common/params_macros.cuh"
#include "cuda/dataset/dataset.cuh"
#include "cuda/search/ivfflat/ivfflat_search.cuh"

namespace {

void fill_clustered_data(std::vector<float>& data, int n_vectors, int dim, int n_clusters) {
    for (int i = 0; i < n_vectors; ++i) {
        const int cluster = i % n_clusters;
        for (int d = 0; d < dim; ++d) {
            const float center = static_cast<float>(cluster * 8 + d);
            const float offset = static_cast<float>((i / n_clusters) % 7) * 0.01f;
            data[static_cast<size_t>(i) * dim + d] = center + offset;
        }
    }
}

void fill_queries_from_data(std::vector<float>& queries,
                            const std::vector<float>& data,
                            int n_query,
                            int dim,
                            int n_clusters) {
    for (int q = 0; q < n_query; ++q) {
        const int source = q % n_clusters;
        for (int d = 0; d < dim; ++d) {
            queries[static_cast<size_t>(q) * dim + d] =
                data[static_cast<size_t>(source) * dim + d];
        }
    }
}

bool has_duplicate_topk(const std::vector<idx_t>& topk, int n_query, int k) {
    for (int q = 0; q < n_query; ++q) {
        std::set<idx_t> seen;
        for (int i = 0; i < k; ++i) {
            if (!seen.insert(topk[static_cast<size_t>(q) * k + i]).second) {
                return true;
            }
        }
    }
    return false;
}

double benchmark_field(const IVFSearchBenchmarkResult& result, const char* key) {
    auto it = result.numeric_fields.find(key);
    return it == result.numeric_fields.end() ? 0.0 : it->second;
}

struct SyntheticPipelineCase {
    int n_vectors;
    int dim;
    int n_clusters;
    int n_query;
    int n_probes;
    int topk;
    int batch_size;
    int kmeans_iters;
};

std::string case_name(const SyntheticPipelineCase& cfg) {
    std::ostringstream os;
    os << "synthetic_n" << cfg.n_vectors
       << "_d" << cfg.dim
       << "_c" << cfg.n_clusters
       << "_q" << cfg.n_query
       << "_p" << cfg.n_probes
       << "_b" << cfg.batch_size;
    return os.str();
}

void run_pipeline_case(insituann::test::TestContext& ctx, const SyntheticPipelineCase& cfg) {
    int device_count = 0;
    cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count <= 0) {
        ctx.skip(std::string("CUDA device unavailable: ") + cudaGetErrorString(device_status));
        return;
    }
    cudaSetDevice(0);

    const int n_vectors = cfg.n_vectors;
    const int dim = cfg.dim;
    const int n_clusters = cfg.n_clusters;
    const int n_query = cfg.n_query;
    const int n_probes = cfg.n_probes;
    const int topk = cfg.topk;
    const int batch_size = cfg.batch_size;

    ctx.check(n_vectors > n_clusters, "n_vectors should exceed n_clusters");
    ctx.check(n_query > 0, "n_query should be positive");
    ctx.check(n_probes > 0 && n_probes <= n_clusters, "n_probes should be within cluster count");
    ctx.check(topk > 0 && topk <= n_vectors, "topk should be within vector count");
    ctx.check(batch_size > 0 && batch_size <= n_query, "batch_size should be within query count");

    std::vector<float> data(static_cast<size_t>(n_vectors) * dim);
    std::vector<float> queries(static_cast<size_t>(n_query) * dim);
    fill_clustered_data(data, n_vectors, dim, n_clusters);
    fill_queries_from_data(queries, data, n_query, dim, n_clusters);

    ClusterDataset dataset;
    float kmeans_objective = 0.0f;
    dataset.init_with_kmeans(
        n_vectors,
        dim,
        n_clusters,
        &kmeans_objective,
        data.data(),
        cfg.kmeans_iters,
        false,
        L2_DISTANCE,
        1234,
        1024,
        0,
        insituann::ownership::BufferOwner::Borrowed);

    std::vector<idx_t> topk_index(static_cast<size_t>(n_query) * topk, -1);
    std::vector<float> topk_dist(static_cast<size_t>(n_query) * topk, 0.0f);
    std::vector<int> coarse_ids(static_cast<size_t>(n_query) * n_probes, -1);
    IVFSearchBenchmarkResult benchmark{};

    ivfflat_search(
        queries.data(),
        dataset.cluster_info.counts,
        dataset.reordered_data,
        dataset.centroids,
        dataset.reordered_indices,
        n_query,
        dim,
        n_clusters,
        n_vectors,
        n_probes,
        topk,
        static_cast<int>(L2_DISTANCE),
        batch_size,
        false,
        topk_index.data(),
        topk_dist.data(),
        coarse_ids.data(),
        "DEEP_SMALL",
        dataset.vector_l2_norm,
        nullptr,
        nullptr,
        IVF_SEARCH_BENCHMARK_TIME_ONLY,
        &benchmark,
        "fp32_scalar_cluster_dynamic");

    ctx.check(!has_duplicate_topk(topk_index, n_query, topk),
              "pipeline should not return duplicate top-k ids per query");
    ctx.check(benchmark.total_time_ms > 0.0, "benchmark total_time_ms should be positive");
    ctx.check(benchmark.avg_batch_time_ms > 0.0, "benchmark avg_batch_time_ms should be positive");
    ctx.check(benchmark.cpu_fine_ms >= 0.0, "cpu_fine_ms should be recorded");
    ctx.check(benchmark_field(benchmark, "cpu_fine_candidate_vectors") > 0.0,
              "cpu_fine_candidate_vectors should be recorded");
    ctx.check(benchmark_field(benchmark, "cpu_fine_avg_candidates_per_query") > 0.0,
              "cpu_fine_avg_candidates_per_query should be recorded");

    ctx.add_metric("n_vectors", n_vectors);
    ctx.add_metric("dim", dim);
    ctx.add_metric("n_query", n_query);
    ctx.add_metric("n_clusters", n_clusters);
    ctx.add_metric("n_probes", n_probes);
    ctx.add_metric("batch_size", batch_size);
    ctx.add_metric("topk", topk);
    ctx.add_metric("kmeans_iters", cfg.kmeans_iters);
    ctx.add_metric("avg_batch_time_ms", benchmark.avg_batch_time_ms);
    ctx.add_metric("cpu_fine_candidate_vectors",
                   benchmark_field(benchmark, "cpu_fine_candidate_vectors"));

    dataset.release();
}

}  // namespace

int main() {
    insituann::test::TestContext ctx("ivfflat_synthetic_pipeline", insituann::test::TestKind::Integration);

    PARAM(n_vectors, (512, 2048),
          dim, (16, 64),
          batch_size, (4, 16),
          n_probes, (2, 8)) {
        SyntheticPipelineCase cfg{};
        cfg.n_vectors = n_vectors;
        cfg.dim = dim;
        cfg.n_clusters = std::max(8, n_vectors / 16);
        cfg.n_query = std::max(batch_size, 16);
        cfg.n_probes = std::min(n_probes, cfg.n_clusters);
        cfg.topk = 5;
        cfg.batch_size = std::min(batch_size, cfg.n_query);
        cfg.kmeans_iters = 3;

        ctx.run_case(case_name(cfg), [&] { run_pipeline_case(ctx, cfg); });
    }

    return ctx.exit_code();
}
