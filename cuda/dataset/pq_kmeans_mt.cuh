#ifndef INSITUANN_CUDA_DATASET_PQ_KMEANS_MT_CUH
#define INSITUANN_CUDA_DATASET_PQ_KMEANS_MT_CUH

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace insituann {
namespace dataset {

/*
 * 多线程子空间 KMeans：
 * - 并行 assignment + 同步做局部 sum/count 累积
 * - 归约后更新 centroids
 */
inline void pq_kmeans_subspace_mt(
    const float* data,          // [n, sub_dim]
    int n,
    int sub_dim,
    int n_codes,
    int max_iter,
    unsigned seed,
    int num_threads,
    float* centroids_out)       // [n_codes, sub_dim]
{
    if (!data || !centroids_out || n <= 0 || sub_dim <= 0 || n_codes <= 0) {
        throw std::invalid_argument("pq_kmeans_subspace_mt: invalid input");
    }
    if (num_threads <= 0) {
        num_threads = std::max(1, (int)std::thread::hardware_concurrency());
    }

    std::vector<float> centroids((size_t)n_codes * (size_t)sub_dim);
    std::vector<int> assign((size_t)n, 0);

    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(0, n - 1);
    for (int k = 0; k < n_codes; ++k) {
        const int idx = dist(gen);
        std::copy_n(
            data + (size_t)idx * (size_t)sub_dim,
            sub_dim,
            centroids.data() + (size_t)k * (size_t)sub_dim);
    }

    struct ThreadAccum {
        std::vector<float> sums;
        std::vector<int> counts;
    };
    std::vector<ThreadAccum> acc((size_t)num_threads);
    for (int t = 0; t < num_threads; ++t) {
        acc[(size_t)t].sums.resize((size_t)n_codes * (size_t)sub_dim, 0.0f);
        acc[(size_t)t].counts.resize((size_t)n_codes, 0);
    }

    for (int it = 0; it < max_iter; ++it) {
        for (int t = 0; t < num_threads; ++t) {
            std::fill(acc[(size_t)t].sums.begin(), acc[(size_t)t].sums.end(), 0.0f);
            std::fill(acc[(size_t)t].counts.begin(), acc[(size_t)t].counts.end(), 0);
        }

        std::vector<std::thread> workers;
        workers.reserve((size_t)num_threads);
        for (int t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                const int begin = (int)((int64_t)n * t / num_threads);
                const int end = (int)((int64_t)n * (t + 1) / num_threads);
                auto& sums = acc[(size_t)t].sums;
                auto& counts = acc[(size_t)t].counts;
                for (int i = begin; i < end; ++i) {
                    const float* v = data + (size_t)i * (size_t)sub_dim;
                    int best = 0;
                    float best_sq = 0.0f;
                    const float* c0 = centroids.data();
                    for (int d = 0; d < sub_dim; ++d) {
                        const float x = v[d] - c0[d];
                        best_sq += x * x;
                    }
                    for (int k = 1; k < n_codes; ++k) {
                        const float* ck = centroids.data() + (size_t)k * (size_t)sub_dim;
                        float sq = 0.0f;
                        for (int d = 0; d < sub_dim; ++d) {
                            const float x = v[d] - ck[d];
                            sq += x * x;
                        }
                        if (sq < best_sq) {
                            best_sq = sq;
                            best = k;
                        }
                    }
                    assign[(size_t)i] = best;
                    counts[(size_t)best] += 1;
                    float* dst = sums.data() + (size_t)best * (size_t)sub_dim;
                    for (int d = 0; d < sub_dim; ++d) {
                        dst[d] += v[d];
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        std::vector<float> sums_total((size_t)n_codes * (size_t)sub_dim, 0.0f);
        std::vector<int> count_total((size_t)n_codes, 0);
        for (int t = 0; t < num_threads; ++t) {
            const auto& sums = acc[(size_t)t].sums;
            const auto& cnt = acc[(size_t)t].counts;
            for (int k = 0; k < n_codes; ++k) {
                count_total[(size_t)k] += cnt[(size_t)k];
                float* dst = sums_total.data() + (size_t)k * (size_t)sub_dim;
                const float* src = sums.data() + (size_t)k * (size_t)sub_dim;
                for (int d = 0; d < sub_dim; ++d) {
                    dst[d] += src[d];
                }
            }
        }

        for (int k = 0; k < n_codes; ++k) {
            const int c = count_total[(size_t)k];
            float* dst = centroids.data() + (size_t)k * (size_t)sub_dim;
            if (c > 0) {
                const float inv = 1.0f / (float)c;
                const float* src = sums_total.data() + (size_t)k * (size_t)sub_dim;
                for (int d = 0; d < sub_dim; ++d) {
                    dst[d] = src[d] * inv;
                }
            }
        }
    }

    std::copy(centroids.begin(), centroids.end(), centroids_out);
}

}  // namespace dataset
}  // namespace insituann

#endif
