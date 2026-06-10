/**
 * CPU精筛内存带宽利用率测试
 *
 * 测试目标：
 * 1. 测量系统理论内存带宽
 * 2. 测量CPU精筛实际内存带宽
 * 3. 计算带宽利用率
 *
 * 使用方法：
 *   ./test_cpu_fine_search_bandwidth [n_queries] [n_dim] [n_probes] [k]
 */

#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <thread>
#include <atomic>
#include <immintrin.h>
#include <cfloat>

// 内存带宽测试工具
namespace memory_bandwidth {

/**
 * 使用STREAM-like方法测量内存带宽
 * 测试四种操作：Copy, Scale, Add, Triad
 */
class StreamBenchmark {
public:
    struct Result {
        double copy_bw;      // GB/s
        double scale_bw;     // GB/s
        double add_bw;       // GB/s
        double triad_bw;     // GB/s
        double max_bw;       // 最大带宽 GB/s
    };

    static Result run(size_t array_size = 100000000, int ntimes = 10) {
        // 分配对齐内存
        size_t bytes = array_size * sizeof(double);
        double* a = (double*)aligned_alloc(64, bytes);
        double* b = (double*)aligned_alloc(64, bytes);
        double* c = (double*)aligned_alloc(64, bytes);

        // 初始化
        for (size_t i = 0; i < array_size; i++) {
            a[i] = 1.0;
            b[i] = 2.0;
            c[i] = 0.0;
        }

        double scalar = 3.0;
        Result result = {};

        // 预热
        for (int i = 0; i < array_size; i++) {
            a[i] = b[i];
        }

        // Copy: a[i] = b[i]
        auto t1 = std::chrono::high_resolution_clock::now();
        for (int t = 0; t < ntimes; t++) {
            #pragma omp parallel for
            for (size_t i = 0; i < array_size; i++) {
                a[i] = b[i];
            }
        }
        auto t2 = std::chrono::high_resolution_clock::now();
        double copy_time = std::chrono::duration<double>(t2 - t1).count();
        result.copy_bw = (2.0 * bytes * ntimes) / (copy_time * 1e9); // 读+写

        // Scale: a[i] = scalar * b[i]
        t1 = std::chrono::high_resolution_clock::now();
        for (int t = 0; t < ntimes; t++) {
            #pragma omp parallel for
            for (size_t i = 0; i < array_size; i++) {
                a[i] = scalar * b[i];
            }
        }
        t2 = std::chrono::high_resolution_clock::now();
        double scale_time = std::chrono::duration<double>(t2 - t1).count();
        result.scale_bw = (2.0 * bytes * ntimes) / (scale_time * 1e9);

        // Add: a[i] = b[i] + c[i]
        t1 = std::chrono::high_resolution_clock::now();
        for (int t = 0; t < ntimes; t++) {
            #pragma omp parallel for
            for (size_t i = 0; i < array_size; i++) {
                a[i] = b[i] + c[i];
            }
        }
        t2 = std::chrono::high_resolution_clock::now();
        double add_time = std::chrono::duration<double>(t2 - t1).count();
        result.add_bw = (3.0 * bytes * ntimes) / (add_time * 1e9); // 2读+1写

        // Triad: a[i] = b[i] + scalar * c[i]
        t1 = std::chrono::high_resolution_clock::now();
        for (int t = 0; t < ntimes; t++) {
            #pragma omp parallel for
            for (size_t i = 0; i < array_size; i++) {
                a[i] = b[i] + scalar * c[i];
            }
        }
        t2 = std::chrono::high_resolution_clock::now();
        double triad_time = std::chrono::duration<double>(t2 - t1).count();
        result.triad_bw = (3.0 * bytes * ntimes) / (triad_time * 1e9);

        result.max_bw = std::max({result.copy_bw, result.scale_bw, result.add_bw, result.triad_bw});

        free(a);
        free(b);
        free(c);

        return result;
    }
};

/**
 * 测量随机访问内存带宽（模拟IVF精筛的随机访问模式）
 */
class RandomAccessBenchmark {
public:
    static double run(size_t array_size = 100000000, int ntimes = 10) {
        size_t n = array_size / sizeof(float);
        float* data = (float*)aligned_alloc(64, n * sizeof(float));
        std::vector<size_t> indices(n);

        // 初始化数据和随机索引
        for (size_t i = 0; i < n; i++) {
            data[i] = static_cast<float>(i);
            indices[i] = (i * 997) % n; // 伪随机访问模式
        }

        volatile float sum = 0;

        auto t1 = std::chrono::high_resolution_clock::now();
        for (int t = 0; t < ntimes; t++) {
            #pragma omp parallel for reduction(+:sum)
            for (size_t i = 0; i < n; i++) {
                sum += data[indices[i]];
            }
        }
        auto t2 = std::chrono::high_resolution_clock::now();

        double time = std::chrono::duration<double>(t2 - t1).count();
        double bandwidth = (n * sizeof(float) * ntimes) / (time * 1e9);

        free(data);
        return bandwidth;
    }
};

} // namespace memory_bandwidth

// CPU精筛模拟器
namespace cpu_fine_search {

struct TopK10 {
    static constexpr int K = 10;
    float dist[K];
    int id[K];
    int size;
    float worst_dist;
    int worst_pos;

    void reset() {
        size = 0;
        worst_dist = FLT_MAX;
        worst_pos = -1;
    }

    bool full() const { return size == K; }
    float threshold() const { return full() ? worst_dist : FLT_MAX; }

    void recompute_worst() {
        worst_pos = 0;
        worst_dist = dist[0];
        for (int i = 1; i < size; ++i) {
            if (dist[i] > worst_dist) {
                worst_dist = dist[i];
                worst_pos = i;
            }
        }
    }

    void push(float d, int idx) {
        if (size < K) {
            dist[size] = d;
            id[size] = idx;
            if (d > worst_dist || worst_pos == -1) {
                worst_dist = d;
                worst_pos = size;
            }
            size++;
        } else if (d < worst_dist) {
            dist[worst_pos] = d;
            id[worst_pos] = idx;
            recompute_worst();
        }
    }
};

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 vlow  = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

__attribute__((target("avx2,fma")))
static inline float l2_sqr_avx2(const float* a, const float* b, int n) {
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
    }
    float res = hsum256_ps(sum);
    for (; i < n; ++i) {
        float d = a[i] - b[i];
        res += d * d;
    }
    return res;
}

/**
 * 模拟CPU精筛
 *
 * @param queries 查询向量 [n_queries x n_dim]
 * @param vectors 数据库向量 [n_vectors x n_dim]
 * @param vector_ids 向量ID [n_vectors]
 * @param n_queries 查询数量
 * @param n_vectors 向量数量
 * @param n_dim 维度
 * @param k top-k
 * @return 执行时间(秒)和带宽统计
 */
struct FineSearchResult {
    double time_seconds;
    double bytes_read;
    double actual_bandwidth_gb_s;
    double theoretical_bandwidth_gb_s;
    double bandwidth_utilization;
    size_t total_comparisons;
};

FineSearchResult run_fine_search(
    const float* queries,
    const float* vectors,
    const int* vector_ids,
    int n_queries,
    int n_vectors,
    int n_dim,
    int k)
{
    FineSearchResult result = {};

    std::vector<float> topk_dist(n_queries * k);
    std::vector<int> topk_id(n_queries * k);

    auto t1 = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for
    for (int q = 0; q < n_queries; q++) {
        const float* query = queries + (size_t)q * n_dim;
        TopK10 topk;
        topk.reset();

        for (int v = 0; v < n_vectors; v++) {
            const float* vec = vectors + (size_t)v * n_dim;
            float dist = l2_sqr_avx2(query, vec, n_dim);
            topk.push(dist, vector_ids[v]);
        }

        // 保存结果
        for (int i = 0; i < k && i < topk.size; i++) {
            topk_dist[q * k + i] = topk.dist[i];
            topk_id[q * k + i] = topk.id[i];
        }
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    result.time_seconds = std::chrono::duration<double>(t2 - t1).count();

    // 计算数据访问量
    size_t query_bytes = (size_t)n_queries * n_dim * sizeof(float);
    size_t vector_bytes = (size_t)n_vectors * n_dim * sizeof(float);
    size_t id_bytes = (size_t)n_vectors * sizeof(int);
    size_t result_bytes = (size_t)n_queries * k * (sizeof(float) + sizeof(int));

    // 每个query都要遍历所有向量，所以向量数据被读取n_queries次
    result.bytes_read = query_bytes + (size_t)n_queries * (vector_bytes + id_bytes) + result_bytes;
    result.total_comparisons = (size_t)n_queries * n_vectors;

    result.actual_bandwidth_gb_s = result.bytes_read / (result.time_seconds * 1e9);

    return result;
}

} // namespace cpu_fine_search

// 带宽分析器
class BandwidthAnalyzer {
public:
    struct Analysis {
        double theoretical_bw_gb_s;      // 理论内存带宽
        double random_access_bw_gb_s;    // 随机访问带宽
        double fine_search_bw_gb_s;      // 精筛实际带宽
        double bandwidth_utilization;     // 带宽利用率(%)
        double bytes_per_comparison;      // 每次比较访问字节数
        double comparisons_per_second;    // 每秒比较次数
        double peak_comparisons_per_second; // 理论峰值比较次数
    };

    static Analysis analyze(
        int n_queries,
        int n_dim,
        int n_probes,
        int avg_cluster_size,
        int k)
    {
        Analysis analysis = {};

        int n_vectors = n_probes * avg_cluster_size;

        // 1. 测量理论内存带宽
        std::cout << "[1/3] 测量理论内存带宽..." << std::endl;
        auto stream_result = memory_bandwidth::StreamBenchmark::run();
        analysis.theoretical_bw_gb_s = stream_result.max_bw;

        std::cout << "  Stream Copy:  " << stream_result.copy_bw << " GB/s" << std::endl;
        std::cout << "  Stream Scale: " << stream_result.scale_bw << " GB/s" << std::endl;
        std::cout << "  Stream Add:   " << stream_result.add_bw << " GB/s" << std::endl;
        std::cout << "  Stream Triad: " << stream_result.triad_bw << " GB/s" << std::endl;
        std::cout << "  理论峰值:     " << analysis.theoretical_bw_gb_s << " GB/s" << std::endl;

        // 2. 测量随机访问带宽
        std::cout << "\n[2/3] 测量随机访问带宽..." << std::endl;
        analysis.random_access_bw_gb_s = memory_bandwidth::RandomAccessBenchmark::run();
        std::cout << "  随机访问带宽: " << analysis.random_access_bw_gb_s << " GB/s" << std::endl;

        // 3. 运行精筛测试
        std::cout << "\n[3/3] 运行CPU精筛测试..." << std::endl;
        std::cout << "  参数: " << n_queries << " queries, " << n_dim << " dim, "
                  << n_vectors << " vectors (" << n_probes << " probes x " << avg_cluster_size << ")" << std::endl;

        // 生成测试数据
        std::vector<float> queries((size_t)n_queries * n_dim);
        std::vector<float> vectors((size_t)n_vectors * n_dim);
        std::vector<int> vector_ids(n_vectors);

        for (size_t i = 0; i < queries.size(); i++) queries[i] = static_cast<float>(rand()) / RAND_MAX;
        for (size_t i = 0; i < vectors.size(); i++) vectors[i] = static_cast<float>(rand()) / RAND_MAX;
        for (int i = 0; i < n_vectors; i++) vector_ids[i] = i;

        auto search_result = cpu_fine_search::run_fine_search(
            queries.data(), vectors.data(), vector_ids.data(),
            n_queries, n_vectors, n_dim, k);

        analysis.fine_search_bw_gb_s = search_result.actual_bandwidth_gb_s;
        analysis.bandwidth_utilization = (analysis.fine_search_bw_gb_s / analysis.theoretical_bw_gb_s) * 100.0;
        analysis.bytes_per_comparison = search_result.bytes_read / (double)search_result.total_comparisons;
        analysis.comparisons_per_second = search_result.total_comparisons / search_result.time_seconds;

        // 理论峰值：假设每个比较需要读取2个向量（query+db）
        double bytes_per_vec = n_dim * sizeof(float);
        analysis.peak_comparisons_per_second = (analysis.theoretical_bw_gb_s * 1e9) / (2 * bytes_per_vec);

        return analysis;
    }

    static void print_report(const Analysis& analysis) {
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "CPU精筛内存带宽分析报告" << std::endl;
        std::cout << std::string(60, '=') << std::endl;

        std::cout << "\n【内存带宽测量结果】" << std::endl;
        std::cout << "  理论峰值带宽:     " << std::fixed << std::setprecision(2)
                  << analysis.theoretical_bw_gb_s << " GB/s" << std::endl;
        std::cout << "  随机访问带宽:     " << analysis.random_access_bw_gb_s << " GB/s" << std::endl;
        std::cout << "  顺序/随机比:      "
                  << (analysis.theoretical_bw_gb_s / analysis.random_access_bw_gb_s) << "x" << std::endl;

        std::cout << "\n【精筛性能指标】" << std::endl;
        std::cout << "  实际内存带宽:     " << analysis.fine_search_bw_gb_s << " GB/s" << std::endl;
        std::cout << "  带宽利用率:       " << analysis.bandwidth_utilization << " %" << std::endl;
        std::cout << "  每次比较字节数:   " << analysis.bytes_per_comparison << " bytes" << std::endl;
        std::cout << "  每秒比较次数:     " << std::scientific << analysis.comparisons_per_second
                  << " (" << std::fixed << (analysis.comparisons_per_second / 1e6) << " M/s)" << std::endl;
        std::cout << "  理论峰值比较:     " << std::scientific << analysis.peak_comparisons_per_second
                  << " (" << std::fixed << (analysis.peak_comparisons_per_second / 1e6) << " M/s)" << std::endl;

        std::cout << "\n【优化建议】" << std::endl;
        if (analysis.bandwidth_utilization < 30) {
            std::cout << "  ⚠ 带宽利用率较低 (< 30%)" << std::endl;
            std::cout << "  可能原因：" << std::endl;
            std::cout << "    - 计算瓶颈（距离计算开销大）" << std::endl;
            std::cout << "    - 分支预测失败（early abandon导致）" << std::endl;
            std::cout << "    - 线程同步开销" << std::endl;
            std::cout << "  建议：优化距离计算算法，减少分支" << std::endl;
        } else if (analysis.bandwidth_utilization < 60) {
            std::cout << "  ⚡ 带宽利用率中等 (30-60%)" << std::endl;
            std::cout << "  建议：尝试向量化或预取优化" << std::endl;
        } else {
            std::cout << "  ✓ 带宽利用率良好 (> 60%)" << std::endl;
            std::cout << "  建议：已经接近内存带宽极限，考虑减少数据访问" << std::endl;
        }

        if (analysis.bytes_per_comparison > analysis.bytes_per_comparison * 0.8) {
            std::cout << "  提示：每次比较访问数据量较大，考虑量化或降维" << std::endl;
        }

        std::cout << std::string(60, '=') << std::endl;
    }
};

int main(int argc, char** argv) {
    // 默认参数
    int n_queries = 100;
    int n_dim = 128;
    int n_probes = 10;
    int avg_cluster_size = 1000;
    int k = 10;

    if (argc > 1) n_queries = std::atoi(argv[1]);
    if (argc > 2) n_dim = std::atoi(argv[2]);
    if (argc > 3) n_probes = std::atoi(argv[3]);
    if (argc > 4) avg_cluster_size = std::atoi(argv[4]);
    if (argc > 5) k = std::atoi(argv[5]);

    std::cout << "CPU精筛内存带宽测试工具" << std::endl;
    std::cout << "用法: " << argv[0] << " [n_queries] [n_dim] [n_probes] [avg_cluster_size] [k]" << std::endl;
    std::cout << "默认: n_queries=" << n_queries << ", n_dim=" << n_dim
              << ", n_probes=" << n_probes << ", avg_cluster_size=" << avg_cluster_size
              << ", k=" << k << "\n" << std::endl;

    auto analysis = BandwidthAnalyzer::analyze(n_queries, n_dim, n_probes, avg_cluster_size, k);
    BandwidthAnalyzer::print_report(analysis);

    return 0;
}
