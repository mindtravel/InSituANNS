#pragma once

#include "search/ivfflat/ivfflat_search_ctx.h"
#include "benchmark/benchmark_record.h"
#include <string>
#include <cstring>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace insituann {

// 性能指标
struct SearchMetrics {
    float recall_at_1 = -1.0f;
    float recall_at_5 = -1.0f;
    float recall_at_10 = -1.0f;
};

class SearchBenchmark {
public:
    SearchBenchmark();
    explicit SearchBenchmark(const IVFSearchArg& arg);
    ~SearchBenchmark();

    SearchBenchmark(const SearchBenchmark&) = delete;
    SearchBenchmark& operator=(const SearchBenchmark&) = delete;

    void setArg(const IVFSearchArg& arg);

    void startTotal();
    double stopTotal();
    void startBatch(int batch_id, int start_query, int n_queries);
    double stopBatch();
    void addStageTime(const std::string& name, double time_ms);
    void addField(const std::string& key, double value);
    void addField(const std::string& key, const std::string& value);

    // Backward-compatible aliases.
    void start();
    float stop();

    void setMetrics(const SearchMetrics& m);
    void setRecall(int k, float recall);
    bool computeRecallFromResults(const idx_t* indices, const float* distances, int n_query, int k_result);
    IVFSearchBenchmarkResult result() const;
    void writeResult(IVFSearchBenchmarkResult* out) const;

    // 计算 recall：比较搜索结果与 ground truth
    // @param k recall@k 中的 k
    // @param gt ground truth 索引 [n_query, k_gt]，存储真实的 top-k 索引
    // @param n_gt ground truth 中的 k 值（即 gt 的列数）
    // @param result 搜索结果索引 [n_query, k_result]
    // @param n_query 查询数
    // @param k_result 搜索结果的 k 值（即 result 的列数）
    static float computeRecall(
        const idx_t* gt, int n_gt,
        const idx_t* result, int n_query, int k_result);

    // 从项目 ground truth 文件加载 neighbors 和 distances
    // @param dataset_name 数据集名称（如 "sift100M", "deep100M", "text100M"）
    // @param gt_data 输出：ground truth 索引指针（需手动 delete[] 释放）
    // @param gt_distances 输出：ground truth 距离指针（需手动 delete[] 释放）
    // @param n_queries 输出：查询数
    // @param k_gt 输出：ground truth 的 k 值
    // @return 是否加载成功
    static bool loadGroundTruth(
        const std::string& dataset_name,
        idx_t*& gt_data, float*& gt_distances, int& n_queries, int& k_gt);

    // 统计
    float totalTimeMs() const;
    float avgTimeMs() const;  // 平均用时（总用时/batch数）
    double avgStageTimeMs(const std::string& name) const;

    static bool appendCsvRow(
        const std::string& path,
        const std::vector<std::string>& columns,
        const std::unordered_map<std::string, double>& numeric_fields,
        const std::unordered_map<std::string, std::string>& string_fields = {});
    static bool resetCsv(const std::string& path);

    // 可配置路径（环境变量可覆盖）：ANN_BENCHMARKS_DATA_DIR
    static std::string defaultAnnDataDir();

    static int parseRecallMethod(const char* value);
    static int recallMethodFromEnv(const char* env_name = "INSITUANN_RECALL_METHOD");

private:
    IVFSearchArg arg_;
    BenchmarkRecord record_;
    IVFSearchBenchmarkResult result_;
    SearchMetrics metrics_;
};

} // namespace insituann
