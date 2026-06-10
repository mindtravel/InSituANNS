#ifndef INSITUANN_CUDA_DATASET_TEXT_TEXT_DATASET_H
#define INSITUANN_CUDA_DATASET_TEXT_TEXT_DATASET_H

#include <cuda_runtime.h>
#include <cstddef>
#include <string>
#include <stdexcept>
#include <vector>

namespace insituann {
namespace dataset {

/**
 * TEXT 数据集读取器
 * 直接读取 fbin/ibin 格式文件到 CUDA Pinned Memory
 * 支持零拷贝数据传输到 GPU
 */
class TEXTDataset {
public:
    /**
     * 数据集元信息
     */
    struct DatasetInfo {
        size_t n;           // 向量数量
        int dim;            // 向量维度
        size_t data_size;   // 数据总字节数 (n * dim * sizeof(float))
    };

    /**
     * 从 fbin 文件加载数据集到 Pinned Memory
     *
     * @param filepath fbin 文件路径
     * @param n_max 最大读取向量数 (0 表示读取全部)
     * @return DatasetInfo 数据集信息
     * @throws std::runtime_error 文件读取或内存分配失败
     */
    static DatasetInfo load_fbin_pinned(
        const std::string& filepath,
        float** h_data,     // 输出: pinned memory 指针
        size_t n_max = 0
    );

    /**
     * 从 ibin 文件加载数据集到 Pinned Memory (返回 int*)
     */
    static DatasetInfo load_ibin_pinned(
        const std::string& filepath,
        int** h_data,
        size_t n_max = 0
    );

    /**
     * 释放 Pinned Memory
     */
    static void free_pinned(void* h_data);

    /**
     * 获取文件中的向量总数和维度
     */
    static DatasetInfo get_file_info(const std::string& filepath);

    /**
     * 从 TEXT1B 目录加载 ground truth
     *
     * @param dataset_name 数据集名称，如 "text1M", "text10M", "text100M", "text1B"
     * @param gt_indices 输出：ground truth 索引数组 [n_queries, k_gt]，需手动 delete[] 释放
     * @param gt_distances 输出：ground truth 距离数组 [n_queries, k_gt]，需手动 delete[] 释放 (可为 nullptr)
     * @param n_queries 输出：查询数
     * @param k_gt 输出：ground truth 的 top-k 值
     * @param gnd_dir 可选 ground truth 目录；为空时从 INSITUANN_TEXT_GT_* 环境变量读取
     * @return 是否加载成功
     */
    static bool load_ground_truth(
        const std::string& dataset_name,
        int** gt_indices,
        float** gt_distances,
        int& n_queries,
        int& k_gt,
        const std::string& gnd_dir = ""
    );

    /**
     * 获取标准数据文件路径
     */
    static std::string get_base_path(const std::string& data_root);
    static std::string get_query_path(const std::string& data_root);
    static std::string get_gt_path(const std::string& data_root, const std::string& size_str);

private:
    // 禁止实例化，纯静态工具类
    TEXTDataset() = delete;
};

} // namespace dataset
} // namespace insituann

#endif // INSITUANN_CUDA_DATASET_TEXT_TEXT_DATASET_H
