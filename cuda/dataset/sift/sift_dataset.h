#ifndef INSITUANN_CUDA_DATASET_SIFT_SIFT_DATASET_H
#define INSITUANN_CUDA_DATASET_SIFT_SIFT_DATASET_H

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <vector>

namespace insituann {
namespace dataset {

/**
 * SIFT 数据集读取器
 * 直接读取 bvecs/fvecs/ivecs 格式文件到 CUDA Pinned Memory
 * 支持零拷贝数据传输到 GPU
 */
class SIFTDataset {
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
     * 从 bvecs 文件加载数据集到 Pinned Memory
     *
     * @param filepath bvecs 文件路径
     * @param n_max 最大读取向量数 (0 表示读取全部)
     * @return DatasetInfo 数据集信息
     * @throws std::runtime_error 文件读取或内存分配失败
     */
    static DatasetInfo load_bvecs_pinned(
        const std::string& filepath,
        float** h_data,     // 输出: pinned memory 指针
        size_t n_max = 0
    );

    /**
     * 从 bvecs 文件加载原始 uint8 数据到 Pinned Memory（不做 float 转换）
     */
    static DatasetInfo load_bvecs_u8_pinned(
        const std::string& filepath,
        uint8_t** h_data,
        size_t n_max = 0
    );

    /**
     * 从 fvecs 文件加载数据集到 Pinned Memory
     */
    static DatasetInfo load_fvecs_pinned(
        const std::string& filepath,
        float** h_data,
        size_t n_max = 0
    );

    /**
     * 从 ivecs 文件加载数据集到 Pinned Memory (返回 int*)
     */
    static DatasetInfo load_ivecs_pinned(
        const std::string& filepath,
        int** h_data,
        size_t n_max = 0
    );

    /**
     * 释放 Pinned Memory
     */
    static void free_pinned(void* h_data);

    /**
     * 批量读取 bvecs 文件 (分块读取，避免大内存压力)
     *
     * @param filepath bvecs 文件路径
     * @param h_data 预分配的 pinned memory 缓冲区
     * @param n_start 起始向量索引
     * @param n_read 读取向量数量
     * @return 实际读取的向量数
     */
    static size_t load_bvecs_chunk(
        const std::string& filepath,
        float* h_data,
        size_t n_start,
        size_t n_read
    );

    static size_t load_bvecs_u8_chunk(
        const std::string& filepath,
        uint8_t* h_data,
        size_t n_start,
        size_t n_read
    );

    /**
     * 获取文件中的向量总数和维度
     */
    static DatasetInfo get_file_info(const std::string& filepath);

    /**
     * Resolve SIFT dataset paths from required environment variables.
     */
    static std::string default_root();
    static std::string base_path(const std::string& size_label, const std::string& data_root = "");
    static std::string query_path(const std::string& data_root = "");
    static std::string groundtruth_path(const std::string& size_label, const std::string& gnd_dir = "");

    /**
     * 从 SIFT gnd 目录加载 ground truth
     *
     * @param dataset_name 数据集名称，如 "sift1M", "sift10M", "sift100M", "sift-128-euclidean"
     * @param gt_indices 输出：ground truth 索引数组 [n_queries, k_gt]，需手动 delete[] 释放
     * @param gt_distances 输出：ground truth 距离数组 [n_queries, k_gt]，需手动 delete[] 释放
     * @param n_queries 输出：查询数
     * @param k_gt 输出：ground truth 的 top-k 值
     * @param gnd_dir ground truth 目录；为空时从 INSITUANN_SIFT_GT_* 环境变量读取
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

private:
    // 禁止实例化，纯静态工具类
    SIFTDataset() = delete;
};

} // namespace dataset
} // namespace insituann

#endif // INSITUANN_CUDA_DATASET_SIFT_SIFT_DATASET_H
