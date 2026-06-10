#ifndef INSITUANN_CUDA_DATASET_COMMON_BINARY_FORMAT_H
#define INSITUANN_CUDA_DATASET_COMMON_BINARY_FORMAT_H

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <stdexcept>

namespace insituann {
namespace dataset {

/**
 * 数据集文件格式类型
 */
enum class DatasetFormat {
    UNKNOWN,
    BVECS,      // uint8 + 4-byte prefix per vector
    FVECS,      // float32 + 4-byte prefix per vector
    IVECS,      // int32 + 4-byte prefix per vector
    FBIN,       // float32 with header [n, dim]
    IBIN,       // int32 with header [n, dim]
};

/**
 * 数据集基本信息
 */
struct DatasetInfo {
    size_t n = 0;           // 向量数量
    int dim = 0;            // 向量维度
    size_t data_size = 0;   // 数据总字节数

    DatasetInfo() = default;
    DatasetInfo(size_t n_, int dim_, size_t data_size_)
        : n(n_), dim(dim_), data_size(data_size_) {}
};

/**
 * 文件格式工具类
 * 提供通用的数据集文件读取功能
 */
class BinaryFormat {
public:
    /**
     * 根据文件后缀检测格式
     */
    static DatasetFormat detect_format(const std::string& filepath);

    /**
     * 从文件路径中提取数据集名称（不含路径和扩展名）
     */
    static std::string extract_name(const std::string& filepath);

    /**
     * 读取文件头获取维度 (适用于 bvecs/fvecs/ivecs 格式)
     * @param filepath 文件路径
     * @return 维度值
     * @throws std::runtime_error 文件读取失败
     */
    static int read_dim_from_file(const std::string& filepath);

    /**
     * 从 fbin/ibin 文件读取 header [n, dim]
     */
    static DatasetInfo read_header_fbin(const std::string& filepath);
    static DatasetInfo read_header_ibin(const std::string& filepath);

    /**
     * 检查文件是否为 [uint32 n][uint32 dim] + uint8 payload 格式。
     */
    static bool is_header_u8bin(const std::string& filepath);

    /**
     * 计算文件中向量数量 (适用于 bvecs/fvecs/ivecs 格式)
     * @param filepath 文件路径
     * @param dim 向量维度
     * @param prefix_bytes 每个向量的前缀字节数 (通常为4)
     * @return 向量数量
     */
    static size_t count_vectors(const std::string& filepath, int dim, int prefix_bytes = 4);

    /**
     * 获取文件中的向量总数和维度 (自动检测格式)
     */
    static DatasetInfo get_file_info(const std::string& filepath);

    /**
     * 分配 CUDA Pinned Memory
     * @param size_bytes 字节数
     * @return 分配的内存指针
     * @throws std::runtime_error 分配失败
     */
    static void* allocate_pinned(size_t size_bytes);

    /**
     * 释放 Pinned Memory
     */
    static void free_pinned(void* ptr);

    /**
     * 加载 bvecs 文件到普通 heap 内存
     * @param filepath 文件路径
     * @param data 输出：数据指针，需手动 delete[]
     * @param n 输出：向量数量
     * @param dim 输出：向量维度
     * @return 是否成功
     */
    static bool load_bvecs_to_host(
        const std::string& filepath,
        float** data,
        int& n,
        int& dim
    );

    /**
     * 加载 fvecs 文件到普通 heap 内存
     */
    static bool load_fvecs_to_host(
        const std::string& filepath,
        float** data,
        int& n,
        int& dim
    );

    /**
     * 加载 ivecs 文件到普通 heap 内存
     */
    static bool load_ivecs_to_host(
        const std::string& filepath,
        int** data,
        int& n,
        int& dim
    );

    /**
     * 加载 fbin 文件到普通 heap 内存
     */
    static bool load_fbin_to_host(
        const std::string& filepath,
        float** data,
        int& n,
        int& dim,
        size_t n_max = 0
    );

    /**
     * 加载 ibin 文件到普通 heap 内存
     */
    static bool load_ibin_to_host(
        const std::string& filepath,
        int** data,
        int& n,
        int& dim,
        size_t n_max = 0
    );

    /**
     * 加载 bvecs 文件到 Pinned Memory
     * @param filepath 文件路径
     * @param h_data 输出：pinned memory 指针，需用 free_pinned 释放
     * @param n_max 最大读取向量数 (0 = 读取全部)
     * @return 数据集信息
     */
    static DatasetInfo load_bvecs_pinned(
        const std::string& filepath,
        float** h_data,
        size_t n_max = 0
    );

    /**
     * 加载 bvecs 文件到 uint8 Pinned Memory（原样读取，不做 float 转换）
     */
    static DatasetInfo load_bvecs_pinned_u8(
        const std::string& filepath,
        uint8_t** h_data,
        size_t n_max = 0
    );

    /**
     * 加载 fvecs 文件到 Pinned Memory
     */
    static DatasetInfo load_fvecs_pinned(
        const std::string& filepath,
        float** h_data,
        size_t n_max = 0
    );

    /**
     * 加载 ivecs 文件到 Pinned Memory
     */
    static DatasetInfo load_ivecs_pinned(
        const std::string& filepath,
        int** h_data,
        size_t n_max = 0
    );

    /**
     * 加载 fbin 文件到 Pinned Memory
     */
    static DatasetInfo load_fbin_pinned(
        const std::string& filepath,
        float** h_data,
        size_t n_max = 0
    );

    /**
     * 加载 ibin 文件到 Pinned Memory
     */
    static DatasetInfo load_ibin_pinned(
        const std::string& filepath,
        int** h_data,
        size_t n_max = 0
    );

    /**
     * 分块读取 bvecs 文件到已分配的缓冲区
     * @param filepath 文件路径
     * @param h_data 预分配的缓冲区
     * @param n_start 起始向量索引
     * @param n_read 要读取的向量数
     * @return 实际读取的向量数
     */
    static size_t load_bvecs_chunk(
        const std::string& filepath,
        float* h_data,
        size_t n_start,
        size_t n_read
    );

    /**
     * 分块读取 bvecs 文件到 uint8 缓冲区（原样读取）
     */
    static size_t load_bvecs_chunk_u8(
        const std::string& filepath,
        uint8_t* h_data,
        size_t n_start,
        size_t n_read
    );



    /**
     * 分块读取 [uint32 n][uint32 dim] + uint8 payload 文件，并转换为 float。
     */
    static size_t load_header_u8bin_chunk(
        const std::string& filepath,
        float* h_data,
        size_t n_start,
        size_t n_read
    );

    /**
     * 读取指定 id 的向量，支持 bvecs、header-u8bin 和 fbin。
     * out_vectors 会按 ids 顺序紧密写入成功读取的向量，out_ids 保存对应 id。
     */
    static bool load_selected_vectors_as_float(
        const std::string& filepath,
        bool bvecs_format,
        const long long* ids,
        size_t n_ids,
        int n_base_limit,
        float** out_vectors,
        long long** out_ids,
        size_t* out_count,
        int* dim_out
    );

    /**
     * 分块读取 fbin 文件到已分配的缓冲区
     */
    static size_t load_fbin_chunk(
        const std::string& filepath,
        float* h_data,
        size_t n_start,
        size_t n_read
    );

private:
    // 禁止实例化，纯静态工具类
    BinaryFormat() = delete;
};

} // namespace dataset
} // namespace insituann

#endif // INSITUANN_CUDA_DATASET_COMMON_BINARY_FORMAT_H
