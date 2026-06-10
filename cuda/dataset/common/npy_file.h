#ifndef INSITUANN_CUDA_DATASET_COMMON_NPY_FILE_H
#define INSITUANN_CUDA_DATASET_COMMON_NPY_FILE_H

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <malloc.h>
#include <iostream>

namespace insituann {
namespace dataset {

/**
 * NumPy .npy 文件格式读取器
 *
 * 支持标准 NumPy .npy 格式（版本 1.0 和 2.0）
 * 只支持连续存储（C-order）的小端序（little-endian）数据
 */
class NpyFile {
public:
    enum class DataType {
        FLOAT32,
        FLOAT64,
        INT32,
        INT64,
        UNKNOWN
    };

    struct ArrayInfo {
        DataType dtype;
        std::vector<size_t> shape;
        size_t total_elements;
        size_t data_offset;  // 数据在文件中的起始位置
        size_t data_size;    // 数据总字节数
    };

    /**
     * 从文件加载 NumPy 数组信息（不读取数据）
     */
    static bool parse_header(const std::string& filepath, ArrayInfo& info);

    /**
     * 加载 float32 数组到主机内存
     * @param filepath 文件路径
     * @param data 输出：分配的内存指针，调用者需使用 free 释放
     * @param n 输出：元素个数
     * @param dim 输出：维度（如果是2D数组，dim=shape[1]，否则为0）
     * @return 是否成功
     */
    static bool load_float32(const std::string& filepath, float** data, int& n, int& dim);

    /**
     * 加载 int32 数组到主机内存
     * @param filepath 文件路径
     * @param data 输出：分配的内存指针，调用者需使用 free 释放
     * @param n 输出：元素个数
     * @param dim 输出：维度
     * @return 是否成功
     */
    static bool load_int32(const std::string& filepath, int** data, int& n, int& dim);

    /**
     * 加载 int64 数组到主机内存
     * @param filepath 文件路径
     * @param data 输出：分配的内存指针，调用者需使用 free 释放
     * @param n 输出：元素个数
     * @param dim 输出：维度
     * @return 是否成功
     */
    static bool load_int64(const std::string& filepath, long long** data, int& n, int& dim);

    /**
     * 将 float32 数组保存为 .npy 文件
     */
    static bool save_float32(const std::string& filepath, const float* data,
                             const std::vector<size_t>& shape);

    /**
     * 将 int32 数组保存为 .npy 文件
     */
    static bool save_int32(const std::string& filepath, const int* data,
                           const std::vector<size_t>& shape);

    /**
     * 将 int64 数组保存为 .npy 文件
     */
    static bool save_int64(const std::string& filepath, const long long* data,
                           const std::vector<size_t>& shape);

private:
    static DataType parse_dtype(const std::string& dtype_str);
    static std::string dtype_to_str(DataType dtype);
};

} // namespace dataset
} // namespace insituann

#endif // INSITUANN_CUDA_DATASET_COMMON_NPY_FILE_H
