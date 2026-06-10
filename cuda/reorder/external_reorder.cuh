/**
 * @file external_reorder.cuh
 * @brief 磁盘数据源外部重排 - 极致内存效率的 Reordering 实现
 *
 * @author AI Assistant
 * @date 2026-04-16
 *
 * ## 核心架构：基于外部数据源的内存复用原位覆写
 *
 * 传统重排的问题：
 * - 原始数据 80GB 在内存中
 * - 新申请 80GB 存放重排结果 → 总内存 160GB → OOM
 * - malloc 新内存导致数千万次 Soft Page Fault
 *
 * 本方案的优势：
 * 1. **零新内存分配**：复用已有的 80GB 内存，不调用 malloc 大块内存
 * 2. **无 Page Fault**：已有内存页表完全映射，覆写时无内核态开销
 * 3. **数据安全**：磁盘作为不可变数据源，即使崩溃也能恢复
 * 4. **顺序 IO**：磁盘顺序读取，最大化带宽利用率
 * 5. **内存带宽极限**：memcpy 直接覆写已映射内存，速度接近理论峰值
 *
 * ## 工作流程
 *
 * ```
 * 磁盘 raw_vectors.bin (80GB)
 *        │
 *        ▼ (顺序读取)
 * ┌─────────────┐
 * │ IO Buffer   │  ◀── 小缓冲区 (例如 10万向量 = 51MB)
 * │ (临时)      │
 * └─────────────┘
 *        │
 *        ▼ (memcpy 原位覆写)
 * ┌─────────────┐
 * │ memory_ptr  │  ◀── 已分配的 80GB 内存 (Warm Memory)
 * │ (目标位置)   │      页表已映射，无缺页中断
 * └─────────────┘
 * ```
 */

#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>

namespace insituann {
namespace reorder {

/**
 * @brief 外部数据源重排配置
 */
struct ExternalReorderConfig {
    // IO 缓冲区大小（以向量数为单位）
    // 默认 100,000 个向量 = 100000 * 128 * 4 = 51.2MB
    size_t chunk_vectors = 100000;

    // 是否显示进度信息
    bool verbose = true;

    // 进度报告间隔（每处理多少向量报告一次）
    size_t progress_interval = 1000000;

    // Scatter 线程数（0 = 自动检测硬件并发数）
    size_t num_threads = 0;
};

/**
 * @brief 外部数据源重排统计信息
 */
struct ExternalReorderStats {
    // 总处理向量数
    size_t total_vectors = 0;

    // 总处理字节数
    size_t total_bytes = 0;

    // IO 读取次数
    size_t io_reads = 0;

    // IO 读取字节数
    size_t io_bytes_read = 0;

    // 覆写操作次数
    size_t overwrite_ops = 0;

    // 耗时（毫秒）
    double elapsed_ms = 0.0;

    // 吞吐量（GB/s）
    double throughput_gbps = 0.0;
};

/**
 * @brief 基于磁盘数据源的原位重排实现
 *
 * 核心思想：
 * 1. 不复用内存中的原始数据（它可能是乱序的）
 * 2. 从磁盘重新读取原始数据（顺序读取，最优 IO）
 * 3. 直接覆写到已分配的内存目标位置（无 Page Fault）
 *
 * @param memory_ptr        [in/out] 已分配的内存缓冲区，将被原位覆写
 * @param n                 [in] 向量总数
 * @param dim               [in] 向量维度
 * @param cluster_ids       [in] 每个向量所属的聚类 ID，长度 n
 * @param offsets           [in] 每个聚类的起始偏移（以向量数为单位），长度 k
 * @param counts            [in/out] 每个聚类的当前写入计数，用于跟踪写入位置，长度 k
 *                          输入时应为 0，输出时为最终计数
 * @param file_path         [in] 磁盘上原始数据文件路径（二进制 float32 格式）
 * @param config            [in] 重排配置
 * @param stats             [out] 统计信息（可选）
 *
 * @return true 成功，false 失败
 *
 * @note 关键设计决策：
 * 1. **为什么从磁盘读而不是内存？**
 *    - 内存中的数据可能是乱序的，无法直接用于重排
 *    - 磁盘顺序读取性能接近内存带宽的 10-20%，且数据安全
 *
 * 2. **为什么覆写而不是新分配？**
 *    - 已有内存页表完全映射（Warm Memory）
 *    - 覆写操作无 Soft Page Fault，速度是 malloc+写入的 10-100 倍
 *
 * 3. **为什么 counts 是 in/out？**
 *    - 用于跟踪每个聚类的当前写入位置
 *    - 支持断点续传（未来扩展）
 */
bool external_reorder_vectors(
    float* memory_ptr,
    size_t n,
    int dim,
    const int* cluster_ids,
    const long long* offsets,
    int* counts,
    const std::string& file_path,
    const ExternalReorderConfig& config = ExternalReorderConfig{},
    ExternalReorderStats* stats = nullptr
);

/**
 * @brief RAII 风格的文件句柄包装器
 *
 * 确保文件在异常或提前返回时正确关闭
 */
class FileHandle {
public:
    explicit FileHandle(const std::string& path, const char* mode);
    ~FileHandle();

    // 禁止拷贝
    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;

    // 允许移动
    FileHandle(FileHandle&& other) noexcept;
    FileHandle& operator=(FileHandle&& other) noexcept;

    // 获取文件指针
    FILE* get() const { return fp_; }

    // 检查是否打开成功
    bool is_open() const { return fp_ != nullptr; }

    // 显式关闭
    void close();

private:
    FILE* fp_ = nullptr;
};

/**
 * @brief RAII 风格的临时缓冲区
 *
 * 管理 IO 缓冲区的生命周期
 */
class IOBuffer {
public:
    IOBuffer(size_t n_vectors, int dim);
    ~IOBuffer();

    // 禁止拷贝
    IOBuffer(const IOBuffer&) = delete;
    IOBuffer& operator=(const IOBuffer&) = delete;

    // 允许移动
    IOBuffer(IOBuffer&& other) noexcept;
    IOBuffer& operator=(IOBuffer&& other) noexcept;

    // 获取缓冲区指针
    float* data() { return data_; }
    const float* data() const { return data_; }

    // 获取容量（向量数）
    size_t capacity() const { return capacity_; }

    // 获取字节大小
    size_t bytes() const { return bytes_; }

private:
    float* data_ = nullptr;
    size_t capacity_ = 0;
    size_t bytes_ = 0;
};

} // namespace reorder
} // namespace insituann

// 保持向后兼容的 C 风格接口
extern "C" {

/**
 * @brief C 接口：外部数据源重排
 */
bool ivf_external_reorder_vectors(
    float* memory_ptr,
    size_t n,
    int dim,
    const int* cluster_ids,
    const long long* offsets,
    int* counts,
    const char* file_path,
    size_t chunk_vectors,
    bool verbose
);

} // extern "C"
