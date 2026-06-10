/**
 * CPU内存带宽分析工具
 *
 * 用于实时监控CPU精筛的内存带宽利用率
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <chrono>
#include <string>

namespace insituann {
namespace cpu {

/**
 * 带宽统计信息
 */
struct BandwidthStats {
    double elapsed_seconds;          // 执行时间
    uint64_t bytes_read;             // 读取字节数
    uint64_t bytes_written;          // 写入字节数
    uint64_t total_bytes;            // 总字节数
    double bandwidth_gb_s;           // 实际带宽 GB/s
    double theoretical_bw_gb_s;      // 理论带宽 GB/s（需要预设）
    double utilization_percent;      // 利用率 %
    uint64_t num_operations;         // 操作次数（如距离计算次数）
    double bytes_per_operation;      // 每次操作字节数

    void print(const std::string& label = "") const;
};

/**
 * 带宽分析器 - 自动统计内存访问
 */
class BandwidthProfiler {
public:
    BandwidthProfiler();

    // 开始监控
    void start();

    // 停止监控并返回统计
    BandwidthStats stop();

    // 记录读取的字节数
    void add_read(uint64_t bytes);

    // 记录写入的字节数
    void add_write(uint64_t bytes);

    // 记录操作次数
    void add_operation(uint64_t count = 1);

    // 设置理论带宽（用于计算利用率）
    void set_theoretical_bandwidth(double bw_gb_s);

    // 获取当前统计（不停止）
    BandwidthStats get_current_stats() const;

private:
    std::chrono::high_resolution_clock::time_point start_time_;
    uint64_t bytes_read_;
    uint64_t bytes_written_;
    uint64_t num_operations_;
    double theoretical_bw_gb_s_;
    bool running_;
};

/**
 * 自动作用域分析器
 */
class ScopedBandwidthProfiler {
public:
    explicit ScopedBandwidthProfiler(const std::string& name);
    ~ScopedBandwidthProfiler();

    void add_read(uint64_t bytes) { profiler_.add_read(bytes); }
    void add_write(uint64_t bytes) { profiler_.add_write(bytes); }
    void add_operation(uint64_t count = 1) { profiler_.add_operation(count); }

private:
    std::string name_;
    BandwidthProfiler profiler_;
};

/**
 * 全局理论带宽设置（用于所有分析器）
 */
void set_global_theoretical_bandwidth(double bw_gb_s);
double get_global_theoretical_bandwidth();

/**
 * 快速测量系统内存带宽（STREAM-like）
 */
double measure_memory_bandwidth_stream();

} // namespace cpu
} // namespace insituann

// 便捷宏定义
#define IVF_BANDWIDTH_PROFILE(name) insituann::cpu::ScopedBandwidthProfiler _bw_prof(name)
#define IVF_BANDWIDTH_ADD_READ(bytes) _bw_prof.add_read(bytes)
#define IVF_BANDWIDTH_ADD_WRITE(bytes) _bw_prof.add_write(bytes)
#define IVF_BANDWIDTH_ADD_OP(count) _bw_prof.add_operation(count)
