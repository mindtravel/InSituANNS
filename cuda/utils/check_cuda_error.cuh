#ifndef CUDA_CHECK_UTILS_CUH
#define CUDA_CHECK_UTILS_CUH

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

/**
 * ============================
 * CUDA ERROR CHECK UTILITIES
 * ============================
 *
 * 本文件提供三类检查：
 *
 * 1. CUDA_CHECK(call)
 *    → 用于所有 CUDA Runtime API（cudaMemcpy / cudaMalloc / cudaStreamSynchronize 等）
 *
 * 2. CUDA_LAUNCH_CHECK()
 *    → 用于 kernel launch 后，检查 launch/config 错误
 *
 * 3. CUDA_SYNC_CHECK(stream, tag)
 *    → 用于调试时强制同步 stream，捕捉异步执行错误（最关键）
 *
 */


/* ============================================================
 * 使用规范（非常重要）
 * ============================================================
 *
 * 【规则 1】所有 CUDA API 必须用 CUDA_CHECK
 *
 *    CUDA_CHECK(cudaMemcpy(...));
 *    CUDA_CHECK(cudaMalloc(...));
 *    CUDA_CHECK(cudaStreamSynchronize(...));
 *
 *
 * 【规则 2】所有 kernel launch 后必须用 CUDA_LAUNCH_CHECK
 *
 *    kernel<<<...>>>(...);
 *    CUDA_LAUNCH_CHECK("kernel<<<...>>>");
 *
 *
 * 【规则 3】debug 时在关键点加同步
 *
 *    CUDA_SYNC_CHECK(stream, "after kernel A");
 *
 *
 * 【规则 4】不要再使用 cudaGetLastError() 作为“万能检查”
 *
 *    ❌ 错误：cudaMemcpy(...); CHECK_CUDA_ERRORS;
 *    ✅ 正确：CUDA_CHECK(cudaMemcpy(...));
 *
 *
 * 【规则 5】多 stream 调试优先用 stream sync，不要一上来 device sync
 *
 * ============================================================ */
void _check_cuda_last_error(const char *file, int line);
#define CHECK_CUDA_ERRORS _check_cuda_last_error(__FILE__, __LINE__);/*用于捕捉CUDA函数错误信息的宏*/

/* ============================================================
 * 1. 检查 CUDA Runtime API（同步错误）
 * ============================================================ */
inline void _cuda_check(cudaError_t err, const char* expr, const char* file, int line)
{
    if (err != cudaSuccess) {
        fprintf(stderr,
                "\n[CUDA API ERROR]\n"
                "  Expr   : %s\n"
                "  File   : %s:%d\n"
                "  Code   : %d\n"
                "  Name   : %s\n"
                "  Desc   : %s\n\n",
                expr, file, line,
                (int)err,
                cudaGetErrorName(err),
                cudaGetErrorString(err));

        cudaDeviceReset();
        abort();
    }
}

#define CUDA_CHECK(call) \
    do { \
        _cuda_check((call), #call, __FILE__, __LINE__); \
    } while (0)


/* ============================================================
 * 2. 检查 Kernel Launch（仅 launch/config 错误）
 * ============================================================ */
inline void _cuda_launch_check(const char* file, int line, const char* kernel)
{
    cudaError_t err = cudaGetLastError();  // 只检查 launch/config 错

    if (err != cudaSuccess) {
        fprintf(stderr,
                "\n[CUDA KERNEL LAUNCH ERROR]\n"
                "  Kernel : %s\n"
                "  File   : %s:%d\n"
                "  Name   : %s\n"
                "  Desc   : %s\n\n",
                kernel, file, line,
                cudaGetErrorName(err),
                cudaGetErrorString(err));

        cudaDeviceReset();
        abort();
    }
}

#define CUDA_LAUNCH_CHECK(kernel_call_str) \
    _cuda_launch_check(__FILE__, __LINE__, kernel_call_str)


/* ============================================================
 * 3. 检查 Kernel 执行期错误（异步 → 同步）
 * ============================================================ */
inline void _cuda_sync_check(cudaStream_t stream,
                            const char* file,
                            int line,
                            const char* tag)
{
    cudaError_t err = cudaStreamSynchronize(stream);

    if (err != cudaSuccess) {
        int dev = -1;
        cudaGetDevice(&dev);

        fprintf(stderr,
                "\n[CUDA ASYNC EXECUTION ERROR]\n"
                "  Tag    : %s\n"
                "  Device : %d\n"
                "  Stream : %p\n"
                "  File   : %s:%d\n"
                "  Name   : %s\n"
                "  Desc   : %s\n\n",
                tag,
                dev,
                (void*)stream,
                file,
                line,
                cudaGetErrorName(err),
                cudaGetErrorString(err));

        cudaDeviceReset();
        abort();
    }
}

/**
 * Debug 同步检查
 *
 * 使用方式：
 * CUDA_SYNC_CHECK(stream, "after stage X");
 */
#define CUDA_SYNC_CHECK(stream, tag) \
    _cuda_sync_check(stream, __FILE__, __LINE__, tag)


/* ============================================================
 * 4. Debug 宏（可开关）
 * ============================================================ */
#ifdef CUDA_DEBUG_SYNC

#define CUDA_DEBUG_SYNC_CHECK(stream, tag) \
    CUDA_SYNC_CHECK(stream, tag)

#else

#define CUDA_DEBUG_SYNC_CHECK(stream, tag) \
    do {} while (0)

#endif


#endif
