# =============================================================================
# 基础设置模块
# 包含：编译器配置、CUDA 标志、全局变量
# =============================================================================

# -----------------------------------------------------------------------------
# 编译器配置 - 使用 detect_system_deps.cmake 检测到的编译器
# -----------------------------------------------------------------------------

# 如果检测到了系统编译器，使用它们
if(SYSTEM_GCC)
    set(CMAKE_C_COMPILER "${SYSTEM_GCC}" CACHE FILEPATH "C compiler" FORCE)
elseif(NOT CMAKE_C_COMPILER)
    set(CMAKE_C_COMPILER "/usr/bin/gcc-10")
endif()

if(SYSTEM_GXX)
    set(CMAKE_CXX_COMPILER "${SYSTEM_GXX}" CACHE FILEPATH "C++ compiler" FORCE)
elseif(NOT CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER "/usr/bin/g++-10")
endif()

# CUDA 主机编译器设置
if(SYSTEM_GXX)
    set(CMAKE_CUDA_HOST_COMPILER "${SYSTEM_GXX}" CACHE FILEPATH "CUDA host compiler" FORCE)
elseif(NOT CMAKE_CUDA_HOST_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++-10")
endif()

# 导出 compile_commands.json，供 Cursor/VSCode 补全
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 默认禁用 LTO（避免 Conda 等环境默认开启 LTO，干扰 CUDA 符号 / nm 对目标文件的解析）
# Release 模式下会在下方重新为 CPU 代码开启
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
add_compile_options("-fno-lto")
add_link_options("-fno-lto")

find_package(Threads REQUIRED)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=1)

# 设置CUDA标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 使用检测到的 CUDA 主机编译器
if(CMAKE_CUDA_HOST_COMPILER)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -ccbin ${CMAKE_CUDA_HOST_COMPILER}")
endif()

# 启用CUDA语言
enable_language(CUDA)

# ---------------------------------------------------------------------------
# CPU 编译优化（Release 模式）
# ---------------------------------------------------------------------------
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -ffast-math")
    # 向量化与循环优化
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -funroll-loops -fomit-frame-pointer")
    # 链接时优化（LTO）—— 仅对 CPU 代码开启，CUDA 目标在各自 CMakeLists 中单独控制
    # 注意：先移除之前全局添加的 -fno-lto，再添加 -flto
    string(REPLACE "-fno-lto" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REPLACE "-fno-lto" "" CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}")
    string(REPLACE "-fno-lto" "" CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -flto")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -flto")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -flto")
endif()

# 优化编译选项：加快编译速度
# -use_fast_math: 快速数学库
# -lineinfo: 保留行号信息（用于调试，但比-g快）
# -w: 禁用所有警告，减少编译输出
# -Xcompiler -w: 禁用主机编译器警告
# --disable-warnings: 禁用CUDA警告
# --threads 0: 使用所有可用CPU核心并行编译
# --expt-relaxed-constexpr: 放宽constexpr限制
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -use_fast_math -lineinfo -w -Xcompiler -w --disable-warnings --expt-relaxed-constexpr")

# CUDA编译选项
# A6000: sm_86
set(CMAKE_CUDA_ARCHITECTURES 86)
# 设置并行编译线程数（nvcc的--threads选项）
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --threads 0")

# CUDA包含路径 - 使用检测到的路径
set(CUDA_INCLUDE_DIRS
    ${CUDA_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
)

# 全局包含目录：简化头文件引用，避免使用 ../../ 相对路径
# 配置后可以直接使用：
#   #include "cpu/cpu_utils.h"
#   #include "cuda/search/ivfflat/ivfflat_search.cuh"
#   #include "common/test_utils.cuh"  (从 tests 目录引用)
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
)

# 通用头文件包含
set(COMMON_HEADERS "-include ${CMAKE_CURRENT_SOURCE_DIR}/cuda/pch.h")
