#include "search/kernels/fine/cpu_fine/registry/cpu_ivf_kernel_registry.h"

namespace insituann {
namespace cpu_fine {

const char* vector_layout_name(CpuIvfVectorLayout layout) {
    switch (layout) {
        case CpuIvfVectorLayout::kFp32RowMajor: return "fp32_row_major";
        case CpuIvfVectorLayout::kFp32Aosoa: return "fp32_aosoa";
        case CpuIvfVectorLayout::kU8RowMajor: return "u8_row_major";
        case CpuIvfVectorLayout::kUnspecified:
        default:
            return "unspecified";
    }
}

const char* kernel_kind_name(CpuIvfKernelKind kernel) {
    switch (kernel) {
        case CpuIvfKernelKind::kFp32Naive: return "fp32_naive";
        case CpuIvfKernelKind::kFp32Scalar: return "fp32_scalar";
        case CpuIvfKernelKind::kFp32Avx: return "fp32_avx";
        case CpuIvfKernelKind::kFp32AosoaV5: return "fp32_aosoa_v5";
        case CpuIvfKernelKind::kFp32AosoaV6: return "fp32_aosoa_v6";
        case CpuIvfKernelKind::kU8V3: return "u8_v3";
        case CpuIvfKernelKind::kUnspecified:
        default:
            return "unspecified";
    }
}

const char* schedule_policy_name(CpuIvfSchedulePolicy policy) {
    switch (policy) {
        case CpuIvfSchedulePolicy::kClusterDynamic: return "cluster_dynamic";
        case CpuIvfSchedulePolicy::kUnspecified:
        default:
            return "unspecified";
    }
}

}  // namespace cpu_fine
}  // namespace insituann

