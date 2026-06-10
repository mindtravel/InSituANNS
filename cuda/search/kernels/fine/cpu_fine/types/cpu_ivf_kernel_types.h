#ifndef INSITUANN_CPU_IVF_KERNEL_TYPES_H
#define INSITUANN_CPU_IVF_KERNEL_TYPES_H

namespace insituann {
namespace cpu_fine {

enum class CpuIvfVectorLayout {
    kUnspecified = 0,
    kFp32RowMajor = 1,
    kFp32Aosoa = 2,
    kU8RowMajor = 3,
};

enum class CpuIvfKernelKind {
    kUnspecified = 0,
    kFp32Naive = 1,
    kFp32Scalar = 2,
    kFp32Avx = 3,
    kFp32AosoaV5 = 4,
    kFp32AosoaV6 = 5,
    kU8V3 = 6,
};

enum class CpuIvfSchedulePolicy {
    kUnspecified = 0,
    kClusterDynamic = 1,
};

}  // namespace cpu_fine
}  // namespace insituann

#endif  // INSITUANN_CPU_IVF_KERNEL_TYPES_H

