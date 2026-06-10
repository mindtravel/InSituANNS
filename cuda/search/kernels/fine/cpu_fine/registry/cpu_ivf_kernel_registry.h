#ifndef INSITUANN_CPU_IVF_KERNEL_REGISTRY_H
#define INSITUANN_CPU_IVF_KERNEL_REGISTRY_H

#include "search/kernels/fine/cpu_fine/types/cpu_ivf_kernel_types.h"

namespace insituann {
namespace cpu_fine {

const char* vector_layout_name(CpuIvfVectorLayout layout);
const char* kernel_kind_name(CpuIvfKernelKind kernel);
const char* schedule_policy_name(CpuIvfSchedulePolicy policy);

}  // namespace cpu_fine
}  // namespace insituann

#endif  // INSITUANN_CPU_IVF_KERNEL_REGISTRY_H

