#ifndef INSITUANN_FP32_ROWMAJOR_RUNNERS_H
#define INSITUANN_FP32_ROWMAJOR_RUNNERS_H

#include "search/kernels/fine/cpu_fine/types/cpu_fine_run.h"

namespace insituann {
namespace cpu_fine {

long long fp32_rowmajor_avx_cluster_dynamic_scratch(const CpuFineRunArgs& args);

long long fp32_rowmajor_avx_cluster_dynamic_metadata(const CpuFineRunArgs& args);

long long fp32_rowmajor_avx_cluster_dynamic_compact_metadata(const CpuFineRunArgs& args);

long long fp32_rowmajor_scalar_cluster_dynamic_scratch(const CpuFineRunArgs& args);

long long fp32_rowmajor_scalar_cluster_dynamic_metadata(const CpuFineRunArgs& args);

long long fp32_rowmajor_scalar_cluster_dynamic_compact_metadata(const CpuFineRunArgs& args);

long long fp32_rowmajor_naive_cluster_dynamic_scratch(const CpuFineRunArgs& args);

long long fp32_rowmajor_naive_cluster_dynamic_metadata(const CpuFineRunArgs& args);


}  // namespace cpu_fine
}  // namespace insituann

#endif  // INSITUANN_FP32_ROWMAJOR_RUNNERS_H
