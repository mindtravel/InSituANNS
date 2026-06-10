#ifndef INSITUANN_IVFFLAT_PROBE_METADATA_CUH
#define INSITUANN_IVFFLAT_PROBE_METADATA_CUH

#include "search/ivfflat/ivfflat_search_ctx.h"

#include <cuda_runtime.h>

namespace insituann {
namespace cpu_fine {

struct CpuProbeMetadataBuffers {
    int* h_cluster_query_offset = nullptr;
    int* h_cluster_query_data = nullptr;
    int* h_active_cluster_ids = nullptr;
};

struct CpuProbeMetadataResult {
    int active_cluster_count = 0;
    double d2h_ms = 0.0;
};

CpuProbeMetadataResult transfer_cpu_probe_metadata(
    IVFSearchCtx* ctx,
    int pool_slot,
    int n_query,
    cudaStream_t stream,
    CpuProbeMetadataBuffers buffers,
    const char* error_prefix);

}  // namespace cpu_fine
}  // namespace insituann

#endif  // INSITUANN_IVFFLAT_PROBE_METADATA_CUH
