#include "ivfflat_probe_metadata.cuh"

#include "ivf_cpu_compact_metadata.h"
#include "search/ivfflat/stage/ivfflat_stages.cuh"
#include "utils/utils.cuh"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

namespace insituann {
namespace cpu_fine {

CpuProbeMetadataResult transfer_cpu_probe_metadata(
    IVFSearchCtx* ctx,
    int pool_slot,
    int n_query,
    cudaStream_t stream,
    CpuProbeMetadataBuffers buffers,
    const char* error_prefix)
{
    IVFFlatCoarseCtx* coarse = &ctx->flat_coarse;
    IVFFlatFineCtx* fine = &ctx->flat_fine;
    IVFSearchArg* arg = &ctx->arg;
    CpuProbeMetadataResult result{};
    const char* prefix = error_prefix ? error_prefix : "pipeline";

    if (!buffers.h_cluster_query_offset || !buffers.h_cluster_query_data ||
        !buffers.h_active_cluster_ids) {
        throw std::runtime_error(std::string(prefix) + ": missing host metadata buffers");
    }

    const auto d2h_t0 = std::chrono::high_resolution_clock::now();
    if (fine->h_use_compact_metadata != 0) {
        ivfflat_metadata_compact(ctx, pool_slot);
        CHECK_CUDA_ERRORS;
        const int active_upper = std::min(n_query * arg->n_probes, arg->n_total_clusters);
        CUDA_CHECK(cudaMemcpyAsync(&result.active_cluster_count,
                                   coarse->d_active_cluster_count[pool_slot],
                                   sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(buffers.h_active_cluster_ids,
                                   coarse->d_active_cluster_ids[pool_slot],
                                   (size_t)active_upper * sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(buffers.h_cluster_query_offset,
                                   coarse->d_compact_cluster_query_offset[pool_slot],
                                   (size_t)(active_upper + 1) * sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(buffers.h_cluster_query_data,
                                   coarse->d_compact_cluster_query_data[pool_slot],
                                   (size_t)n_query * (size_t)arg->n_probes * sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        cudaStreamSynchronize(stream);
        CHECK_CUDA_ERRORS;
        if (result.active_cluster_count < 0 || result.active_cluster_count > active_upper) {
            throw std::runtime_error(std::string(prefix) + ": invalid compact active cluster count");
        }
    } else {
        ivfflat_metadata(ctx, pool_slot);
        CHECK_CUDA_ERRORS;
        CUDA_CHECK(cudaMemcpyAsync(buffers.h_cluster_query_offset,
                                   coarse->d_pool_cluster_offset[pool_slot],
                                   (size_t)(arg->n_total_clusters + 1) * sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        cudaStreamSynchronize(stream);
        CHECK_CUDA_ERRORS;

        const int total_qp = buffers.h_cluster_query_offset[arg->n_total_clusters];
        if (total_qp >= 0 && total_qp <= n_query * arg->n_probes) {
            CUDA_CHECK(cudaMemcpyAsync(buffers.h_cluster_query_data,
                                       coarse->d_cluster_query_data[pool_slot],
                                       (size_t)total_qp * sizeof(int),
                                       cudaMemcpyDeviceToHost,
                                       stream));
            cudaStreamSynchronize(stream);
            CHECK_CUDA_ERRORS;
            ivf_cpu_fill_active_clusters_from_full_offsets(
                buffers.h_cluster_query_offset,
                arg->n_total_clusters,
                buffers.h_active_cluster_ids,
                &result.active_cluster_count);
        }
    }
    const auto d2h_t1 = std::chrono::high_resolution_clock::now();
    result.d2h_ms = std::chrono::duration<double, std::milli>(d2h_t1 - d2h_t0).count();
    return result;
}

}  // namespace cpu_fine
}  // namespace insituann
