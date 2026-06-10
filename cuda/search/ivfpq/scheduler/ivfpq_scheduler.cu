#include "search/ivfpq/scheduler/ivfpq_scheduler.cuh"
#include "search/ivfpq/pipeline/ivfpq_pipeline.cuh"

#include <cstdlib>
#include <cstring>

void ivfpq_select_pipeline(IVFPQSearchCtx* ctx) {
    const char* mode = std::getenv("INSITUANN_IVFPQ_PIPELINE");
    const char* overlap = std::getenv("INSITUANN_IVFPQ_CHUNK_OVERLAP");
    const bool chunk_overlap =
        (ctx && ctx->arg.cpu_batch_pipeline_overlap) ||
        (mode && std::strcmp(mode, "chunk_overlap") == 0) ||
        (overlap && std::strcmp(overlap, "0") != 0);
    if (chunk_overlap) {
        ivfpq_pipeline_chunk_overlap(ctx);
        return;
    }
    ivfpq_pipeline_cpu(ctx);
}
