#include "search/ivfpq/ivfpq_search_ctx.h"
#include "search/ivfpq/stage/ivfpq_stages.cuh"

#include <stdexcept>

void ivfpq_fine(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n)
{
    IVFPQFineRunnerFn runner = ctx->fine.fine_runner;
    if (!runner) {
        throw std::runtime_error("ivfpq_fine: fine runner is not prepared");
    }
    runner(ctx, batch_start, batch_n);
}
