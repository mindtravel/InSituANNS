#ifndef INSITUANN_IVFFLAT_SCHEDULER_H
#define INSITUANN_IVFFLAT_SCHEDULER_H

#include "search/ivfflat/ivfflat_search_ctx.h"
#include "search/ivfflat/ivfflat_search.cuh"

void ivfflat_select_pipeline(
    IVFSearchCtx* ctx,
    bool serial = false,
    IVFSearchBenchmarkResult* benchmark_result = nullptr);

#endif  // INSITUANN_IVFFLAT_SCHEDULER_H
