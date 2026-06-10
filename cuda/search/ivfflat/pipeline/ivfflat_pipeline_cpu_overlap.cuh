#ifndef INSITUANN_IVFFLAT_PIPELINE_CPU_OVERLAP_CUH
#define INSITUANN_IVFFLAT_PIPELINE_CPU_OVERLAP_CUH

#include "search/ivfflat/ivfflat_search_ctx.h"


void ivfflat_pipeline_cpu_overlap(
    IVFSearchCtx* ctx,
    IVFSearchBenchmarkResult* benchmark_result);

#endif  // INSITUANN_IVFFLAT_PIPELINE_CPU_OVERLAP_CUH
