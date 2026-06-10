#ifndef INSITUANN_IVFFLAT_PIPELINE_H
#define INSITUANN_IVFFLAT_PIPELINE_H

#pragma once

#include "search/ivfflat/ivfflat_search_ctx.h"
#include "search/ivfflat/ivfflat_search.cuh"

void ivfflat_pipeline_cpu(
    IVFSearchCtx* ctx,
    IVFSearchBenchmarkResult* benchmark_result = nullptr
);

#endif
