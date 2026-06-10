#ifndef INSITUANN_IVFPQ_PIPELINE_H
#define INSITUANN_IVFPQ_PIPELINE_H

#include "search/ivfpq/ivfpq_search_ctx.h"

void ivfpq_pipeline_cpu(IVFPQSearchCtx* ctx);
void ivfpq_pipeline_chunk_overlap(IVFPQSearchCtx* ctx);

#endif  // INSITUANN_IVFPQ_PIPELINE_H
