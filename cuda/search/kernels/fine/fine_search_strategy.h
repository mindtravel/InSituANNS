#ifndef INSITUANN_FINE_SEARCH_STRATEGY_H
#define INSITUANN_FINE_SEARCH_STRATEGY_H

namespace insituann {
namespace search {

enum class ResidualPQGpuImpl {
    Dense = 0,
    ProbeChunk = 1,
    VectorChunk = 2,
    GroupedVectorChunk = 3,
};

enum class ResidualPQGpuScanMode {
    SharedLut = 0,
    DirectCodebook = 1,
};

enum class FineSearchStrategy {
    Flat,
    PQ_CPU,
    PQ_GPU,
    ResidualPQ,
};

inline const char* fine_search_strategy_name(FineSearchStrategy strategy) {
    switch (strategy) {
        case FineSearchStrategy::Flat: return "flat";
        case FineSearchStrategy::PQ_CPU: return "pq_cpu";
        case FineSearchStrategy::PQ_GPU: return "pq_gpu";
        case FineSearchStrategy::ResidualPQ: return "residual_pq";
    }
    return "unknown";
}

struct FineSearchSpec {
    FineSearchStrategy strategy = FineSearchStrategy::Flat;
    int topk = 0;
    int pq_m = 0;
    int pq_k = 0;
    int rerank_n = 0;
};

struct ResidualPQGpuSearchSpec {
    int topk = 0;
    int local_k = 0;
    int thread_k = 0;
    int global_k = 0;
    ResidualPQGpuImpl impl = ResidualPQGpuImpl::Dense;
    ResidualPQGpuScanMode scan_mode = ResidualPQGpuScanMode::SharedLut;
    int pq_m = 0;
    int pq_k = 0;
    int pq_d_sub = 0;
    int pq_d_sub_padded = 0;
    int pq_dim_padded = 0;
    int probes_per_chunk = 1;
    int vector_chunk_size = 0;
    int max_vector_chunks_per_probe = 1;
    int group_chunks = 1;
    int fine_query_tile = 0;
};

}  // namespace search
}  // namespace insituann

#endif  // INSITUANN_FINE_SEARCH_STRATEGY_H
