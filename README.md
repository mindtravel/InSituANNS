# InSituANN

InSituANN is a heterogeneous IVF-based approximate nearest-neighbor search system for large vector datasets.  This paper-release branch contains two evaluation paths used in the paper:

- **InSituANN-Exact**: IVF coarse search on GPU, followed by exact CPU reranking over original vectors.
- **InSituANN-PQ**: IVF coarse search on GPU, residual-PQ candidate generation on GPU, followed by CPU exact reranking over a smaller candidate set.

## Paper Overview

The paper studies how to search billion-scale vector datasets when the full index and intermediate search state cannot simply be kept as a conventional GPU-resident ANN index.  InSituANN keeps the base vectors and IVF metadata in host memory and uses the GPU for the stages where massive parallelism is most useful.

The main system ideas are:

1. **In-situ IVF search.** Base vectors remain in their dataset-oriented host representation. The system avoids building a separate fully materialized serving copy when the search path can operate over compact metadata and reordered vector storage.
2. **GPU coarse search + CPU exact fine search.** InSituANN-Exact uses the GPU to compute query-to-centroid distances and choose probe lists, while CPU workers scan candidate vectors and maintain exact top-k results.
3. **Pipeline overlap.** Query batches can overlap GPU coarse work with CPU fine work so that both devices are active across chunks.
4. **Residual-PQ acceleration.** InSituANN-PQ adds residual product quantization. The GPU scans PQ codes to produce a bounded candidate set, and CPU exact reranking recovers final top-k quality.

The experimental comparison in this branch focuses on recall-throughput curves across batch sizes and `nprobe` values for both Exact and PQ variants.

## Repository Layout

```text
cuda/              Core CUDA/C++ implementation: dataset, clustering, IVF search, IVFFlat, IVFPQ
cpu/               CPU kernels and host-side helpers
cmake/             CMake modules and dependency detection
scripts/env/       Conda/CUDA environment setup scripts
tests/benchmark/   C++/CUDA benchmark entry points
tests/results/     Paper comparison scripts, processed CSVs, and plotting scripts
docs/              Design notes and implementation documentation
tools/             Dataset and ground-truth helper tools
```

## Environment

The project expects the `insituann` conda environment and CUDA 12.6.  On the development server, use:

```bash
source scripts/env/activate_insituann_conda.sh
source scripts/env/configure_insituann_build.sh
```

If the conda environment has not been created yet:

```bash
bash scripts/env/install_deps.sh
bash scripts/env/setup_conda_env.sh
```

## Build

```bash
cmake -S . -B build
cmake --build build --target test_ivfflat_search test_ivfpq_search -j 8
```

Useful benchmark targets include:

```text
test_ivfflat_search              InSituANN-Exact search benchmark
test_ivfpq_search                InSituANN-PQ search benchmark
```

## InSituANN-Exact Entry

InSituANN-Exact is implemented by the IVFFlat path.  It uses GPU coarse search and CPU exact fine search over original vectors.

```bash
# 100M comparison, default datasets: sift deep spacev
./tests/results/run_100m_ivfflat_compare.sh

# Single dataset
./tests/results/run_100m_ivfflat_compare.sh sift

# 1B comparison
./tests/results/run_1b_ivfflat_compare.sh sift
```

## InSituANN-PQ Entry

InSituANN-PQ is implemented by the IVFPQ path.  It uses GPU coarse search, GPU residual-PQ scan, and CPU exact reranking.

```bash
# 100M comparison, default datasets: sift deep spacev
./tests/results/run_100m_ivfpq_compare.sh

# Single dataset
./tests/results/run_100m_ivfpq_compare.sh sift

# 1B comparison
./tests/results/run_1b_ivfpq_compare.sh sift
```
