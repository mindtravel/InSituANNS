# Nsight Systems profiling workflow

This repository uses `scripts/ai/profile-nsys.sh` as the common Nsight
Systems wrapper for unit tests, experiment binaries, and focused kernel
benchmarks.

## Command shape

```bash
./scripts/ai/profile-nsys.sh <case-name> -- <command> [args...]
```

Example:

```bash
source scripts/env/activate_insituann_conda.sh
./scripts/ai/profile-nsys.sh flash_kmeans -- \
  ./build/tests/unit/clustering/test_flash_kmeans_assign
```

The wrapper does not build targets. Run `scripts/ai/build-check.sh` first when
needed.

## Outputs

Reports are written to:

```text
bishe/01_experiments/profiling/artifacts/nsys/<case>_<timestamp>/
```

Each run contains:

- `report.nsys-rep`: Nsight Systems report for GUI inspection.
- `stdout.log`: profiled command stdout/stderr.
- `manifest.txt`: command, repo state, branch, commit, Nsight version.
- `nsys.nvtx_sum.txt`: NVTX range summary.
- `nsys.cuda_gpu_kern_sum.txt`: CUDA kernel summary.
- `nsys.cuda_api_sum.txt`: CUDA API summary.
- `nsys.osrt_sum.txt`: OS runtime summary.
- `report.sqlite` or `report.sqlite.sqlite`: SQLite export when supported by the local `nsys` version.
- `nsys.export_sqlite.log`: SQLite export log.

## Useful options

The wrapper defaults to `--sample=none` to avoid CPU sampling permission issues
on shared servers. Enable sampling only when needed:

```bash
./scripts/ai/profile-nsys.sh --sample cpu flash_kmeans -- \
  ./build/tests/unit/clustering/test_flash_kmeans_assign
```

Change traced domains:

```bash
./scripts/ai/profile-nsys.sh --trace cuda,nvtx,osrt flash_kmeans -- \
  ./build/tests/unit/clustering/test_flash_kmeans_assign
```

Skip text stats or SQLite export:

```bash
./scripts/ai/profile-nsys.sh --no-stats --no-sqlite flash_kmeans -- \
  ./build/tests/unit/clustering/test_flash_kmeans_assign
```

## Reading results

Start with `nsys.cuda_gpu_kern_sum.txt` to identify dominant kernels, then open
`report.nsys-rep` in Nsight Systems GUI to inspect launch order, gaps, CUDA API
overhead, memcpy, and NVTX ranges.

For focused kernel micro-optimization, use `scripts/ai/profile-ncu.sh` and the
human-AI loop in `docs/11-kernel-profiling-loop.md`. This script intentionally
only supports Nsight Systems.
