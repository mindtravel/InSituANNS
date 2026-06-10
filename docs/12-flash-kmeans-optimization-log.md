# Flash KMeans Assignment Optimization Log

This note records the Flash-KMeans assignment kernel experiments around
`test_flash_kmeans_assign` on the large KMeans-like setting:

```text
n=32768, k=131072, dim=128, top1 assignment
```

The goal was to reduce the cost of assigning vectors to centroids without
materializing the full `n * k` distance matrix.

## Baseline and Profiling Protocol

Benchmark command shape:

```bash
./build/tests/unit/clustering/test_flash_kmeans_assign \
  --bench-flash-only 32768 131072 128 <variant> <rounds>
```

NCU command shape:

```bash
./scripts/ai/profile-ncu.sh \
  --kernel-name 'Kernel' \
  --launch-skip 1 \
  --launch-count 1 \
  --section SpeedOfLight \
  --section SchedulerStats \
  --section WarpStateStats \
  --section Occupancy \
  <case-name> -- \
  ./build/tests/unit/clustering/test_flash_kmeans_assign \
    --bench-flash-only 32768 131072 128 <variant> 5
```

NCU stdout benchmark time is inflated by profiler replay and should not be used
for wall-clock comparison. Use normal benchmark logs for timing and
`ncu.details.txt` / `ncu.raw.txt` for kernel metrics.

## Version Summary

### v6

Main idea:

- CUTLASS mainloop plus fused tile-level partial minimum.
- Avoid materializing the full distance matrix.

Representative NCU metrics:

```text
Duration: 42.34 ms
Compute(SM): 21.41%
L2 Throughput: 39.84%
No Eligible: 81.62%
Warp Cycles / Issued Instruction: 10.82
Theoretical/Achieved Occupancy: about 16.7% / 16.5%
Block Limit Registers: 1
Block Limit Shared Mem: 1
```

Conclusion:

- Correct, but underutilized.
- Both registers and shared memory limited occupancy.

### v7

Changes:

- Added tunable CUTLASS tile candidates.
- Best validated v7 setting:

```text
BN=64, BK=256, KTile=32, Stages=1
```

Representative benchmark:

```text
assign_ms about 31.6 ms
```

Representative NCU metrics:

```text
Duration: 34.51 ms
Compute(SM): 52.72%
L2 Throughput: 73.52%
No Eligible: 68.42%
Warp Cycles / Issued Instruction: 6.25
Registers/thread: 240
Shared memory/block: 41.98 KB
Block Limit Registers: 2
Block Limit Shared Mem: 2
Occupancy: about 16.5%
```

Conclusion:

- Major improvement over v6.
- Shared memory and register pressure still prevented occupancy improvement.

Invalid or poor candidates:

```text
BK=128, Stages=1
```

This produced invalid/poor distance behavior and must not be used.

### v8

Changes:

- Reduced CUTLASS K tile from 32 to 16.
- Best validated v8 setting:

```text
BN=64, BK=256, KTile=16, Stages=1
```

Representative benchmark:

```text
assign_ms=29.6072
cutlass_gemm_ms=29.4094
gpair_per_s=141.343
```

Representative NCU metrics:

```text
Duration: 33.18 ms
Compute(SM): 54.85%
L2 Throughput: 75.88%
No Eligible: 67.09%
Warp Cycles / Issued Instruction: 6.00
Registers/thread: 236
Shared memory/block: 21.50 KB
Block Limit Registers: 2
Block Limit Shared Mem: 3
Occupancy: about 16.5%
```

Conclusion:

- This is the best validated implementation so far.
- KTile=16 halves shared memory use and improves time.
- Occupancy still does not rise because registers remain the limiting resource.

### v9

Experiments:

- `BK=128, KTile=16, Stages=2`
- epilogue vector width 1
- global-only slim visitor
- `--maxrregcount=168`

Results:

```text
BK=128, KTile=16, Stages=2: correct but slow, assign_ms about 37.5 ms
EpilogueElements=1: correct but slow, assign_ms about 39.3 ms
Global-only slim visitor: correct but slightly slower than v8
--maxrregcount=168: much slower, not worth keeping
```

Conclusion:

- None of the v9 experiments should replace v8.
- The failed register cap experiment was removed from CMake.
- Register pressure appears dominated by CUTLASS mainloop / epilogue fragments,
  not by the shared-reduce visitor state.

## Current Recommendation

Use v8 as the current best implementation:

```text
variant=8
BN=64
BK=256
KTile=16
Stages=1
```

Do not use:

```text
BK=128, Stages=1
EpilogueElements=1
--maxrregcount=168
```

## Open Bottleneck

The remaining bottleneck is register-limited occupancy:

```text
Registers/thread around 236
Only 2 blocks/SM
Achieved occupancy about 16.5%
```

Shared memory is no longer the primary limit after v8:

```text
Shared memory/block: 21.50 KB
Block Limit Shared Mem: 3
Block Limit Registers: 2
```

## Possible Future Directions

Promising:

- Build a custom CUTLASS-style epilogue or kernel path that avoids carrying a
  full GEMM output fragment when only per-row minimum is needed.
- Explore different warp shapes directly, not only threadblock shapes.
- Split the kernel into a GEMM-like tile compute and a lighter reduction path
  only if it reduces register pressure without reintroducing a large
  materialized matrix.

Not promising based on current evidence:

- Forcing register count down with `--maxrregcount`.
- Reducing epilogue vector width to 1.
- Using `BK=128` for this shape.

