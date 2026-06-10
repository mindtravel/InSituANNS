# SIFT1B Query-Time CPU Delta Baseline

This directory freezes the current update-workload baseline before implementing the paper-style published delta paths.

Semantics:

- Dataset: SIFT1B
- Workload: `tests/results/update_workload/sift1b_random_u8_smoke/manifest.json`
- Inserts: random-u8 smoke counts `0,1000,10000`
- Deletes: deterministic tombstones with counts `0,1000,10000`
- GT: runtime dynamic GT from static GT pool + active inserts + tombstones
- IVFFlat backend: static IVFFlat main search + CPU exact delta scan + tombstone filter + merge
- IVFPQ backend: static IVFPQ main search + CPU exact delta scan + tombstone filter + merge

Files:

- `ivfflat_baseline.csv`: baseline for the IVFFlat update benchmark
- `ivfpq_baseline.csv`: baseline for the IVFPQ update benchmark

Use these CSVs as the comparison target after replacing the CPU exact delta baseline with the real published-delta implementation.
