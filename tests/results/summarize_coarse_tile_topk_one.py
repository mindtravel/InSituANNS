#!/usr/bin/env python3
import csv
import os

src = os.environ["SRC_CSV"]
out = os.environ["SUMMARY_CSV"]
tile = os.environ["TILE_SIZE"]
with open(src, newline="") as f, open(out, "a", newline="") as g:
    writer = csv.writer(g)
    for row in csv.DictReader(f):
        batch = float(row.get("batch_size") or 0)
        gpu_ms = float(row.get("gpu_ms") or 0)
        qps = batch * 1000.0 / gpu_ms if gpu_ms > 0 else 0.0
        writer.writerow([
            tile,
            int(batch),
            int(float(row.get("n_probes") or 0)),
            row.get("recall") or "",
            qps,
            gpu_ms,
            row.get("stage_total_ms") or "",
            row.get("coarse_search_ms") or "",
            row.get("coarse_gemm_ms") or "",
            row.get("coarse_topk_ms") or "",
            row.get("coarse_d2h_ms") or "",
            row.get("cpu_fine_ms") or "",
            row.get("probe_metadata_ms") or "",
            src,
        ])
