# NUMA Metadata D2H Low-Risk Optimization Note

This note records a deferred optimization idea for the IVF-Flat CPU-fine metadata path. Do not implement it unless we explicitly resume this work.

## Current Ivftensor-Like Path

The current path keeps the host-side full CSR metadata contract:

```text
h_cluster_query_offset[cid]
h_cluster_query_offset[cid + 1]
h_cluster_query_data[]
h_active_cluster_ids[]
h_active_cluster_count
```

Metadata flow:

```text
GPU:
1. count_cluster_queries_kernel
   -> d_cluster_query_count[cid]

2. prefix sum
   -> d_pool_cluster_offset[cid]

3. build_cluster_query_mapping_kernel
   -> d_cluster_query_data[pos] = query_id

D2H:
4. copy full offset: (n_clusters + 1) ints
5. sync
6. read total_qp = h_offset[n_clusters]
7. copy query_data[total_qp]
8. sync

CPU:
9. scan h_top_nprobe_batch
10. sort + unique active_ids
```

## Deferred Low-Risk Optimization

The low-risk idea is to keep the same CPU fine metadata contract, but generate the active cluster list on GPU and merge D2H into one final synchronization.

Metadata flow:

```text
GPU:
1. count_cluster_queries_kernel
   -> d_cluster_query_count[cid]

2. build_active_cluster_ids_kernel
   -> d_active_cluster_ids[active_count]
   -> d_active_cluster_count

3. prefix sum
   -> d_pool_cluster_offset[cid]

4. build_cluster_query_mapping_kernel
   -> d_cluster_query_data[pos] = query_id

D2H:
5. copy full offset: (n_clusters + 1) ints
6. copy query_data[max_qp]
7. copy active_ids[max_qp]
8. copy active_count
9. sync once

CPU:
10. no scan/sort/unique for active_ids
```

Definitions:

```text
max_qp = batch_size * nprobe
total_qp = actual valid query-probe pair count
active_count = unique active cluster count
```

## D2H Cost Change

Current D2H:

```text
offset:     (n_clusters + 1) * 4
query_data: total_qp * 4
```

Low-risk D2H:

```text
offset:       (n_clusters + 1) * 4
query_data:   max_qp * 4
active_ids:   max_qp * 4
active_count: 4
```

Extra D2H is approximately:

```text
(max_qp - total_qp) * 4 + max_qp * 4 + 4
```

Usually `total_qp ~= max_qp`, so the added transfer is mainly:

```text
active_ids upper-bound copy = max_qp * 4
```

For SIFT100M with `n_clusters = 131072`:

```text
full offset = (131072 + 1) * 4 = 524292 B ~= 512 KiB
```

Examples of added active-id transfer:

```text
bs=8,    nprobe=96:  768 * 4 = 3 KiB
bs=8,    nprobe=256: 2048 * 4 = 8 KiB
bs=32,   nprobe=48:  1536 * 4 = 6 KiB
bs=256,  nprobe=16:  4096 * 4 = 16 KiB
bs=2048, nprobe=512: 1048576 * 4 = 4 MiB
```

## Expected Benefit

The benefit is not primarily reduced D2H bytes. The expected benefit is:

```text
- fewer stream synchronizations
- no CPU scan of h_top_nprobe_batch for active clusters
- no CPU sort + unique of active ids
- active cluster list is generated from d_cluster_query_count[cid] > 0 and is naturally unique
```

This is most likely helpful for small-batch points (`bs=8/32`), where the added active-id D2H is only a few KiB.

## Main Risk

For large batches and high nprobe, `max_qp` can be large. Example:

```text
bs=2048, nprobe=512 -> max_qp = 1,048,576 -> active_ids D2H = 4 MiB
```

In that regime, the extra D2H can be non-trivial. If we resume this optimization, prefer a guarded path such as:

```text
if batch_size * nprobe <= 65536:
    use GPU active ids + single-sync D2H
else:
    use the current ivftensor-like D2H path
```

This keeps the small-batch benefit while avoiding large-batch transfer growth.

## Not Implemented

This note is documentation only. The current code path remains the ivftensor-like two-stage D2H path.
