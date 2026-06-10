# Progressive Prefix KMeans Strategy

This is a design note only; it documents the proposed implementation shape before coding it.

## Goal

For 1B-scale IVF coarse clustering with about 0.5M centroids, prefer seeing more vectors once over repeatedly optimizing a smaller prefix. The proposed default schedule is:

1. Initialize `K = nlist` centroids from the first `K` vectors.
2. Run one Lloyd update on the next `50M` vectors.
3. Run one Lloyd update on the next `200M` vectors.
4. Run full-dataset assignment/reorder using the final centroids.

This assumes the dataset order is already sufficiently shuffled.

## Configuration Shape

Do not use environment variables for strategy parameters. These are algorithm parameters and should be part of the clustering config/cache key:

- `KMeansTrainStrategy::ProgressivePrefix`
- `progressive_stage1_samples` default `50'000'000`
- `progressive_stage2_samples` default `200'000'000`

The benchmark or caller should pass these through `ClusterDataset::init_with_kmeans(...)`, and `make_kmeans_algo_tag(...)` must include the strategy and stage sizes so cache entries cannot collide with full Lloyd/subset training.

## Code Structure

Proposed files to touch:

- `cuda/clustering/kmeans/kmeans_policy.cuh`: add enum/tag/spec fields.
- `cuda/clustering/clustering.cuh`: add config fields.
- `cuda/dataset/dataset.cuh` and `cuda/dataset/dataset_impl_init.cuh`: pass explicit strategy/stage parameters.
- `cuda/clustering/kmeans/kmeans_clustering_inplace.cu`: implement the in-place progressive path.

## Training Path

The implementation should reuse the existing Lloyd kernel rather than adding a second accumulator path first:

```text
copy first K vectors -> h_centroids
copy h_centroids -> d_centroids
cursor = K

for train_n in [stage1, stage2]:
    slice = next contiguous range [cursor, cursor + train_n)
    wrap only if slice reaches dataset end
    cfg.n = min(train_n, n)
    cfg.iters = 1
    gpu_kmeans_lloyd(cfg, slice.data, d_assign_train, d_centroids, objective)
    cursor = (cursor + train_n) % n

assign_all_data(full cfg, h_data, d_centroids, d_assign_full)
build cluster info
reorder vectors and indices in-place
```

This keeps the first version simple and matches the current memory-resident SIFT path. Later, if full 1B cannot be resident as fp32, the same strategy can be moved below the dataset loader into a true streaming reader.

## Open Checks

- Empty clusters after a stage currently keep their previous centroid through `kernel_update_centroids`; this is acceptable for the first version.
- Stage slices must not overlap unless the cursor reaches dataset end and wraps. The first training stage starts after the `K` initialization vectors.
- Full assignment remains mandatory after the final stage, because the last training assignment only covers the stage prefix.
