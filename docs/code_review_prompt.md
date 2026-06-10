# 代码审查 Prompt

请帮我检查这段 CUDA 代码是否正确，特别是 cublasSgemm 和 fusion_l2_topk_warpsort 的接口使用。

## 代码目标

计算 base 向量（10M 个，128 维）到聚类中心（131072 个，128 维）的 L2 距离，并找出每个向量的最近和第二近聚类。

## 关键代码片段

```cpp
// 内存布局
// h_vectors: [n_vectors, dim] row-major，每行是一个向量
// h_centroids: [n_clusters, dim] row-major，每行是一个聚类中心

// GPU 内存分配
float *d_vectors;      // [batch_size, dim]
float *d_centroids;    // [n_clusters, dim]
float *d_inner_products; // [batch_size, n_clusters] - 存储内积矩阵

// 计算内积矩阵
cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            n_clusters, current_batch, dim,  // m=n_clusters, n=current_batch, k=dim
            &alpha,
            d_centroids, dim,    // A: [dim, n_clusters] column-major (即 centroids^T)
            d_vectors, dim,      // B: [dim, current_batch] column-major
            &beta,
            d_inner_products, n_clusters); // C: [n_clusters, current_batch] column-major

// 计算 L2 距离并取 top-2
cudaError_t err = insituann::fusion_dist_topk_warpsort::fusion_l2_topk_warpsort<float, int64_t>(
    d_vector_norms,      // ||x||^2, shape [batch_size]
    d_centroid_norms,    // ||c||^2, shape [n_clusters]
    d_inner_products,    // x·c, shape [batch_size, n_clusters] ???
    current_batch,       // batch_size
    n_clusters,          // len
    2,                   // k=top-2
    d_topk_dist,         // 输出: top-2 距离
    d_topk_idx,          // 输出: top-2 索引
    true,                // select_min
    0,                   // stream
    nullptr              // cuvs_res
);
```

## 我的理解

1. cublasSgemm 默认使用 column-major，所以：
   - d_centroids [n_clusters, dim] row-major 等价于 column-major [dim, n_clusters]
   - d_vectors [batch_size, dim] row-major 等价于 column-major [dim, batch_size]
   - cublasSgemm(T, N, m, n, k, A, lda, B, ldb, C, ldc) 计算 C = A^T * B

2. 因此 cublasSgemm 计算的是：C[n_clusters, batch_size] = centroids^T * vectors
   即 C[i,j] = sum_d centroids[i,d] * vectors[j,d]

3. fusion_l2_topk_warpsort 期望的 d_inner_products 是 row-major [batch_size, n_clusters]
   即 element (i,j) = vectors[i] · centroids[j]

## 我的问题

1. cublasSgemm 的输出是 column-major [n_clusters, batch_size]，fusion_l2_topk_warpsort 能正确读取吗？
2. 参数 batch_size 和 len 应该对应矩阵的哪个维度？
3. 如果不对，应该怎么修正？

## 参考实现

在 ivfflat_coarse.cu 中，类似的调用是：
```cpp
cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            n_total_clusters, current_n_querys, dim,
            &alpha, d_cluster_centers, dim,
            d_query_batch, dim,
            &beta, d_inner_product, n_total_clusters);

fusion_l2_topk_warpsort(..., current_n_querys, n_total_clusters, n_probes, ...)
```

这表明 fusion_l2_topk_warpsort 期望 inner_product 是 column-major [n_clusters, n_querys]，并且参数是 (batch_size=n_querys, len=n_clusters)。

## 我的疑问

如果 fusion_l2_topk_warpsort 期望 row-major [batch, len]，但 cublasSgemm 输出 column-major [len, batch]，这两种布局在内存中是一样的吗？

请帮我分析：
1. 我当前的代码是否正确？
2. 如果不对，问题在哪里？
3. 给出修正后的代码。
