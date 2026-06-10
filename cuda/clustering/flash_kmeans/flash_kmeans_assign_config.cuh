#ifndef INSITUANN_CUDA_CLUSTERING_KMEANS_FLASH_KMEANS_ASSIGN_CONFIG_CUH
#define INSITUANN_CUDA_CLUSTERING_KMEANS_FLASH_KMEANS_ASSIGN_CONFIG_CUH

namespace insituann {
namespace clustering {
namespace kmeans {

struct FlashKMeansAssignConfig {
    int point_tile = 128;
    int centroid_tile = 256;
    int cutlass_k_tile = 32;
    int cutlass_stages = 2;
    int shared_reduce_min_tiles = 32768;
    int small_reduce_max_tiles = 8;
    int warp_size = 32;
    int variant = 6;          // 1=prototype, 2=WMMA, 6/7/8/9=CUTLASS mainloop+fused tile partial-min
    bool collect_timing = true;
};

inline FlashKMeansAssignConfig default_flash_kmeans_assign_config(int dim) {
    (void)dim;
    return FlashKMeansAssignConfig{};
}

}  // namespace kmeans
}  // namespace clustering
}  // namespace insituann

#endif  // INSITUANN_CUDA_CLUSTERING_KMEANS_FLASH_KMEANS_ASSIGN_CONFIG_CUH
