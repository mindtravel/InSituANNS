#ifndef INSITUANN_DATASET_REORDERED_STORAGE_CUH
#define INSITUANN_DATASET_REORDERED_STORAGE_CUH

#include "dataset/ownership_helper.h"

namespace insituann {
namespace dataset {

struct ReorderedRowMajorStorage {
    float* fp32 = nullptr;      // row-major [n_total_vectors, vector_dim]
    uint8_t* u8 = nullptr;      // row-major uint8 [n_total_vectors, vector_dim]
    insituann::ownership::BufferOwner fp32_owner = insituann::ownership::BufferOwner::None;
    insituann::ownership::BufferOwner u8_owner = insituann::ownership::BufferOwner::None;
};

}  // namespace dataset
}  // namespace insituann

#endif  // INSITUANN_DATASET_REORDERED_STORAGE_CUH
