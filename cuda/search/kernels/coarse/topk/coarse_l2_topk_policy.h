#ifndef INSITUANN_COARSE_L2_TOPK_POLICY_H
#define INSITUANN_COARSE_L2_TOPK_POLICY_H

#include "utils/pch.h"

namespace insituann {
namespace coarse {

inline int choose_l2_topk_policy(int coarse_batch_size, int n_probes) {
    if (n_probes <= 16) {
        return IVF_COARSE_L2_TOPK_TILE;
    }
    if (coarse_batch_size < 1024) {
        return IVF_COARSE_L2_TOPK_CUB_TILE;
    }
    if (n_probes <= 256) {
        return IVF_COARSE_L2_TOPK_WARPSORT;
    }
    return IVF_COARSE_L2_TOPK_CUB_TILE;
}

}  // namespace coarse
}  // namespace insituann

#endif  // INSITUANN_COARSE_L2_TOPK_POLICY_H
