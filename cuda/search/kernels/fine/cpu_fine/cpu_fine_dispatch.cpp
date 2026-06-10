#include "search/kernels/fine/cpu_fine/cpu_fine.h"

namespace insituann {
namespace cpu_fine {

CpuFineKernelFn dispatch(CpuFineVariant v) {
    switch (v) {
        case CPU_FINE_V0: return nullptr; /* 旧 V0 独立实现已移除 */
        case CPU_FINE_V3: return nullptr;
        case CPU_FINE_V5: return nullptr; /* 已移除独立实现，请用 IVF combo / runners */
        case CPU_FINE_V6: return nullptr;
        case CPU_FINE_V3_U8: return nullptr; /* U8 精筛走 IVF combo / u8_rowmajor_* runners */
        case CPU_FINE_PQ_RESID: return nullptr; /* IVFPQ 独立 API，见 search/ivfpq/stage/ivfpq_cpu_rerank.h */
        default: return nullptr;
    }
}

const char* variant_name(CpuFineVariant v) {
    switch (v) {
        case CPU_FINE_V0: return "V0_scalar_O0";
        case CPU_FINE_V3: return "V3_avx512_query_tile_Q4";
        case CPU_FINE_V5: return "V5_aosoa16_per_query";
        case CPU_FINE_V6: return "V6_cluster_outer_AoSoA16_Q4";
        case CPU_FINE_V3_U8: return "V3_u8_avx512_madd_epi16";
        case CPU_FINE_PQ_RESID: return "PQ_resid_M16_K256_rerank";
        default: return "UNKNOWN";
    }
}

}  // namespace cpu_fine
}  // namespace insituann
