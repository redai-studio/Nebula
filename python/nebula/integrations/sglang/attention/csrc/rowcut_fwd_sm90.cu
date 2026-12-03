// SM90, packed GQA8, nonpaged varlen, one KV partition.
#include "flash_fwd_launch_template.h"

template <typename Element>
static void run_rowcut(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr auto tile = tile_size_fwd_sm90(128, 128, false, false, sizeof(Element));
    static_assert(std::get<0>(tile) == 128 && std::get<3>(tile),
                  "row cutoffs require 16 logical queries per packed tile and intra-WG overlap");
    run_flash_fwd<90, 128, 128, 1, Element, cutlass::bfloat16_t,
                  false, false, false, true, false, false, false, false,
                  true, false, false, false, false>(params, stream);
}

void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream) {
    if (params.is_bf16) {
        return run_rowcut<cutlass::bfloat16_t>(params, stream);
    }
    run_rowcut<cutlass::float_e4m3_t>(params, stream);
}
