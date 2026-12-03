#include <ATen/ATen.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>
#include <tuple>

using Tensor = at::Tensor;
using OptionalTensor = std::optional<Tensor>;

// The locked sgl-attn source exposes this entry point in flash_api.cpp.
std::tuple<Tensor, Tensor, Tensor, Tensor> mha_fwd(
    Tensor q, Tensor k, Tensor v, OptionalTensor k_new, OptionalTensor v_new,
    OptionalTensor q_v, OptionalTensor out, OptionalTensor cu_q, OptionalTensor cu_k,
    OptionalTensor cu_k_new, OptionalTensor used_q, OptionalTensor used_k,
    std::optional<int64_t> max_q, std::optional<int64_t> max_k, OptionalTensor page_table,
    OptionalTensor kv_batch_idx, OptionalTensor leftpad_k, OptionalTensor rotary_cos,
    OptionalTensor rotary_sin, OptionalTensor rotary_seqlens, OptionalTensor q_descale,
    OptionalTensor k_descale, OptionalTensor v_descale, std::optional<double> softmax_scale,
    bool causal, int64_t window_left, int64_t window_right, int64_t attention_chunk,
    double softcap, bool rotary_interleaved, OptionalTensor scheduler_metadata,
    int64_t num_splits, std::optional<bool> pack_gqa, int64_t sm_margin,
    std::optional<const Tensor>& sinks, OptionalTensor sparse_mask_fine, bool only_qv);

static std::tuple<Tensor, Tensor> bitmap_tail(
    Tensor q, Tensor k, Tensor v, Tensor cu_q, Tensor used_k, Tensor page_table,
    Tensor mask, int64_t max_q, int64_t max_k, double scale) {
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.dim() == 3 &&
                  q.size(1) == 32 && q.size(2) == 128 &&
                  k.dim() == 4 && k.size(1) == 1 && k.size(2) == 4 && k.size(3) == 128,
              "bitmap tail requires BF16 Q32/K4 D128 with page size one");
  for (const auto* tensor : {&k, &v, &cu_q, &used_k, &page_table, &mask}) {
    TORCH_CHECK(tensor->device() == q.device(), "bitmap inputs must share the query device");
  }
  TORCH_CHECK(max_k > 0 && mask.dim() == 3 && mask.size(2) == 4 &&
                  mask.size(1) >= (max_k - 1) / 128 + 1,
              "bitmap tail requires four words per 128 keys");
  constexpr auto none = std::nullopt;
  std::optional<const Tensor> sinks;
  auto outputs = mha_fwd(
      q, k, v, none, none, none, none, cu_q, none, none, none, used_k,
      max_q, max_k, page_table, none, none, none, none, none, none, none, none,
      scale, true, -1, -1, 0, 0., false, none, 1, true, 0, sinks, mask, false);
  return {std::get<0>(outputs), std::get<1>(outputs)};
}

TORCH_LIBRARY_FRAGMENT(nebula, m) {
  m.def("fwd_bitmap_tail(Tensor q, Tensor k, Tensor v, Tensor cu_q, Tensor used_k, "
        "Tensor page_table, Tensor mask, int max_q, int max_k, float scale) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(nebula, CUDA, m) {
  m.impl("fwd_bitmap_tail", TORCH_FN(bitmap_tail));
}
