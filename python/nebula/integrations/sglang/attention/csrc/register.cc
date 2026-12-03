#include <ATen/ATen.h>
#include <torch/library.h>

std::tuple<at::Tensor, at::Tensor> mha_fwd_rowcut(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu_q, at::Tensor cu_k, at::Tensor used_k,
    at::Tensor row_end, std::optional<at::Tensor> q_descale, std::optional<at::Tensor> k_descale,
    std::optional<at::Tensor> v_descale, int64_t max_seqlen_q, double softmax_scale,
    int64_t num_splits, std::optional<at::Tensor> out);

TORCH_LIBRARY_FRAGMENT(nebula, m) {
  m.def(
      "fwd_rowcut(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens_q, Tensor cu_seqlens_k, "
      "Tensor seqused_k, Tensor row_end, Tensor? q_descale, Tensor? k_descale, Tensor? v_descale, "
      "int max_seqlen_q, float softmax_scale, int num_splits=1, Tensor(a!)? out=None) "
      "-> (Tensor(a!) output, Tensor lse)");
}

TORCH_LIBRARY_IMPL(nebula, CUDA, m) {
  m.impl("fwd_rowcut", TORCH_FN(mha_fwd_rowcut));
}
