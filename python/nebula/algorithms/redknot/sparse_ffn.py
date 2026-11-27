"""Sparse FFN for RedKnot on DeepSeek-V2-Lite (see
docs/algorithms.md#redknot).

Independent of head classification and of MLA/GQA attention internals — it
only operates on the residual-stream `hidden_states` a layer's MLP would
otherwise run on: pick an important subset of tokens (by cumulative
importance mass), run the MLP on just that subset, and scatter the result
back into a zero-initialized full-size tensor (unselected rows get exactly
zero MLP contribution added to their residual — "FFN skipped for this
token", not "left with garbage").

Importance is the L2 norm of each FFN input row. Ranking uses the flat rows
provided by the caller, which may span multiple requests in native prefill.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch


if TYPE_CHECKING:
    from nebula.algorithms.redknot import RedKnotSetting


def token_importance(hidden_states: torch.Tensor) -> torch.Tensor:
    """`(num_tokens,)` L2-norm-of-hidden-state importance signal, computed on
    the FFN input (post-attention, post-o_proj, post-residual-add,
    post-norm) — the "activation" signal RedKnot's production Sparse FFN
    defaults to."""
    return hidden_states.float().norm(dim=-1)


def select_important_tokens(
    importance: torch.Tensor, settings: RedKnotSetting, layer_idx: int
) -> torch.Tensor:
    """`(num_tokens,)` bool mask of tokens this layer should run FFN on."""
    num_tokens = importance.shape[0]
    device = importance.device

    if settings.is_dense_layer(layer_idx):
        return torch.ones(num_tokens, dtype=torch.bool, device=device)

    total = importance.sum()
    if total <= 0:
        # Degenerate (all-zero importance): forced dense fallback, matching
        # the reference implementation's safety net — avoids freezing the
        # residual stream for every token in this layer.
        return torch.ones(num_tokens, dtype=torch.bool, device=device)

    mass_thresh = settings.get_mass_thresh(layer_idx)
    order = torch.argsort(importance, descending=True)
    cum_frac = torch.cumsum(importance[order], dim=0) / total
    keep_sorted = cum_frac < mass_thresh
    if num_tokens > 0:
        keep_sorted[0] = True  # always keep the single most important token

    keep = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    keep[order] = keep_sorted

    if settings.recent_n > 0:
        keep[-settings.recent_n :] = True

    min_keep = min(settings.min_keep, num_tokens)
    if keep.sum() < min_keep:
        keep[order[:min_keep]] = True

    return keep


def apply_sparse_ffn(
    hidden_states: torch.Tensor,
    mlp_fn: Callable[[torch.Tensor], torch.Tensor],
    keep_mask: torch.Tensor,
) -> torch.Tensor:
    """Run `mlp_fn` on only the rows selected by `keep_mask`, scattering the
    result into a zero tensor for the rest. `mlp_fn` is a closure the caller
    binds to `layer.mlp`/`forward_batch` — this function stays agnostic to
    both."""
    if bool(keep_mask.all()):
        return mlp_fn(hidden_states)

    sel_idx = keep_mask.nonzero(as_tuple=True)[0]
    sel_hidden = hidden_states.index_select(0, sel_idx)
    sel_out = mlp_fn(sel_hidden)

    out = torch.zeros_like(hidden_states)
    out.index_copy_(0, sel_idx, sel_out)
    return out


__all__ = [
    "token_importance",
    "select_important_tokens",
    "apply_sparse_ffn",
]
