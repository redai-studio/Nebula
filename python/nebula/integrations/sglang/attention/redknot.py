"""FlashInfer attention for RedKnot's global and local head groups."""

import flashinfer
import torch


def causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float
) -> torch.Tensor:
    """Apply full causal attention with queries aligned to the KV suffix."""
    return flashinfer.single_prefill_with_kv_cache(q, k, v, causal=True, sm_scale=scaling)


def windowed_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: float,
    window: int,
    sink: int,
) -> torch.Tensor:
    """Merge the sliding window with sink tokens outside that window.

    FlashInfer right-aligns shorter query batches to the tail of the KV rows.
    Excluding sink tokens inside each query's window prevents counting them twice.
    """
    seq_len = k.shape[0]
    q_positions = torch.arange(seq_len - q.shape[0], seq_len, device=q.device)
    out_win, lse_win = flashinfer.single_prefill_with_kv_cache(
        q, k, v, causal=True, window_left=window, sm_scale=scaling, return_lse=True
    )
    sink_n = min(sink, seq_len)
    if sink_n == 0:
        return out_win
    key_idx = torch.arange(sink_n, device=q.device)
    sink_mask = key_idx[None, :] < (q_positions[:, None] - window)
    if not bool(sink_mask.any()):
        # No row needs the sink term at all (e.g. window >= seq_len) -> pure
        # window output is already exact.
        return out_win
    out_sink, lse_sink = flashinfer.single_prefill_with_kv_cache(
        q,
        k[:sink_n],
        v[:sink_n],
        custom_mask=sink_mask,
        causal=False,
        sm_scale=scaling,
        return_lse=True,
    )
    # Rows whose sink is already fully covered by the window (all-False
    # sink_mask row) have no visible sink keys -> force this state to "zero
    # weight" before merging, else merge_state's LSE math on an empty softmax
    # produces NaN.
    empty_row = ~sink_mask.any(dim=-1)
    if bool(empty_row.any()):
        out_sink[empty_row] = 0
        lse_sink[empty_row] = float("-inf")
    out, _ = flashinfer.merge_state(out_sink, lse_sink, out_win, lse_win)
    return out
