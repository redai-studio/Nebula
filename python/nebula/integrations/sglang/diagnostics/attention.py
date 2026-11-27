"""Qwen attention snapshots for the HYPIC motivation experiment."""

import os

import torch

from sglang.srt.runtime_context import get_parallel
from sglang.srt.model_executor.runner_utils import get_is_capture_mode


def dump_attention_inputs(
    layer_id, positions, q, k, v, forward_batch, num_heads, num_kv_heads, head_dim
):
    dump_dir = os.environ.get("PIC_MOTI2_DUMP_DIR")
    if not dump_dir:
        return
    if get_is_capture_mode():
        return
    min_tokens = int(os.environ.get("PIC_MOTI2_MIN_TOKENS", "0"))
    if q.shape[0] < min_tokens:
        return
    os.makedirs(dump_dir, exist_ok=True)
    rank = get_parallel().tp_rank
    path = os.path.join(dump_dir, f"qwen_attn_L{int(layer_id):03d}_r{rank}.pt")
    out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
    torch.save(
        {
            "layer": int(layer_id),
            "rank": int(rank),
            "positions": positions.detach().cpu(),
            "out_cache_loc": out_cache_loc.detach().cpu() if out_cache_loc is not None else None,
            "q": q.detach().view(q.shape[0], num_heads, head_dim).to(torch.float32).cpu(),
            "k": k.detach().view(k.shape[0], num_kv_heads, head_dim).to(torch.float32).cpu(),
            "v": v.detach().view(v.shape[0], num_kv_heads, head_dim).to(torch.float32).cpu(),
        },
        path,
    )


def dump_attention_context(layer_id, positions, q, forward_batch, num_heads, head_dim):
    dump_dir = os.environ.get("PIC_MOTI2_DUMP_DIR")
    if not dump_dir or get_is_capture_mode():
        return
    if q.shape[0] < int(os.environ.get("PIC_MOTI2_MIN_TOKENS", "0")):
        return
    # v0514: pools live on the attn backend, not ForwardBatch — reach via forward_context.
    from sglang.srt.model_executor.forward_context import (
        get_req_to_token_pool,
        get_token_to_kv_pool,
    )

    req_to_token_pool = get_req_to_token_pool()
    token_to_kv_pool = get_token_to_kv_pool()
    if req_to_token_pool is None or token_to_kv_pool is None:
        return
    os.makedirs(dump_dir, exist_ok=True)
    rank = get_parallel().tp_rank
    req_idx = int(forward_batch.req_pool_indices[0].item())
    seq_len = int(forward_batch.seq_lens[0].item())
    slots = req_to_token_pool.req_to_token[req_idx, :seq_len].to(torch.long)
    slots = slots[slots >= 0]
    k_buf, v_buf = token_to_kv_pool.get_kv_buffer(layer_id)
    torch.save(
        {
            "layer": int(layer_id),
            "rank": int(rank),
            "positions": positions.detach().cpu(),
            "q": q.detach().view(q.shape[0], num_heads, head_dim).to(torch.float32).cpu(),
            "k": k_buf.index_select(0, slots).detach().to(torch.float32).cpu(),
            "v": v_buf.index_select(0, slots).detach().to(torch.float32).cpu(),
            "kv_slots": slots.detach().cpu(),
        },
        os.path.join(dump_dir, f"qwen_attn_ctx_L{int(layer_id):03d}_r{rank}.pt"),
    )
