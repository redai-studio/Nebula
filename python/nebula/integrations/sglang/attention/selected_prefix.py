"""Evaluate selected query rows against a shared prefix and their short causal tail."""
from dataclasses import dataclass

import torch


@dataclass
class SelectedPrefix:
    prefix_table: torch.Tensor
    context_ids: torch.Tensor
    prefix_lengths: torch.Tensor
    cu_q: torch.Tensor
    max_q: int
    tail_table: torch.Tensor
    tail_lengths: torch.Tensor
    cu_tail: torch.Tensor
    max_tail: int
    real_rows: torch.Tensor
    padded_rows: int
    empty_prefix_rows: torch.Tensor | None


def build_selected_prefix(groups, contexts):
    blocks = []
    for start, end, key, visible in groups:
        for pos in range(visible - (end - start), visible):
            if (not blocks or blocks[-1][0] != key or len(blocks[-1][1]) >= 64
                    or pos - blocks[-1][1][-1] > 256):
                blocks.append((key, []))
            blocks[-1][1].append(pos)

    context_ids = {key: i for i, key in enumerate(contexts)}
    starts = [positions[0] for _, positions in blocks]
    counts = [len(positions) for _, positions in blocks]
    spans = [positions[-1] - positions[0] + 1 for _, positions in blocks]
    device = next(iter(contexts.values())).device

    def tensor(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device="cpu").to(device, non_blocking=True)

    real_rows = []
    cursor = 0
    for (_, positions), span in zip(blocks, spans):
        real_rows.extend(cursor + p - positions[0] for p in positions)
        cursor += span
    tail_table = torch.nn.utils.rnn.pad_sequence(
        [contexts[key][p[0]:p[-1]+1] for key, p in blocks], batch_first=True).int()
    return SelectedPrefix(
        torch.nn.utils.rnn.pad_sequence(list(contexts.values()), batch_first=True).int(),
        tensor([context_ids[key] for key, _ in blocks]), tensor(starts),
        tensor([0, *counts]).cumsum(0, dtype=torch.int32), max(counts),
        tail_table, tensor(spans), tensor([0, *spans]).cumsum(0, dtype=torch.int32),
        max(spans), tensor(real_rows, torch.long), cursor,
        tensor([not p[0] for _, p in blocks for _ in p], torch.bool) if 0 in starts else None,
    )


def attend_selected_prefix(flash, plan, q, keys, values, layer, splits, out):
    from sgl_kernel import merge_state_v2

    options = dict(k_cache=keys.unsqueeze(1), v_cache=values.unsqueeze(1),
                   softmax_scale=layer.scaling, softcap=layer.logit_cap,
                   window_size=(-1, -1), num_splits=splits, return_softmax_lse=True)
    prefix, lse_prefix, *_ = flash(
        q=q, page_table=plan.prefix_table, cache_batch_idx=plan.context_ids,
        cache_seqlens=plan.prefix_lengths, cu_seqlens_q=plan.cu_q,
        max_seqlen_q=plan.max_q, causal=False, **options)
    padded = q.new_zeros((plan.padded_rows, *q.shape[1:]))
    padded.index_copy_(0, plan.real_rows, q)
    tail, lse_tail, *_ = flash(
        q=padded, page_table=plan.tail_table, cache_seqlens=plan.tail_lengths,
        cu_seqlens_q=plan.cu_tail, max_seqlen_q=plan.max_tail, causal=True, **options)
    prefix_lse = lse_prefix.T.contiguous()
    if plan.empty_prefix_rows is not None:
        prefix.masked_fill_(plan.empty_prefix_rows[:, None, None], 0)
        prefix_lse.masked_fill_(plan.empty_prefix_rows[:, None], float("-inf"))
    merged, _ = merge_state_v2(prefix, prefix_lse, tail[plan.real_rows],
                               lse_tail.T[plan.real_rows].contiguous())
    return out.copy_(merged) if out is not None else merged
