"""Evaluate selected query rows against a shared prefix and their short causal tail."""
import sysconfig
from dataclasses import dataclass
from functools import cache
from itertools import accumulate
from pathlib import Path

import torch


@cache
def _load_attention_op(extension, operator):
    library = Path(sysconfig.get_path("platlib")) / f"nebula_{extension}.so"
    if not library.is_file():
        return None
    torch.ops.load_library(library)
    return getattr(torch.ops.nebula, operator).default


def load_rowcut():
    return _load_attention_op("rowcut", "fwd_rowcut")


def load_bitmap_tail():
    return _load_attention_op("bitmap", "fwd_bitmap_tail")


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
    tail_mask: torch.Tensor | None = None
    fp8_tail: tuple[torch.Tensor, torch.Tensor] | None = None
    row_cutoff: tuple[torch.Tensor, ...] | None = None


def _row_cutoff_layout(ends, width, device, *, split_counts=None):
    # Each group of up to 64 Q rows shares K/V, with its final row bounding the tiles.
    if not ends or ends[0] <= 0 or ends[-1] > width or any(a >= b for a, b in zip(ends, ends[1:])):
        return None
    if split_counts is None:
        cu_q = [*range(0, len(ends), 64), len(ends)]
        used = [ends[i - 1] for i in cu_q[1:]]
        cu_k = [0] * len(used) + [width]
    else:
        # First G sequences read the shared prefix, next G read the causal tail.
        # Both use the same physical K/V. Each produces its own softmax and LSE.
        cu_q = [0, *accumulate(split_counts)]
        spans = list(zip(cu_q, cu_q[1:]))
        starts = [ends[lo] - 1 for lo, _ in spans]
        used = starts + [ends[hi - 1] - (ends[lo] - 1) for lo, hi in spans]
        cu_k = [0] * len(starts) + starts + [width]
        cu_q += [len(ends) + hi for _, hi in spans]
        ends = ([ends[lo] - 1 for lo, hi in spans for _ in range(lo, hi)]
                + [ends[i] - (ends[lo] - 1) for lo, hi in spans for i in range(lo, hi)])
    packed = torch.tensor(ends + cu_q + cu_k + used, dtype=torch.int32, device="cpu").to(device, non_blocking=True)
    return packed.split((len(ends), len(cu_q), len(cu_k), len(used)))


def _attend_row_cutoff(op, q, keys, values, slots, layout, scale, out, empty_prefix_rows=None, *, fp8=True):
    ends, cu_q, cu_k, used = layout
    if not fp8:
        return op(q, keys[slots], values[slots], cu_q, cu_k, used, ends, None, None, None, 64, scale, 1, out)[0]

    from .indexed_fp8 import prepare_fp8_qkv

    (q8, k8, v8), scales = prepare_fp8_qkv(q, keys, values, slots)
    descales = [s.expand(used.numel(), keys.shape[1]) for s in scales]
    if ends.numel() == q.shape[0]:
        return op(q8, k8, v8, cu_q, cu_k, used, ends, *descales, 64, scale, 1, out)[0]
    # Duplicate only compact Q, keeping the original FP8 bytes and descales.
    both_q = torch.cat((q8.view(torch.uint8), q8.view(torch.uint8))).view(q8.dtype)
    output, lse = op(both_q, k8, v8, cu_q, cu_k, used, ends, *descales, 64, scale, 1, None)
    prefix, tail = output.chunk(2)
    prefix_lse, tail_lse = lse.chunk(2, dim=1)
    return _merge_prefix_tail(prefix, prefix_lse.T.contiguous(), tail, tail_lse.T.contiguous(), empty_prefix_rows, out)


def attend_checkpoint_selected(row_cutoff, q, keys, values, slots, rows, layout, scale, out):
    selected = _attend_row_cutoff(row_cutoff, q.index_select(0, rows), keys, values, slots, layout, scale, None)
    output = torch.zeros_like(q) if out is None else out.zero_()
    return output.index_copy_(0, rows, selected)


def build_selected_prefix(groups, contexts, *, enable_row_cutoff=False, enable_bf16_cutoff=False, split_row_cutoff=False):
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
    row_cutoff = None
    width = next(iter(contexts.values())).numel()
    if len(contexts) == 1 and (
        (enable_row_cutoff and len(real_rows) >= 1024 and width >= 8192)
        or (enable_bf16_cutoff and (320 <= len(real_rows) < 1024 and 2048 <= width < 8192
                                    or len(real_rows) < 320 and width < 2048 and not split_row_cutoff))
    ):
        ends = [pos + 1 for _, positions in blocks for pos in positions]
        row_cutoff = _row_cutoff_layout(ends, width, device, split_counts=counts if split_row_cutoff else None)
    return SelectedPrefix(
        torch.nn.utils.rnn.pad_sequence(list(contexts.values()), batch_first=True).int(),
        tensor([context_ids[key] for key, _ in blocks]), tensor(starts),
        tensor([0, *counts]).cumsum(0, dtype=torch.int32), max(counts),
        tail_table, tensor(spans), tensor([0, *spans]).cumsum(0, dtype=torch.int32),
        max(spans), tensor(real_rows, torch.long), cursor,
        tensor([not p[0] for _, p in blocks for _ in p], torch.bool) if 0 in starts else None,
        row_cutoff=row_cutoff,
    )


def attend_selected_prefix(flash, plan, q, keys, values, layer, splits, out, *,
                           varlen_flash=None, tail_fine=False, row_cutoff=None, row_cutoff_fp8=False,
                           bitmap_tail=None):
    if (row_cutoff is not None and plan.row_cutoff is not None
            and splits in (0, 1) and q.stride()[1:] == keys.stride()[1:] == values.stride()[1:] == (128, 1)
            and (out is None or (out.is_contiguous() and out.dtype == q.dtype and out.device == q.device))):
        return _attend_row_cutoff(row_cutoff, q, keys, values, plan.prefix_table.flatten().long(),
                                  plan.row_cutoff, layer.scaling, out, plan.empty_prefix_rows, fp8=row_cutoff_fp8)
    if varlen_flash is not None:
        from .indexed_fp8 import prepare_fp8_qkv

        slots = plan.prefix_table.flatten().long()
        width = plan.prefix_table.shape[1]
        (q, keys, values), scales = prepare_fp8_qkv(q, keys, values, slots)
        bases = plan.context_ids * width
        terminal = bases.new_full((1,), slots.numel())
        cu_prefix = torch.cat((bases, terminal))
        cu_tail = torch.cat((bases + plan.prefix_lengths, terminal))

        def flash(*, q, cache_seqlens, cu_seqlens_q, max_seqlen_q, causal, **unused):
            batch = cu_seqlens_q.numel() - 1
            return varlen_flash(
                q=q, k=keys, v=values, cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_tail if causal else cu_prefix, seqused_k=cache_seqlens,
                max_seqlen_q=max_seqlen_q, max_seqlen_k=plan.max_tail if causal else width,
                q_descale=scales[0].expand(batch, keys.shape[1]),
                k_descale=scales[1].expand(batch, keys.shape[1]),
                v_descale=scales[2].expand(batch, keys.shape[1]),
                softmax_scale=layer.scaling, softcap=layer.logit_cap,
                causal=causal, num_splits=splits, return_softmax_lse=True,
            )

    options = dict(k_cache=keys.unsqueeze(1), v_cache=values.unsqueeze(1),
                   softmax_scale=layer.scaling, softcap=layer.logit_cap,
                   window_size=(-1, -1), num_splits=splits, return_softmax_lse=True)
    prefix, lse_prefix, *_ = flash(
        q=q, page_table=plan.prefix_table, cache_batch_idx=plan.context_ids,
        cache_seqlens=plan.prefix_lengths, cu_seqlens_q=plan.cu_q,
        max_seqlen_q=plan.max_q, causal=False, **options)
    use_private_bitmap = bitmap_tail is not None and varlen_flash is None and q.dtype == torch.bfloat16
    use_tail_fine = (tail_fine or use_private_bitmap) and splits in (0, 1)
    if use_tail_fine:
        fp8 = varlen_flash is not None
        if (plan.fp8_tail is None if fp8 else plan.tail_mask is None):
            groups = torch.repeat_interleave(
                torch.arange(plan.prefix_lengths.numel(), device=q.device), plan.cu_q.diff(), output_size=q.shape[0])
            visible = plan.real_rows.int() - plan.cu_tail[groups] + 1
            if fp8:
                # N160 uses linear bits; 32 five-word blocks align each row to 128 bytes.
                blocks = ((plan.max_tail + 159) // 160 + 31) // 32 * 32
                starts = torch.arange(blocks, device=q.device, dtype=torch.int32) * 160
                words = torch.arange(5, device=q.device, dtype=torch.int32) * 32
                counts = (visible[:, None, None] - starts[None, :, None] - words).clamp(0, 32)
                columns = torch.arange(plan.max_tail, device=q.device, dtype=torch.int32)
                table = (bases + plan.prefix_lengths)[:, None] + columns
                table.masked_fill_(columns[None, :] >= plan.tail_lengths[:, None], 0)
                plan.fp8_tail = ((1 << counts.long()) - 1).int(), table
            else:
                blocks = ((plan.max_tail + 127) // 128 + 7) // 8 * 8
                starts = torch.arange(blocks, device=q.device, dtype=torch.int32) * 128
                visible_in_tile = (visible[:, None] - starts).clamp(0, 128)
                lanes = torch.arange(4, device=q.device, dtype=torch.int32)
                extra = (visible_in_tile[:, :, None].remainder(8) - 2 * lanes).clamp(0, 2)
                counts = (2 * torch.div(visible_in_tile, 8, rounding_mode="floor"))[:, :, None] + extra
                plan.tail_mask = ((1 << counts.long()) - 1).int()
        mask, table = plan.fp8_tail if fp8 else (plan.tail_mask, plan.tail_table)
        if use_private_bitmap:
            tail, lse_tail = bitmap_tail(q, keys.unsqueeze(1), values.unsqueeze(1), plan.cu_q,
                                         plan.tail_lengths, table, mask, plan.max_q, plan.max_tail,
                                         layer.scaling)
        else:
            descales = [scale.expand(plan.prefix_lengths.numel(), keys.shape[1]) for scale in scales] if fp8 else (None,) * 3
            tail, lse_tail, *_ = torch.ops.sgl_kernel.fwd.default(
                q=q, k=keys.unsqueeze(1), v=values.unsqueeze(1), k_new=None, v_new=None, q_v=None, out=None,
                cu_seqlens_q=plan.cu_q, cu_seqlens_k=None, cu_seqlens_k_new=None,
                seqused_q=None, seqused_k=plan.tail_lengths, max_seqlen_q=plan.max_q, max_seqlen_k=plan.max_tail,
                page_table=table, kv_batch_idx=None, leftpad_k=None, rotary_cos=None, rotary_sin=None,
                seqlens_rotary=None, q_descale=descales[0], k_descale=descales[1], v_descale=descales[2],
                softmax_scale=layer.scaling, is_causal=True, window_size_left=-1, window_size_right=-1,
                attention_chunk=0, softcap=0.0, is_rotary_interleaved=False, scheduler_metadata=None,
                num_splits=1, pack_gqa=True, sm_margin=0, sinks=None, sparse_mask_fine=mask, only_qv=False,
            )
    else:
        pad_q = q.view(torch.uint8) if varlen_flash is not None else q
        padded = pad_q.new_zeros((plan.padded_rows, *pad_q.shape[1:]))
        padded.index_copy_(0, plan.real_rows, pad_q)
        if varlen_flash is not None:
            padded = padded.view(q.dtype)
        tail, lse_tail, *_ = flash(
            q=padded, page_table=plan.tail_table, cache_seqlens=plan.tail_lengths,
            cu_seqlens_q=plan.cu_tail, max_seqlen_q=plan.max_tail, causal=True, **options)
    if use_tail_fine:
        tail_lse = lse_tail.T.contiguous()
    else:
        tail, tail_lse = tail[plan.real_rows], lse_tail.T[plan.real_rows].contiguous()
    return _merge_prefix_tail(prefix, lse_prefix.T.contiguous(), tail, tail_lse, plan.empty_prefix_rows, out)


def _merge_prefix_tail(prefix, prefix_lse, tail, tail_lse, empty_prefix_rows, out):
    from sgl_kernel import merge_state_v2

    if empty_prefix_rows is not None:
        prefix.masked_fill_(empty_prefix_rows[:, None, None], 0)
        prefix_lse.masked_fill_(empty_prefix_rows[:, None], float("-inf"))
    merged, _ = merge_state_v2(prefix, prefix_lse, tail, tail_lse)
    return out.copy_(merged) if out is not None else merged
