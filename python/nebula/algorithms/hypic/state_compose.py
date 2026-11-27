"""Ordered FP32 composition of cached recurrent states."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["MAX_ORDER"])
def _compose_matrix_states(S0, T0, S1, T1, ORDERS, LENGTHS, INITIAL, FINAL,
                           H: tl.constexpr, S0_ROW: tl.constexpr, T0_ROW: tl.constexpr,
                           S1_ROW: tl.constexpr, T1_ROW: tl.constexpr, MAX_ORDER):
    request, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m, k = tile * 16 + tl.arange(0, 16), tl.arange(0, 128)
    offset = head * 128 * 128 + m[:, None] * 128 + k[None, :]
    state = tl.load(FINAL + request * H * 128 * 128 + offset)
    for i in range(tl.load(LENGTHS + request)):
        order = (request * MAX_ORDER + i) * 3
        source = tl.load(ORDERS + order)
        row = tl.load(ORDERS + order + 1).to(tl.int64)
        seed = tl.load(ORDERS + order + 2).to(tl.int64)
        tl.store(INITIAL + seed * H * 128 * 128 + offset, state, seed >= 0)
        s_ptr = S0 if source == 0 else S1
        t_ptr = T0 if source == 0 else T1
        s_stride = S0_ROW if source == 0 else S1_ROW
        t_stride = T0_ROW if source == 0 else T1_ROW
        n = tl.arange(0, 64)
        left = tl.load(t_ptr + row * t_stride + head * 128 * 128 + k[:, None] * 128 + n[None, :])
        result_left = tl.dot(state, left, input_precision="tf32x3")
        tl.debug_barrier()
        right = tl.load(t_ptr + row * t_stride + head * 128 * 128 + k[:, None] * 128 + n[None, :] + 64)
        result_right = tl.dot(state, right, input_precision="tf32x3")
        contribution = tl.load(s_ptr + row * s_stride + offset)
        state = tl.cat(result_left, result_right, dim=1, can_reorder=False) + contribution
    tl.store(FINAL + request * H * 128 * 128 + offset, state)


@lru_cache(maxsize=4)
def _matrix_orders(orders, device):
    if torch.cuda.get_device_capability(device)[0] < 8:
        return None
    if torch.cuda.get_device_properties(device).shared_memory_per_block_optin < 160 * 1024:
        return None
    seeds = [seed for order in orders for _, _, seed in order if seed is not None]
    if len(seeds) != len(set(seeds)):
        return None
    width = max(map(len, orders), default=0)
    rows = [max((row for order in orders for source, row, _ in order if source == s), default=-1) for s in (0, 1)]
    if any(s not in (0, 1) or row < 0 or (seed is not None and seed < 0) for order in orders for s, row, seed in order):
        return None
    padded = [[(s, row, -1 if seed is None else seed) for s, row, seed in order]
              + [(0, 0, -1)] * (width - len(order)) for order in orders]
    return (torch.tensor(padded, dtype=torch.int32, device=device).reshape(len(orders), width, 3),
            torch.tensor(list(map(len, orders)), dtype=torch.int32, device=device), rows, max(seeds, default=-1))


def compose_matrix_states(orders, sources, initial_states, final_states):
    """Fuse ordered GDN composition; return False for unsupported native layouts."""
    if not final_states.is_cuda or torch.version.hip is not None or not orders or len(sources) != 2:
        return False
    tensors = [*sources[0], *sources[1], initial_states, final_states]
    if any(not isinstance(t, torch.Tensor) or t.device != final_states.device or t.dtype != torch.float32
           or t.ndim != 4 or t.shape[1:] != final_states.shape[1:] for t in tensors):
        return False
    if final_states.shape[-2:] != (128, 128) or final_states.shape[0] < len(orders):
        return False
    if any(t.stride()[-3:] != (16384, 128, 1) or t.stride(0) < t.shape[1] * 16384 for t in tensors[:4]):
        return False
    if not initial_states.is_contiguous() or not final_states.is_contiguous():
        return False
    if any(torch._C._overlaps(out, src) for out in tensors[4:] for src in tensors[:4]) or torch._C._overlaps(initial_states, final_states):
        return False
    metadata = _matrix_orders(tuple(tuple(order) for order in orders), final_states.device)
    if metadata is None:
        return False
    packed, lengths, rows, seed = metadata
    if any(row >= min(s.shape[0], t.shape[0]) for row, (s, t) in zip(rows, sources)) or seed >= initial_states.shape[0]:
        return False
    _compose_matrix_states[(len(orders), final_states.shape[1], 8)](
        *tensors[:4], packed, lengths, initial_states, final_states, final_states.shape[1],
        *(t.stride(0) for t in tensors[:4]), packed.shape[1], num_warps=8, enable_fp_fusion=False,
    )
    return True


@triton.jit
def _compose_cached_states(
    ACCUM, STATES, STARTS, DECAYS, CACHE, OUT, INITIAL, SEED_ROWS,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    CACHE_ROW: tl.constexpr, CACHE_COL: tl.constexpr,
    ADDITION: tl.constexpr, SEED: tl.constexpr, BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < H * K * V
    h = offset // (K * V)
    k = (offset // V) % K
    v = offset % V
    first = k < 32
    paired_k = tl.where(first, k + 32, k - 32)
    phase = k % 32
    accum = tl.load(ACCUM + offset, valid, other=0).to(tl.float32)
    for i in tl.static_range(len(STATES)):
        if SEED:
            row = tl.load(SEED_ROWS + i).to(tl.int64)
            tl.store(INITIAL + row * H * K * V + offset, accum, valid & (row >= 0))
        start = tl.load(STARTS + i)
        delta = tl.abs(start)
        rotating = valid & (k < 64) & (start != 0)
        x = tl.load(STATES[i] + offset, valid, other=0).to(tl.float32)
        paired = tl.load(
            STATES[i] + h * K * V + paired_k * V + v, rotating, other=0
        ).to(tl.float32)
        cos = tl.load(
            CACHE + delta * CACHE_ROW + phase * CACHE_COL, rotating, other=0
        ).to(tl.float32)
        sin = tl.load(
            CACHE + delta * CACHE_ROW + (phase + 32) * CACHE_COL, rotating, other=0
        ).to(tl.float32)
        sin = tl.where(start < 0, -sin, sin)
        own = x * cos
        other = paired * sin
        rotated = tl.where(first, own - other, own + other)
        state = tl.where((k < 64) & (start != 0), rotated, x)
        if ADDITION:
            accum = accum + state
        else:
            decay = tl.load(DECAYS[i] + h, valid, other=0).to(tl.float32)
            accum = accum * decay + state
    tl.store(OUT + offset, accum, valid)


def compose_cached_states(accum, states, starts, decays, cache, addition,
                          *, initial_states=None, seed_rows=None):
    if (initial_states is None) != (seed_rows is None):
        raise ValueError("initial_states and seed_rows must be provided together")
    output = torch.empty_like(accum)
    _compose_cached_states[(triton.cdiv(accum.numel(), 256),)](
        accum, states, starts, decays, cache, output, initial_states, seed_rows,
        *accum.shape, *cache.stride(), addition, initial_states is not None, 256,
        # Preserve eager Torch's separate product and add/subtract rounding.
        enable_fp_fusion=False,
    )
    return output
