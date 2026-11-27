"""Read and capture raw convolution history for PIC segments."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _gather_history(Cache, Raw, Indices, Offsets, CacheValid, Rows, RawValid, Out,
                        CS: tl.constexpr, CW: tl.constexpr, CD: tl.constexpr,
                        RS: tl.constexpr, RD: tl.constexpr, D: tl.constexpr):
        item = tl.program_id(0).to(tl.int64)
        d = tl.program_id(1) * 256 + tl.arange(0, 256)
        slot, offset, row = tl.load(Indices + item), tl.load(Offsets + item), tl.load(Rows + item)
        cached, raw = tl.load(CacheValid + item), tl.load(RawValid + item)
        bits: tl.constexpr = tl.int16 if Out.dtype.element_ty.primitive_bitwidth == 16 else tl.int32
        old = tl.load(Cache.to(tl.pointer_type(bits)) + slot * CS + offset * CW + d * CD,
                      mask=(d < D) & cached & ~raw, other=0)
        new = tl.load(Raw.to(tl.pointer_type(bits)) + row * RS + d * RD, mask=(d < D) & raw, other=0)
        tl.store(Out.to(tl.pointer_type(bits)) + item * D + d, tl.where(raw, new, old), mask=d < D)


def gather_conv_history(mixed_qkv, tails, cache_read, offsets, input_read, *, layout):
    indices, valid = cache_read
    rows, raw_valid = input_read
    if (triton is not None and mixed_qkv.is_cuda and tails.dtype == mixed_qkv.dtype
            and tails.dtype in (torch.float16, torch.bfloat16, torch.float32)):
        history = mixed_qkv.new_empty((*indices.shape, mixed_qkv.shape[-1]))
        strides = tails.stride() if layout == "kda" else (tails.stride(0), tails.stride(2), tails.stride(1))
        _gather_history[(indices.numel(), triton.cdiv(mixed_qkv.shape[-1], 256))](
            tails, mixed_qkv, indices, offsets, valid, rows, raw_valid, history,
            *strides, *mixed_qkv.stride(), mixed_qkv.shape[-1])
        return history
    history = tails[indices, offsets] if layout == "kda" else tails[indices, :, offsets]
    history = torch.where(valid, history, 0)
    return torch.where(raw_valid, mixed_qkv[rows], history)


def capture_conv_tails(
    *,
    mixed_qkv: torch.Tensor,                    # [seq_len, qkv_dim] pre-conv1d input
    src_rows: torch.Tensor,                     # [num_persist, K-1], batch-prepared safe rows
    valid: torch.Tensor,                        # [num_persist, K-1], excludes dummy rows
    persist_dst_slot: torch.Tensor,             # [num_persist] mamba slots to write
    conv_tails_layer: torch.Tensor | None,
    layout: str = "gdn",                        # "gdn" or "kda"
) -> None:
    """For each persisted (non-last) miss segment, write its last `K-1` raw
    `mixed_qkv` tokens into `conv_tails[dst_slot]`.

    Output layout depends on `layout`:
      - "gdn": [qkv_dim, K-1]  (transposed)
      - "kda": [K-1, qkv_dim]  (no transpose)

    The batch-prepared mask excludes dummy tokens and zero-pads short tails;
    values are still read from this layer's QKV, never shared across layers."""
    if conv_tails_layer is None or persist_dst_slot.numel() == 0:
        return
    K_minus_1 = (
        conv_tails_layer.shape[-2] if layout == "kda" else conv_tails_layer.shape[-1]
    )
    gathered = mixed_qkv.index_select(0, src_rows.reshape(-1)).reshape(
        src_rows.shape[0], K_minus_1, mixed_qkv.shape[-1]
    )                                                                  # [N, K-1, D]
    gathered = torch.where(valid.unsqueeze(-1), gathered, gathered.new_zeros(()))
    if layout == "kda":
        # KDA conv_tails layout is [slot, K-1, D] — no transpose needed.
        conv_tails_layer[persist_dst_slot] = gathered.contiguous()
    else:
        # GDN conv_tails layout is [slot, qkv_dim, K-1] → transpose last two axes.
        conv_tails_layer[persist_dst_slot] = gathered.transpose(1, 2).contiguous()
