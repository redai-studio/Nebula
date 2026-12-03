"""Quantize temporary Q/K/V from the physical KV slots used by long PIC attention."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit(do_not_specialize=['q_rows', 'kv_rows', 'pool_rows', 'q_stride', 'k_stride', 'v_stride'])
    def _indexed_quant(Q, K, V, Slots, Scales, OQ, OK, OV,
                       q_rows, kv_rows, pool_rows, q_stride, k_stride, v_stride,
                       CAST: tl.constexpr):
        tile, kind = tl.program_id(0), tl.program_id(1)
        if (kind == 0 and tile < q_rows) or (kind != 0 and tile * 8 < kv_rows):
            if kind == 0:
                col = tl.arange(0, 4096)
                value = tl.load(Q + tile.to(tl.int64) * q_stride + col).to(tl.float32)
                dest = OQ
                valid = tl.full((4096,), True, tl.int1)
            else:
                row = tile * 8 + tl.arange(0, 8)
                slot = tl.load(Slots + row, mask=row < kv_rows, other=0).to(tl.int64)
                slot = tl.where(slot < 0, slot + pool_rows, slot)
                src = K if kind == 1 else V
                stride = k_stride if kind == 1 else v_stride
                address = slot[:, None] * stride + tl.arange(0, 512)[None, :]
                value = tl.reshape(tl.load(src + address, mask=row[:, None] < kv_rows, other=0), (4096,)).to(tl.float32)
                dest = OK if kind == 1 else OV
                valid = tl.reshape(tl.broadcast_to(row[:, None] < kv_rows, (8, 512)), (4096,))
            if CAST:
                inv = tl.div_rn(1., tl.load(Scales + kind))
                # Native fmaxf(fminf(x, 448), -448) also yields +448 for zero scale (0 * inf).
                value = tl.maximum(tl.minimum(value * inv, 448.), -448.)
                tl.store(dest + tile.to(tl.int64) * 4096 + tl.arange(0, 4096), value, mask=valid)
            else:
                xmax = tl.max(tl.abs(value), 0)
                tl.atomic_max(Scales + kind, tl.div_rn(xmax, 448.), sem='relaxed')


def _native_fp8_qkv(q, keys, values, slots):
    from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

    tensors = (q, keys[slots], values[slots])
    quantized = [scaled_fp8_quant(t.flatten(0, 1)) for t in tensors]
    return tuple(v.view(t.shape) for (v, _), t in zip(quantized, tensors)), tuple(s for _, s in quantized)


def prepare_fp8_qkv(q, keys, values, slots):
    if not (triton is not None and q.device.type == 'cuda'
            and q.device == keys.device == values.device == slots.device
            and q.dtype == keys.dtype == values.dtype == torch.bfloat16
            and q.shape[1:] == (32, 128) and keys.shape[1:] == (4, 128) and keys.shape == values.shape
            and q.stride()[1:] == keys.stride()[1:] == values.stride()[1:] == (128, 1)
            and slots.ndim == 1 and slots.stride(0) == 1 and slots.dtype in (torch.int32, torch.int64)):
        return _native_fp8_qkv(q, keys, values, slots)

    kv_rows = slots.numel()
    kv_shape = (kv_rows, 4, 128)
    outputs = tuple(torch.empty(s, dtype=torch.float8_e4m3fn, device=q.device) for s in (q.shape, kv_shape, kv_shape))
    scales = torch.zeros(3, dtype=torch.float32, device=q.device)
    grid = (max(q.shape[0], triton.cdiv(kv_rows, 8)), 3)
    args = (q, keys, values, slots, scales, *outputs, q.shape[0], kv_rows,
            keys.shape[0], q.stride(0), keys.stride(0), values.stride(0))
    _indexed_quant[grid](*args, False, num_warps=8)
    _indexed_quant[grid](*args, True, num_warps=8)
    return outputs, scales.split(1)
