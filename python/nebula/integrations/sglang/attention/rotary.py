"""PIC rotary arithmetic and indexed warm-cache restoration."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rope(X, C, S, O, TOTAL, HEADS: tl.constexpr, DIM: tl.constexpr,
          X0: tl.constexpr, X1: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr,
          S0: tl.constexpr, S1: tl.constexpr, NEOX: tl.constexpr, BLOCK: tl.constexpr,
          SOURCE=None, DESTINATION=None, VALUE=None, ROTARY_DIM: tl.constexpr=0,
          VALUE_DIM: tl.constexpr=0, COPY: tl.constexpr=False,
          KEY_DIM: tl.constexpr=0, V0: tl.constexpr=0, V1: tl.constexpr=0,
          KEY_LAYERS=None, VALUE_LAYERS=None):
    if KEY_LAYERS is not None:
        layer = tl.program_id(1)
        X = tl.load(KEY_LAYERS + layer).to(tl.pointer_type(X.dtype.element_ty))
        O = X
        VALUE = tl.load(VALUE_LAYERS + layer).to(tl.pointer_type(VALUE.dtype.element_ty))
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < TOTAL
    token, head, lane = i // (HEADS * DIM), i // DIM % HEADS, i % DIM
    if COPY:
        source = tl.load(SOURCE + token, valid, 0).to(tl.int64)
        destination = tl.load(DESTINATION + token, valid, 0).to(tl.int64)
        rotary = ROTARY_DIM
        key_valid = valid & (lane < KEY_DIM)
    else:
        source = token
        rotary = DIM
        key_valid = valid
    rotating = key_valid & (lane < rotary)
    if NEOX:
        first = lane < rotary // 2
        mate = tl.where(first, lane + rotary // 2, lane - rotary // 2)
        freq = lane % (rotary // 2)
    else:
        first = lane % 2 == 0
        mate = lane ^ 1
        freq = lane // 2
    raw = tl.load(X + source * X0 + head * X1 + lane, key_valid, 0)
    x = raw.to(tl.float32)
    other = tl.load(X + source * X0 + head * X1 + mate, rotating, 0).to(tl.float32)
    dtype = X.dtype.element_ty
    cos = tl.load(C + token * C0 + freq * C1, rotating, 0).to(dtype).to(tl.float32)
    sin = tl.load(S + token * S0 + freq * S1, rotating, 0).to(dtype).to(tl.float32)
    # Eager BF16/FP16 rounds each multiply before the add/subtract.
    a = (x * cos).to(dtype).to(tl.float32)
    b = (other * sin).to(dtype).to(tl.float32)
    out = tl.where(first, a - b, a + b)
    if COPY:
        target = O + destination * X0 + head * X1 + lane
        tl.store(target, out, rotating)
        tl.store(target, raw, key_valid & ~rotating)
        value = tl.load(VALUE + source * V0 + head * V1 + lane, valid & (lane < VALUE_DIM), 0)
        tl.store(VALUE + destination * V0 + head * V1 + lane, value, valid & (lane < VALUE_DIM))
    else:
        tl.store(O + i, out, valid)


def apply_rope(x, cos, sin, neox):
    if not (x.is_cuda and x.ndim == 3 and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and x.stride(-1) == 1 and 0 < x.shape[-1] <= 256 and x.shape[-1] % 2 == 0
            and cos.ndim == sin.ndim == 2 and cos.shape == sin.shape == (x.shape[0], x.shape[-1] // 2)
            and cos.device == sin.device == x.device
            and cos.dtype in (torch.bfloat16, torch.float16, torch.float32) and sin.dtype == cos.dtype):
        return None
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.numel():
        _rope[(triton.cdiv(x.numel(), 256),)](
            x, cos, sin, out, x.numel(), x.shape[1], x.shape[2],
            x.stride(0), x.stride(1), cos.stride(0), cos.stride(1), sin.stride(0), sin.stride(1),
            neox, 256, enable_fp_fusion=False,
        )
    return out


def copy_rope_kv(k, v, source, destination, cos, sin, neox, *, layer_ptrs=None):
    """Restore owned warm slots; destinations must be unique and disjoint from sources."""
    if not (k.is_cuda and k.ndim == v.ndim == 3
            and all(t.stride(-1) == 1 and t.stride(1) >= t.shape[-1]
                    and t.stride(0) >= (t.shape[1]-1)*t.stride(1)+t.shape[-1] for t in (k,v))
            and k.shape[:2] == v.shape[:2] and k.device == v.device and k.dtype == v.dtype
            and k.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and 0 < k.shape[-1] <= 256 and 0 < v.shape[-1] <= 512
            and source.ndim == destination.ndim == 1 and source.shape == destination.shape
            and source.is_contiguous() and destination.is_contiguous()
            and source.dtype in (torch.int32, torch.int64) and destination.dtype in (torch.int32, torch.int64)
            and source.device == destination.device == k.device
            and cos.ndim == sin.ndim == 2 and cos.shape == sin.shape
            and cos.shape[0] == source.numel() and 0 < cos.shape[1]*2 <= min(k.shape[-1],256)
            and cos.device == sin.device == k.device
            and cos.dtype in (torch.bfloat16, torch.float16, torch.float32) and sin.dtype == cos.dtype):
        return False
    if layer_ptrs is not None and not (
        len(layer_ptrs) == 2 and all(p.ndim == 1 and p.is_contiguous()
            and p.dtype == torch.uint64 and p.device == k.device for p in layer_ptrs)
        and layer_ptrs[0].numel() == layer_ptrs[1].numel() > 0
    ):
        return False
    from sglang.srt.utils.async_probe import maybe_detect_oob

    maybe_detect_oob(source,0,k.shape[0],"PIC RoPE source")
    maybe_detect_oob(destination,0,k.shape[0],"PIC RoPE destination")
    total = source.numel() * k.shape[1] * max(k.shape[2],v.shape[2])
    if total:
        grid = ((triton.cdiv(total,256),) if layer_ptrs is None
                else (triton.cdiv(total,256), layer_ptrs[0].numel()))
        _rope[grid](
            k,cos,sin,k,total,k.shape[1],max(k.shape[2],v.shape[2]),
            k.stride(0),k.stride(1),cos.stride(0),cos.stride(1),sin.stride(0),sin.stride(1),
            neox,256,SOURCE=source,DESTINATION=destination,VALUE=v,ROTARY_DIM=cos.shape[1]*2,
            VALUE_DIM=v.shape[2],COPY=True,KEY_DIM=k.shape[2],V0=v.stride(0),V1=v.stride(1),
            KEY_LAYERS=None if layer_ptrs is None else layer_ptrs[0],
            VALUE_LAYERS=None if layer_ptrs is None else layer_ptrs[1],
            enable_fp_fusion=False)
    return True
