"""PIC arithmetic fusion must retain eager per-multiply BF16/FP16 rounding."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="PIC rotary requires CUDA")


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('cache_dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('neox', [True, False])
@pytest.mark.parametrize('inverse', [True, False])
@pytest.mark.parametrize('width,rotary', [(128, 128), (80, 64)])
def test_rotary_matches_eager_bits(dtype, cache_dtype, neox, inverse, width, rotary):
    from nebula.integrations.sglang.attention.rotary import apply_rope
    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb

    torch.manual_seed(731)
    k = torch.randn(31, 8, width, device='cuda', dtype=dtype) * 3
    slots = torch.tensor([7, 4, 4, 19, 0, 30, 21], device='cuda')
    positions = torch.tensor([3, 11, 0, 29, 17, 2, 6], device='cuda')
    cache = torch.randn(32, rotary, device='cuda', dtype=cache_dtype)
    cos, sin = cache.index_select(0, positions).chunk(2, dim=-1)
    if inverse:
        sin = -sin
    x = k[slots][..., :rotary]
    expected = apply_rotary_emb(x, cos, sin, neox)
    actual = apply_rope(x, cos, sin, neox)
    assert actual is not None
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_rotary_declines_unsupported_dtype_and_layout():
    from nebula.integrations.sglang.attention.rotary import apply_rope

    x = torch.ones(2, 8, 128, device='cuda', dtype=torch.float64)
    cache = torch.ones(2, 64, device='cuda')
    assert apply_rope(x, cache, cache, True) is None
    x = x.float().transpose(1, 2).contiguous().transpose(1, 2)
    assert apply_rope(x, cache, cache, True) is None


def test_rotary_reuses_compilation_across_token_counts():
    from nebula.integrations.sglang.attention.rotary import _rope, apply_rope
    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb

    torch.manual_seed(731)
    compiled = None
    for tokens in (1, 3, 17, 127):
        x = torch.randn(tokens, 8, 128, device='cuda', dtype=torch.bfloat16)
        cache = torch.randn(tokens, 128, device='cuda', dtype=torch.float32)
        cos, sin = cache.chunk(2, dim=-1)
        actual = apply_rope(x, cos, sin, True)
        expected = apply_rotary_emb(x, cos, sin, True)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        variants = len(_rope.device_caches[torch.cuda.current_device()][0])
        if compiled is None:
            compiled = variants
        assert variants == compiled, 'Token count must not specialize the rotary kernel'


def test_mla_rotary_matches_eager_bits_across_token_counts():
    """DeepSeek KPE uses BF16 head1/64 with an FP32 interleaved rotary table."""
    from nebula.integrations.sglang.attention.rotary import _rope, apply_rope
    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb

    torch.manual_seed(731)
    compiled = None
    for tokens in (1, 14, 415, 11358, 11773):
        x = torch.randn(tokens, 1, 64, device='cuda', dtype=torch.bfloat16) * 3
        cache = torch.randn(tokens, 64, device='cuda', dtype=torch.float32)
        cos, sin = cache.chunk(2, dim=-1)
        for inverse in (False, True):
            sine = -sin if inverse else sin
            actual = apply_rope(x, cos, sine, False)
            expected = apply_rotary_emb(x, cos, sine, False)
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        variants = len(_rope.device_caches[torch.cuda.current_device()][0])
        if compiled is None:
            compiled = variants
        assert variants == compiled, 'Token count must not specialize the rotary kernel'


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('cache_dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('neox', [True, False])
@pytest.mark.parametrize('width,rotary,value_width', [(128,128,128), (80,64,96), (128,64,64), (64,64,512)])
def test_indexed_rotary_kv_copy_preserves_pool_bits(dtype, cache_dtype, neox, width, rotary, value_width):
    from nebula.integrations.sglang.attention.rotary import copy_rope_kv
    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb

    torch.manual_seed(731)
    if value_width == 512:
        raw = torch.randn(41, 1, 576, device='cuda', dtype=dtype) * 3
        k, v = raw[..., 512:], raw[..., :512]
    else:
        k = torch.randn(41, 3, width, device='cuda', dtype=dtype) * 3
        v = torch.randn(41, 3, value_width, device='cuda', dtype=dtype)
    bits = ([0x7fc01234,0x80000000,0,0xffc00123] if dtype == torch.float32 else
            ([0x7fc1,0x8000,0,0xffc2] if dtype == torch.bfloat16 else [0x7e01,0x8000,0,0xfe02]))
    payload = torch.tensor(bits,device='cuda',dtype=torch.uint32 if dtype == torch.float32 else torch.uint16).view(dtype)
    v[:,:,:4] = payload
    v[:,:,-4:] = payload
    k[2,:,:4] = payload  # Untargeted slot: preserve raw NaN payloads and signed zero.
    if width > rotary:
        k[:,:,rotary:rotary+4] = payload
    source = torch.tensor([7,4,4,19,0,30,21], device='cuda')
    destination = torch.tensor([1,3,6,8,11,12,14], device='cuda')
    cache = torch.randn(7, rotary, device='cuda', dtype=cache_dtype)
    cos, sin = cache.chunk(2, dim=-1)
    expected_k, expected_v = k.clone(), v.clone()
    expected_k[destination] = torch.cat((
        apply_rotary_emb(k[source][...,:rotary],cos,sin,neox),k[source][...,rotary:]),dim=-1)
    expected_v[destination] = v[source]
    assert copy_rope_kv(k,v,source,destination,cos,sin,neox)
    assert torch.equal(k.view(torch.uint8),expected_k.view(torch.uint8))
    assert torch.equal(v.view(torch.uint8),expected_v.view(torch.uint8))


def test_indexed_rotary_kv_copy_declines_unsupported_layout_without_writing():
    from nebula.integrations.sglang.attention.rotary import copy_rope_kv

    k = torch.randn(4, 2, 128, device='cuda')
    v = torch.randn_like(k)
    source = torch.tensor([0,1],device='cuda')
    destination = torch.tensor([2,3],device='cuda')
    cache = torch.ones(2,64,device='cuda')
    saved = (k.clone(),v.clone())
    assert not copy_rope_kv(k.transpose(1,2),v,source,destination,cache,cache,True)
    assert not copy_rope_kv(k,v.double(),source,destination,cache,cache,True)
    assert not copy_rope_kv(k.as_strided(k.shape,(255,128,1)),v,source,destination,cache,cache,True)
    assert not copy_rope_kv(k.as_strided(k.shape,(256,64,1)),v,source,destination,cache,cache,True)
    assert not copy_rope_kv(k,v,source[::2],destination,cache,cache,True)
    assert torch.equal(k,saved[0]) and torch.equal(v,saved[1])


def test_indexed_rotary_reuses_compilation_and_empty_input_is_noop():
    from nebula.integrations.sglang.attention.rotary import _rope, copy_rope_kv
    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb

    k = torch.randn(256,8,128,device='cuda',dtype=torch.bfloat16)
    v = torch.randn_like(k)
    source = torch.arange(128,device='cuda',dtype=torch.int32)
    destination = source + 128
    cache = torch.randn(128,128,device='cuda')
    compiled = None
    for tokens in (0,1,3,17,127):
        cos,sin=cache[:tokens].chunk(2,dim=-1)
        expected_k,expected_v=k.clone(),v.clone()
        expected_k[destination[:tokens]]=apply_rotary_emb(k[source[:tokens]],cos,sin,True)
        expected_v[destination[:tokens]]=v[source[:tokens]]
        assert copy_rope_kv(k,v,source[:tokens],destination[:tokens],cos,sin,True)
        assert torch.equal(k.view(torch.uint8),expected_k.view(torch.uint8))
        assert torch.equal(v.view(torch.uint8),expected_v.view(torch.uint8))
        if tokens:
            variants=len(_rope.device_caches[torch.cuda.current_device()][0])
            if compiled is None:compiled=variants
            assert variants==compiled, 'Token count must not specialize indexed rotary copies'


@pytest.mark.parametrize("dtype,neox,kdim,vdim,rotary", [
    (torch.bfloat16, True, 64, 96, 32),
    (torch.float32, False, 96, 32, 64),
])
def test_three_layers_match_indexed_bytes(dtype, neox, kdim, vdim, rotary):
    from nebula.integrations.sglang.attention.rotary import copy_rope_kv
    torch.manual_seed(884)
    keys = [torch.randn(32, 2, kdim, device="cuda", dtype=dtype) for _ in range(3)]
    values = [torch.randn(32, 2, vdim, device="cuda", dtype=dtype) for _ in range(3)]
    expected = [(k.clone(), v.clone()) for k, v in zip(keys, values)]
    source = torch.tensor([1, 3, 5, 7], device="cuda", dtype=torch.int64)
    target = torch.tensor([16, 18, 20, 22], device="cuda", dtype=torch.int64)
    angles = torch.randn(4, rotary // 2, device="cuda")
    cos, sin = angles.cos(), angles.sin()
    for k, v in expected:
        assert copy_rope_kv(k, v, source, target, cos, sin, neox)
    ptrs = tuple(torch.tensor([t.data_ptr() for t in tensors], device="cuda", dtype=torch.uint64)
                 for tensors in (keys, values))
    assert copy_rope_kv(keys[0], values[0], source, target, cos, sin, neox, layer_ptrs=ptrs)
    for k, v, (want_k, want_v) in zip(keys, values, expected):
        assert torch.equal(k.view(torch.uint8), want_k.view(torch.uint8))
        assert torch.equal(v.view(torch.uint8), want_v.view(torch.uint8))
    # Invalid descriptor metadata must return before any pointer-table launch.
    before = keys[0].clone(), values[0].clone()
    for bad in ((ptrs[0], ptrs[1][:2]), (ptrs[0].to(torch.int64), ptrs[1])):
        assert not copy_rope_kv(keys[0], values[0], source, target, cos, sin, neox, layer_ptrs=bad)
    assert torch.equal(keys[0].view(torch.uint8), before[0].view(torch.uint8))
    assert torch.equal(values[0].view(torch.uint8), before[1].view(torch.uint8))
