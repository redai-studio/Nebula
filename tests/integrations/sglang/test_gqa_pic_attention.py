from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from nebula.algorithms.interface import FullAttentionPIC
from nebula.algorithms.hypic import HYPICSetting
from nebula.integrations.sglang.attention.flashattention import (
    FlashAttentionPICBackend as FlashAttentionBackend, FlashAttentionPICMetadata,
    _pic_rotate,
)
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend as NativeFlashAttentionBackend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from nebula.integrations.sglang.execution.segment_forward import SegmentForward, SegmentWork


def init_metadata(backend, slots, rows, *, positions=None, out_cache_loc=None, correction="range", settings=None, **state):
    backend.num_splits = 0
    backend.req_to_token_pool = SimpleNamespace(req_to_token=slots[None, :])
    req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0), pic_hit_segments=[],
                          pic_owned_hit_slots={}, pic_segment_entries={})
    req.__dict__.update(state)
    if positions is None:
        positions = tuple(pos for _, _, _, _, real in rows for pos in real)
    if out_cache_loc is None:
        out_cache_loc = slots[list(positions)]
    works, cursor = [], 0
    for kind, span, role, dummy, real in rows:
        end = cursor + dummy + len(real)
        works.append(SegmentWork(0, span, role, kind == "compile", kind, cursor,
                                 cursor + dummy, end, real))
        cursor = end
    plan = SegmentForward(torch.zeros(len(positions), dtype=torch.long, device=out_cache_loc.device),
                          torch.tensor(positions, device=out_cache_loc.device),
                          out_cache_loc, [len(positions)], works)
    if settings is None:
        settings = SimpleNamespace(position_correction=True, correction_kind=correction)
    batch = SimpleNamespace(
        seq_lens=torch.tensor([len(slots)], device=out_cache_loc.device), seq_lens_cpu=torch.tensor([len(slots)]),
        batch_size=1, forward_mode=ForwardMode.EXTEND, out_cache_loc=out_cache_loc,
        pic_reqs=[req], pic_segment_forward=plan,
        pic_algorithm=Mock(spec=FullAttentionPIC, settings=settings),
    )
    backend.init_forward_metadata(batch)
    return batch


def link(span, positions, role="global"):
    return "link", span, role, 0, tuple(positions)


def reference_attention(q, k, v, softmax_scale, cu_seqlens_q=None, cu_seqlens_k=None, **kwargs):
    if cu_seqlens_q is not None:
        q_offsets, k_offsets = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
        used = kwargs.get('seqused_k')
        k_ends = k_offsets[1:] if used is None else [start + length for start, length in zip(k_offsets, used.tolist())]
        return torch.cat([
            reference_attention(q[q_start:q_end], k[k_start:k_end], v[k_start:k_end], softmax_scale)
            for q_start, q_end, k_start, k_end in zip(q_offsets, q_offsets[1:], k_offsets, k_ends)
        ])
    # Bottom-right causal mask for queries following a cached prefix.
    heads = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(heads, 1), v.repeat_interleave(heads, 1)
    scores = torch.einsum('qhd,khd->hqk', q, k) * softmax_scale
    mask = torch.arange(k.shape[0], device=q.device)[None, :] > (
        torch.arange(q.shape[0], device=q.device)[:, None] + k.shape[0] - q.shape[0]
    )
    scores.masked_fill_(mask, float('-inf'))
    return torch.einsum('hqk,khd->qhd', scores.softmax(-1), v)


@pytest.mark.parametrize('save_kv_cache', [False, True])
@pytest.mark.parametrize('rotary_dim', [2, 4])
def test_gqa_pic_public_write_and_moved_segment_reuse(save_kv_cache, rotary_dim):
    torch.manual_seed(1)
    angles = torch.arange(16)[:, None] * torch.tensor([0.3, 0.07])[:rotary_dim // 2]
    rope = SimpleNamespace(cos_sin_cache=torch.cat([angles.cos(), angles.sin()], -1), is_neox_style=True)
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, tp_k_head_num=2,
                            v_head_dim=4, head_dim=4, scaling=0.5,
                            k_scale=None, v_scale=None, rotary_emb=rope, logit_cap=0.0,
                            sliding_window_size=-1)
    kbuf, vbuf = torch.zeros(32, 2, 4), torch.zeros(32, 2, 4)
    def write(layer, slots, k, v, *args):
        kbuf[slots], vbuf[slots] = k, v
    pool = SimpleNamespace(set_kv_buffer=write, get_kv_buffer=lambda layer_id: (kbuf, vbuf))
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    backend.num_splits = 0
    backend.token_to_kv_pool = pool
    backend.flash_attn_varlen_func = Mock(side_effect=reference_attention)
    batch = init_metadata(
        backend, torch.arange(6),
        [("compile", (2, 5), "chunk", 1, (2, 3, 4)), link((5, 6), (5,), "query")],
        positions=(0, 1, 2, 3, 5), out_cache_loc=torch.tensor([20, 10, 11, 12, 5]),
        pic_miss_segment_slots={(2, 5): (torch.arange(2, 5), torch.arange(10, 13), None)},
    )
    assert backend.pic_forward_metadata.pic_gqa_page_table is None  # Cold segments retain isolated snapshots.
    raw_k, raw_v = torch.randn(8, 2, 4), torch.randn(8, 2, 4)
    full_k = _pic_rotate(raw_k, rope, torch.arange(8))
    kbuf[:2], vbuf[:2] = full_k[:2], raw_v[:2]
    local_k = _pic_rotate(raw_k[[0, 2, 3, 4]], rope, torch.arange(4))
    local_v = raw_v[[0, 2, 3, 4]]
    fresh_k, fresh_v = torch.cat([local_k, full_k[5:6]]), torch.cat([local_v, raw_v[5:6]])
    q = torch.randn(5, 4, 4)
    if not save_kv_cache:
        write(layer, batch.out_cache_loc, fresh_k, fresh_v)
    result = backend.forward_extend(q, fresh_k, fresh_v, layer, batch, save_kv_cache)
    assert backend.flash_attn_varlen_func.call_args.kwargs['num_splits'] == backend.num_splits
    expected = torch.cat([reference_attention(q[:4], local_k, local_v, 0.5),
                          reference_attention(q[4:], full_k[:6], raw_v[:6], 0.5)])
    torch.testing.assert_close(result.view_as(q), expected)
    public = kbuf[10:13].clone()
    torch.testing.assert_close(public, _pic_rotate(raw_k[2:5], rope, torch.arange(3)))

    # Reuse the same document after a different prefix; no fresh document rows.
    kbuf[6:8], vbuf[6:8] = full_k[2:4], raw_v[2:4]
    moved_k = _pic_rotate(raw_k[2:5], rope, torch.arange(4, 7))
    batch = init_metadata(
        backend, torch.tensor([0, 1, 6, 7, 8, 9, 13, 14]), [link((7, 8), (7,), "query")],
        pic_hit_segments=[(4, 7, b"doc")], pic_owned_hit_slots={(4, 7): torch.tensor([8, 9, 13])},
        pic_segment_entries={b"doc": SimpleNamespace(full_kv_slots=torch.arange(10, 13))},
    )
    meta = backend.pic_forward_metadata
    q = torch.randn(1, 4, 4)
    if not save_kv_cache:
        write(layer, batch.out_cache_loc, full_k[7:], raw_v[7:])
    result = backend.forward_extend(q, full_k[7:], raw_v[7:], layer, batch, save_kv_cache)
    torch.testing.assert_close(kbuf[meta.pic_hit_priv], moved_k)
    torch.testing.assert_close(kbuf[10:13], public)
    expected_k = torch.cat([full_k[:4], moved_k, full_k[7:]])
    expected_v = torch.cat([raw_v[:4], raw_v[2:5], raw_v[7:]])
    torch.testing.assert_close(result.view_as(q), reference_attention(q, expected_k, expected_v, 0.5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('rotary_dim', [2,4])
def test_gqa_indexed_copy_restores_warm_slots_and_keeps_cold_snapshot(rotary_dim):
    from nebula.integrations.sglang.attention.rotary import copy_rope_kv

    with torch.device('cuda'), patch('nebula.integrations.sglang.attention.rotary.copy_rope_kv', wraps=copy_rope_kv) as restore:
        test_gqa_pic_public_write_and_moved_segment_reuse(True,rotary_dim)
    assert restore.call_count == 2


def test_naive_gqa_reuses_unrotated_kv_without_correction():
    from nebula.algorithms.naive import NaiveSetting

    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    kbuf, vbuf = torch.randn(16, 2, 4), torch.randn(16, 2, 4)
    public_k, public_v = kbuf[10:13].clone(), vbuf[10:13].clone()
    # Physical allocation already copies uncorrected warm KV to owned slots.
    kbuf[2:5], vbuf[2:5] = public_k, public_v
    pool = SimpleNamespace(get_kv_buffer=lambda _: (kbuf, vbuf),
        set_kv_buffer=lambda layer, slots, k, v, *args: (kbuf.__setitem__(slots, k), vbuf.__setitem__(slots, v)))
    backend.token_to_kv_pool = pool
    backend.flash_attn_varlen_func = Mock(side_effect=reference_attention)
    batch = init_metadata(backend, torch.arange(6), [link((5, 6), (5,), 'query')],
        settings=NaiveSetting(), pic_hit_segments=[(2, 5, b'doc')],
        pic_owned_hit_slots={(2, 5): torch.arange(2, 5)},
        pic_segment_entries={b'doc': SimpleNamespace(full_kv_slots=torch.arange(10, 13))})
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, tp_k_head_num=2,
        v_head_dim=4, head_dim=4, scaling=.5, k_scale=None, v_scale=None,
        logit_cap=0., sliding_window_size=-1)
    q = torch.randn(1, 4, 4)
    expected = reference_attention(q, kbuf[:6], vbuf[:6], .5)
    with patch('nebula.integrations.sglang.attention.flashattention._pic_rotate',
               side_effect=AssertionError('Naive must not correct RoPE')):
        actual = backend.forward_extend(q, kbuf[5:6].clone(), vbuf[5:6].clone(), layer, batch, True)
    torch.testing.assert_close(actual.view_as(q), expected)
    assert torch.equal(kbuf[2:5], public_k) and torch.equal(vbuf[2:5], public_v)


@pytest.mark.parametrize('rope', [False, True])
def test_kimi_nope_mla_copies_public_and_hit_kv_without_rotation(rope):
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    latent, keys = torch.randn(24, 1, 3), torch.randn(24, 1, 4)
    original_latent, original_keys = latent.clone(), keys.clone()
    def write(layer, slots, c, k):
        latent[slots], keys[slots] = c, k
    backend.token_to_kv_pool = SimpleNamespace(
        get_mla_kv_buffer=lambda layer, slots, dtype: (latent[slots], keys[slots]),
        set_mla_kv_buffer=write)
    backend.pic_forward_metadata = SimpleNamespace(
        pic_pub_source_slot=torch.tensor([10, 11]), pic_pub_target_slot=torch.tensor([12, 13]),
        pic_pub_seg_start_pos=torch.tensor([2, 2]), pic_hit_may_alias=False,
        pic_hit_pub=torch.tensor([14, 15]), pic_hit_priv=torch.tensor([16, 17]),
        pic_hit_new_pos=torch.tensor([5, 5]))
    batch = SimpleNamespace(pic_algorithm=SimpleNamespace(settings=HYPICSetting(
        position_correction=rope, recompute_tokens=0)))
    backend._prepare_pic_mla_kv(torch.empty(1, 2, 4), SimpleNamespace(rotary_emb=None), batch)
    original_latent[12:14], original_keys[12:14] = original_latent[10:12], original_keys[10:12]
    original_latent[16:18], original_keys[16:18] = original_latent[14:16], original_keys[14:16]
    assert torch.equal(latent, original_latent) and torch.equal(keys, original_keys)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dummy', [0, 1])
@pytest.mark.parametrize('rotary_dim', [2, 4])
@pytest.mark.parametrize('public', [False, True])
def test_mixed_indexed_restore_is_byte_exact_to_existing_copy(dummy, rotary_dim, public):
    from nebula.integrations.sglang.attention.rotary import copy_rope_kv

    with torch.device('cuda'):
        torch.manual_seed(17)
        angles = torch.arange(16)[:, None] * torch.tensor([.3, .07])[:rotary_dim // 2]
        rope = SimpleNamespace(cos_sin_cache=torch.cat([angles.cos(), angles.sin()], -1), is_neox_style=True)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, tp_k_head_num=2,
            v_head_dim=4, head_dim=4, scaling=.5, k_scale=None, v_scale=None,
            rotary_emb=rope, logit_cap=0., sliding_window_size=-1)
        raw_k, raw_v = (torch.randn(9, 2, 4, dtype=torch.bfloat16) for _ in range(2))
        original_k, original_v = (torch.randn(40, 2, 4, dtype=torch.bfloat16) for _ in range(2))
        original_k[:2] = _pic_rotate(raw_k[:2], rope, torch.arange(2))
        original_v[:2] = raw_v[:2]
        original_k[30:32] = _pic_rotate(raw_k[2:4], rope, torch.arange(2))
        original_v[30:32] = raw_v[2:4]
        cold_k = torch.cat([raw_k[8:9], raw_k[4:7]]) if dummy else raw_k[4:7]
        cold_v = torch.cat([raw_v[8:9], raw_v[4:7]]) if dummy else raw_v[4:7]
        fresh_k = torch.cat([_pic_rotate(cold_k, rope, torch.arange(3+dummy)),
                             _pic_rotate(raw_k[7:8], rope, torch.tensor([7]))])
        fresh_v = torch.cat([cold_v, raw_v[7:8]])
        q = torch.randn(4+dummy, 4, 4, dtype=torch.bfloat16)
        results = []
        for previous in (True, False):
            kbuf, vbuf = original_k.clone(), original_v.clone()
            def write(layer, slots, k, v, *args):
                kbuf[slots], vbuf[slots] = k, v
            backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
            backend.use_mla = False
            backend.token_to_kv_pool = SimpleNamespace(set_kv_buffer=write, get_kv_buffer=lambda _: (kbuf, vbuf))
            backend.flash_attn_varlen_func = reference_attention
            out_slots = ([25] if dummy else []) + (list(range(20,23)) if public else [4,5,6]) + [7]
            batch = init_metadata(backend, torch.arange(8),
                [('compile', (4,7), 'chunk', dummy, (4,5,6)), link((7,8), (7,), 'query')],
                positions=tuple(range(3+dummy))+(7,), out_cache_loc=torch.tensor(out_slots),
                pic_miss_segment_slots={(4,7): (torch.arange(4,7), torch.arange(20,23) if public else None, None)},
                pic_hit_segments=[(2,4,b'warm')], pic_owned_hit_slots={(2,4): torch.arange(2,4)},
                pic_segment_entries={b'warm': SimpleNamespace(full_kv_slots=torch.arange(30,32))})
            if previous:
                backend.pic_forward_metadata.pic_hit_may_alias = True
            with patch('nebula.integrations.sglang.attention.rotary.copy_rope_kv', wraps=copy_rope_kv) as restore:
                output = backend.forward_extend(q, fresh_k, fresh_v, layer, batch, True)
            assert restore.call_count == int(public and not previous)
            untouched = torch.tensor(sorted(set(range(40)) - set(out_slots) - {2,3,4,5,6}))
            assert torch.equal(kbuf[untouched], original_k[untouched])
            assert torch.equal(vbuf[untouched], original_v[untouched])
            results.append((output, kbuf, vbuf))
        for old, new in zip(*results):
            assert torch.equal(old, new)


@pytest.mark.parametrize('public,recomputed,may_alias', [
    (True, (), False), (False, (), True), (False, (2, 3, 4), False),
])
def test_only_actual_cold_private_copies_block_indexed_restore(public, recomputed, may_alias):
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    rows = [('compile', (2, 5), 'chunk', 0, (2, 3, 4))]
    if recomputed:
        rows.append(link((2, 5), recomputed))
    rows.append(link((5, 6), (5,), 'query'))
    out_cache_loc = torch.tensor([10, 11, 12, *recomputed, 5]) if public else None
    init_metadata(backend, torch.arange(6), rows, out_cache_loc=out_cache_loc,
        pic_miss_segment_slots={(2, 5): (torch.arange(2, 5), torch.arange(10, 13) if public else None, None)})
    assert backend.pic_forward_metadata.pic_hit_may_alias is may_alias


@pytest.mark.parametrize("mode", ["scatter", "regular", "link", "unified"])
def test_epic_scatter_skips_only_unused_private_kv(mode):
    from nebula.algorithms.epic import EPICSetting

    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    backend._model_runner = SimpleNamespace(server_args=SimpleNamespace(
        disaggregation_mode="null" if mode == "unified" else "prefill"))
    private, public = torch.arange(3), torch.arange(10, 13)
    rows = [("compile", (0, 3), "chunk", 0, (0, 1, 2))]
    out = public
    if mode == "link":
        rows.append(link((0, 3), (0,)))
        out = torch.cat([out, private[:1]])
    init_metadata(backend, private, rows, out_cache_loc=out, origin_input_ids=[1, 2, 3],
                  settings=EPICSetting(recompute_tokens=int(mode == "link")),
                  pic_scatter_single_seg=mode != "regular",
                  pic_miss_segment_slots={(0, 3): (private, public, None)})
    meta = backend.pic_forward_metadata
    assert meta.pic_local_kv_slots.tolist() == public.tolist()
    if mode == "scatter":
        assert meta.pic_hit_priv is meta.pic_hit_pub is None
    else:
        assert meta.pic_hit_priv.tolist() == private[int(mode == "link"):].tolist()


@pytest.mark.parametrize('mode', ['eligible', 'dummy', 'content', 'budget', 'public_normalization', 'alias', 'mamba'])
def test_cold_local_paged_requires_unchanged_public_context(mode):
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    private, public = torch.arange(2, 5), torch.arange(10, 13)
    dummy = int(mode == 'public_normalization')
    settings = HYPICSetting(recompute_tokens=int(mode == 'budget'),
        dummy_tokens=int(mode == 'dummy'), dummy_content='sys' if mode == 'content' else None)
    batch = init_metadata(backend, torch.arange(6),
        [('compile', (2, 5), 'chunk', dummy, (2, 3, 4)), link((5, 6), (5,), 'query')],
        positions=tuple(range(3 + dummy)) + (5,), settings=settings,
        out_cache_loc=torch.tensor(([20] if dummy else []) +
                                  (private.tolist() if mode == 'alias' else public.tolist()) + [5]),
        pic_miss_segment_slots={(2, 5): (private, None if mode == 'alias' else public, None)})
    if mode == 'mamba':
        backend.req_to_token_pool.mamba_allocator = object()
        backend.init_forward_metadata(batch)
    meta = backend.pic_forward_metadata
    assert (meta.pic_gqa_page_table is not None) == (mode == 'eligible')
    if mode == 'eligible':
        assert meta.pic_gqa_page_table.tolist() == [[10, 11, 12, 0, 0, 0], [0, 1, 2, 3, 4, 5]]
        assert meta.pic_cache_seqlens.tolist() == [3, 6]
        assert meta.pic_cu_seqlens_q.tolist() == [0, 3, 4]
    elif mode == 'public_normalization':
        # Phase A changes local public K even though the private copy cannot alias it.
        assert meta.pic_pub_source_slot is not None and not meta.pic_hit_may_alias
    elif mode == 'alias':
        assert meta.pic_hit_may_alias


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("positions", [(0, 1, 2, 3, 4, 5), (5,), (1, 2, 5), (1, 3, 5)])
def test_gqa_paged_read_preserves_independent_query_groups(positions, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for native paged attention")
    torch.manual_seed(7)
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    slots = torch.tensor([13, 4, 19, 1, 25, 8], device=device)
    kbuf, vbuf = (torch.randn(32, 2, 64, device=device, dtype=torch.bfloat16) for _ in range(2))
    backend.token_to_kv_pool = SimpleNamespace(get_kv_buffer=lambda _: (kbuf, vbuf))
    batch = init_metadata(backend, slots, [link((0, 6), positions)])
    meta = backend.pic_forward_metadata
    q = torch.randn(len(positions), 4, 64, device=device, dtype=torch.bfloat16)
    def paged(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, **kwargs):
        assert k_cache.data_ptr() == kbuf.data_ptr() and v_cache.data_ptr() == vbuf.data_ptr()
        result = []
        for row, length in enumerate(cache_seqlens.tolist()):
            start, end = cu_seqlens_q[row:row+2].tolist()
            selected = page_table[row, :length].long()
            result.append(reference_attention(q[start:end].float(), k_cache[selected, 0].float(),
                                              v_cache[selected, 0].float(), kwargs["softmax_scale"]))
        return torch.cat(result).to(q.dtype)
    if device == "cuda":
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
        backend.flash_attn_with_kvcache = Mock(side_effect=flash_attn_with_kvcache)
    else:
        backend.flash_attn_with_kvcache = Mock(side_effect=paged)
    backend.flash_attn_varlen_func = Mock(side_effect=AssertionError("dense gather was used"))
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=64, v_head_dim=64,
                            scaling=0.125, logit_cap=0.0, sliding_window_size=-1)
    output = backend.forward_extend(q, None, None, layer, batch, False).view_as(q)
    expected = torch.cat([
        reference_attention(q[start:end].float(), kbuf[slots[:length]].float(),
                            vbuf[slots[:length]].float(), layer.scaling)
        for start, end, length in zip(meta.pic_cu_seqlens_q[:-1].tolist(),
                                      meta.pic_cu_seqlens_q[1:].tolist(), meta.pic_cache_seqlens.tolist())
    ])
    torch.testing.assert_close(output.float(), expected, atol=0.02, rtol=0.02)
    assert backend.flash_attn_with_kvcache.call_count == 1
    if device == "cuda":
        from sgl_kernel.flash_attn import flash_attn_varlen_func
        selected = slots if meta.pic_k_gather_index is None else slots[meta.pic_k_gather_index]
        dense = flash_attn_varlen_func(q=q, k=kbuf[selected], v=vbuf[selected],
            cu_seqlens_q=meta.pic_cu_seqlens_q, cu_seqlens_k=meta.pic_cu_seqlens_k,
            max_seqlen_q=meta.pic_max_seqlen_q, max_seqlen_k=meta.pic_max_seqlen_k,
            softmax_scale=layer.scaling, causal=True, num_splits=backend.num_splits)
        torch.testing.assert_close(output, dense, atol=0.005, rtol=0.005)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_epic_packed_cold_and_mixed_pages_preserve_rotary_and_fallback(device):
    from nebula.algorithms.epic import EPICSetting

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    for mixed in (False, True):
        slots = torch.arange(30, device=device, dtype=torch.int32)
        public = torch.arange(40, 64, device=device)
        spans = [(i, i + 3) for i in range(0, 24, 3)]
        rows = [("compile", span, "chunk", 0, tuple(range(*span))) for span in spans]
        if mixed:
            rows.append(link((27, 30), range(27, 30), "query"))
        backend.has_swa = True  # Reference uses the original per-group construction.
        batch = init_metadata(backend, slots, rows, settings=EPICSetting(recompute_tokens=0),
            out_cache_loc=torch.cat([public, slots[27:]]) if mixed else public,
            pic_miss_segment_slots={(s, e): (slots[s:e], public[s:e], None) for s, e in spans},
            pic_hit_segments=[(24, 27, b"hit")] if mixed else [],
            pic_owned_hit_slots={(24, 27): slots[24:27]},
            pic_segment_entries={b"hit": SimpleNamespace(full_kv_slots=torch.arange(80, 83, device=device))})
        ref = backend.pic_forward_metadata
        backend.has_swa = False
        with patch.object(torch.nn.utils.rnn, "pad_sequence", side_effect=AssertionError):
            backend.init_forward_metadata(batch)
        slots.fill_(99)
        public.fill_(98)
        for key, expected in vars(ref).items():
            actual = getattr(backend.pic_forward_metadata, key)
            if isinstance(expected, torch.Tensor):
                assert expected.dtype == actual.dtype and torch.equal(actual, expected), key
            else:
                assert expected == actual, key


@pytest.mark.parametrize('case', ['eligible', 'alias', 'dummy', 'swa', 'other_budget', 'cuda'])
def test_epic_r16_cold_paged_keeps_seam_and_isolated_public_rows(case):
    from nebula.algorithms.epic import EPICSetting

    if case == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires native FA3')
    device = 'cuda' if case == 'cuda' else 'cpu'
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla, backend.has_swa = False, case == 'swa'
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    slots = torch.arange(23, device=device)
    public = torch.arange(32, 52, device=device)
    rows = [('compile', (2, 22), 'chunk', 0, tuple(range(2, 22))),
            link((2, 22), range(2, 18)), link((22, 23), [22], 'query')]
    batch = init_metadata(backend, slots, rows,
        settings=EPICSetting(recompute_tokens=8 if case == 'other_budget' else 16,
                             dummy_tokens=int(case == 'dummy')),
        out_cache_loc=torch.cat([slots[2:22] if case == 'alias' else public, slots[2:18], slots[22:23]]),
        pic_miss_segment_slots={(2,22): (slots[2:22], None if case == 'alias' else public, None)})
    meta = backend.pic_forward_metadata
    if case not in ('eligible', 'cuda'):
        assert meta.pic_gqa_page_table is None
        return
    assert [row[:n].tolist() for row, n in zip(meta.pic_gqa_page_table, meta.pic_cache_seqlens.tolist())] == [
        public.tolist(), slots[:18].tolist(), slots.tolist()]
    assert meta.pic_hit_priv.tolist() == list(range(18, 22))
    assert meta.pic_hit_pub.tolist() == public[16:].tolist()
    if case == 'cuda':
        from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

        torch.manual_seed(53)
        angles = torch.arange(32, device=device)[:, None] * torch.linspace(.001, .03, 32, device=device)
        rope = SimpleNamespace(cos_sin_cache=torch.cat([angles.cos(), angles.sin()], -1), is_neox_style=True)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, tp_k_head_num=2, head_dim=64, v_head_dim=64,
            rotary_emb=rope, k_scale=None, v_scale=None, scaling=.125, logit_cap=0., sliding_window_size=-1)
        backend.flash_attn_with_kvcache, backend.flash_attn_varlen_func = flash_attn_with_kvcache, flash_attn_varlen_func
        q, k, v = (torch.randn(37, h, 64, dtype=torch.bfloat16, device=device) for h in (4, 2, 2))
        original = [torch.randn(64, 2, 64, dtype=torch.bfloat16, device=device) for _ in range(2)]
        outputs, caches = [], []
        for paged in (True, False):
            kb, vb = (buffer.clone() for buffer in original)
            backend.token_to_kv_pool = SimpleNamespace(get_kv_buffer=lambda _: (kb, vb),
                set_kv_buffer=lambda layer, idx, k, v, *args: (kb.__setitem__(idx, k), vb.__setitem__(idx, v)))
            if not paged:
                meta.pic_gqa_page_table = None
            outputs.append(backend.forward_extend(q, k, v, layer, batch))
            caches.append((kb, vb))
            assert torch.equal(kb[public], k[:20]) and torch.equal(kb[2:18], k[20:36])
        assert all(torch.equal(a, b) for a, b in zip(*caches))
        torch.testing.assert_close(*outputs, atol=.005, rtol=.005)


@pytest.mark.parametrize('redknot', [False, True])
def test_mla_consumes_built_sidecar_and_keeps_graph_methods_native(redknot, monkeypatch):
    monkeypatch.setattr('nebula.integrations.sglang.attention.flashattention.get_parallel',
                        lambda: SimpleNamespace(attn_tp_rank=0, attn_tp_size=1))
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = True
    backend.flash_attn_varlen_func = reference_attention
    latent, rope = torch.randn(4, 1, 2), torch.randn(4, 1, 2)
    backend.token_to_kv_pool = SimpleNamespace(
        get_mla_kv_buffer=lambda layer, slots, dtype: (latent[slots], rope[slots])
    )
    layer = SimpleNamespace(
        layer_id=0, tp_q_head_num=2, qk_nope_head_dim=2, v_head_dim=2, scaling=0.5, logit_cap=0.0,
        kv_b_proj=lambda x: (x.repeat(1, 4), None),
        concat_and_cast_mha_k=lambda k, r, batch: torch.cat([k, r.expand(-1, 2, -1)], -1),
    )
    batch = init_metadata(
        backend, torch.arange(4), [link((2, 4), (2, 3))],
        correction="head" if redknot else "range",
        pic_hit_segments=[(2, 4, b"doc")] if redknot else [],
        pic_segment_entries=({b"doc": SimpleNamespace(
            full_kv_slots=torch.arange(2, 4), z_off={0: torch.full((2, 1, 2), 7.0)},
        )} if redknot else {}),
    )
    q = torch.randn(2, 2, 4)
    config = SimpleNamespace(
        head_index_groups=lambda layer_id, *, tp_rank, tp_size: ([0], [1]),
        local_window_and_sink=lambda layer_id: (2, 0),
    )
    batch.pic_algorithm = Mock(spec=FullAttentionPIC, settings=batch.pic_algorithm.settings,
        head_indices=config.head_index_groups if redknot else None,
        local_window_and_sink=config.local_window_and_sink)
    executor = 'nebula.integrations.sglang.attention.redknot'
    with patch(executor + '.causal_attention', side_effect=reference_attention), patch(executor + '.windowed_attention_with_sink') as local:
        output = backend.forward_extend(q, None, None, layer, batch, False)
    full = layer.kv_b_proj(latent.squeeze(1))[0].view(4, 2, 4)
    expected = reference_attention(q, layer.concat_and_cast_mha_k(full[..., :2], rope, batch), full[..., 2:], 0.5)
    if redknot:
        expected[:, 0] = 7
    torch.testing.assert_close(output, expected)
    local.assert_not_called()
    assert FlashAttentionBackend._bind_metadata_buffers is NativeFlashAttentionBackend._bind_metadata_buffers
    assert FlashAttentionBackend._apply_cuda_graph_metadata is NativeFlashAttentionBackend._apply_cuda_graph_metadata


@pytest.mark.parametrize('use_mla', [False, True])
def test_native_forward_clears_previous_segment_metadata(use_mla):
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = use_mla
    backend.pic_forward_metadata = FlashAttentionPICMetadata()
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, pic_algorithm=None)
    native = object()
    with patch.object(NativeFlashAttentionBackend, 'init_forward_metadata'), patch.object(
        NativeFlashAttentionBackend, 'forward_extend', return_value=native
    ) as forward:
        backend.init_forward_metadata(batch)
        assert backend.pic_forward_metadata is None
        assert backend.forward_extend(None, None, None, None, batch) is native
        forward.assert_called_once()


def test_active_pic_still_rejects_inconsistent_fresh_rows():
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    with pytest.raises(AssertionError, match='segment attention must cover every physical row'):
        init_metadata(backend, torch.arange(2), [link((0, 1), (0,))], positions=(0, 1))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('translated', [False, True])
def test_mla_publication_reads_only_real_public_rows(device, translated):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch.manual_seed(9)
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = True
    latent = torch.randn(32, 1, 2, device=device)
    rope = torch.randn(32, 1, 4, device=device)
    saved_latent, saved_rope = latent.clone(), rope.clone()
    reads = []
    def read(layer, slots, dtype):
        reads.append(slots.clone())
        return latent[slots], rope[slots]
    def write(layer, slots, values, keys):
        latent[slots], rope[slots] = values, keys
    backend.token_to_kv_pool = SimpleNamespace(get_mla_kv_buffer=read, set_mla_kv_buffer=write)
    batch = init_metadata(backend, torch.arange(6, device=device),
        [('compile', (2, 5), 'chunk', 1, (2, 3, 4)), link((5, 6), (5,), 'query')],
        positions=(0, 1, 2, 3, 5), out_cache_loc=torch.tensor([20, 10, 11, 12, 5], device=device),
        pic_miss_segment_slots={(2, 5): (torch.arange(2, 5, device=device), torch.arange(10, 13, device=device), None)})
    if translated:
        batch.out_cache_loc = batch.out_cache_loc + 3
        backend.init_forward_metadata(batch)
    backend.pic_forward_metadata.pic_hit_priv = None
    angles = torch.arange(8, device=device)[:, None] * torch.tensor([.3, .07], device=device)
    rotary = SimpleNamespace(cos_sin_cache=torch.cat([angles.cos(), angles.sin()], -1), is_neox_style=True)
    layer = SimpleNamespace(rotary_emb=rotary)
    backend._prepare_pic_mla_kv(torch.empty(5, 2, 4, device=device), layer, batch)
    first = 13 if translated else 10
    assert len(reads) == 1 and reads[0].tolist() == list(range(first, first+3))
    expected_latent = saved_latent.clone()
    expected_latent[10:13] = saved_latent[first:first+3]
    torch.testing.assert_close(latent, expected_latent)
    expected = saved_rope.clone()
    expected[10:13] = _pic_rotate(saved_rope[first:first+3], rotary,
        torch.ones(3, device=device, dtype=torch.long), inverse=True)
    torch.testing.assert_close(rope, expected)


@pytest.mark.parametrize('positions', [(), (4, 5), (4, 6), tuple(range(4, 10))])
def test_hit_copy_omits_only_recomputed_positions(positions):
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = True
    rows = ([link((4, 10), positions)] if positions else []) + [link((18, 19), (18,), 'query')]
    init_metadata(backend, torch.arange(19), rows,
        pic_hit_segments=[(4, 10, b'doc')], pic_owned_hit_slots={(4, 10): torch.arange(4, 10)},
        pic_segment_entries={b'doc': SimpleNamespace(full_kv_slots=torch.arange(32, 38))})
    keep = [p for p in range(4, 10) if p not in positions]
    meta = backend.pic_forward_metadata
    assert (meta.pic_hit_priv.tolist() if meta.pic_hit_priv is not None else []) == keep
    assert (meta.pic_hit_pub.tolist() if meta.pic_hit_pub is not None else []) == [p + 28 for p in keep]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_gqa_rotary_preparation_cache_uses_tensor_identities_and_direction(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    k = (torch.arange(2048, device=device).float().reshape(2, 8, 128) / 100).to(dtype)
    positions = torch.tensor([1, 2], device=device)
    table = torch.arange(768, device=device).float().reshape(6, 128) / 1000
    rope = SimpleNamespace(cos_sin_cache=table, is_neox_style=True)
    other_rope = SimpleNamespace(cos_sin_cache=table + .125, is_neox_style=True)
    expected = [_pic_rotate(k, r, positions) for r in (rope, other_rope)]
    expected_inverse = _pic_rotate(k, rope, positions, inverse=True)
    meta = FlashAttentionPICMetadata()
    calls = []
    index_select = torch.Tensor.index_select
    def counted(tensor, dim, indices):
        calls.append((tensor, indices))
        return index_select(tensor, dim, indices)
    with patch.object(torch.Tensor, 'index_select', counted):
        for _ in range(2):
            actual = _pic_rotate(k, rope, positions, fused=device == 'cuda', rotary_cache=meta.pic_rotary_cache)
            assert torch.equal(actual.view(torch.uint8), expected[0].view(torch.uint8))
        assert len(calls) == 1
        actual = _pic_rotate(k, other_rope, positions, fused=device == 'cuda', rotary_cache=meta.pic_rotary_cache)
        assert torch.equal(actual.view(torch.uint8), expected[1].view(torch.uint8))
        _pic_rotate(k, rope, positions.clone(), fused=device == 'cuda', rotary_cache=meta.pic_rotary_cache)
        actual = _pic_rotate(k, rope, positions, inverse=True, fused=device == 'cuda', rotary_cache=meta.pic_rotary_cache)
        assert torch.equal(actual.view(torch.uint8), expected_inverse.view(torch.uint8))
        assert len(calls) == 4
    assert any(entry[0] is table and entry[1] is positions for entry in meta.pic_rotary_cache.values())


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_gqa_rotary_preparation_cache_does_not_cross_forwards(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    k = torch.ones(2, 8, 128, device=device, dtype=dtype)
    positions = torch.tensor([1, 2], device=device)
    rope = SimpleNamespace(cos_sin_cache=torch.ones(6, 128, device=device), is_neox_style=True)
    first, second = FlashAttentionPICMetadata(), FlashAttentionPICMetadata()
    before = _pic_rotate(k, rope, positions, fused=device == 'cuda', rotary_cache=first.pic_rotary_cache)
    rope.cos_sin_cache.add_(.125)  # A new forward must read even the same table object again.
    after = _pic_rotate(k, rope, positions, fused=device == 'cuda', rotary_cache=second.pic_rotary_cache)
    expected = _pic_rotate(k, rope, positions)
    assert first.pic_rotary_cache is not second.pic_rotary_cache
    assert not torch.equal(before, after)
    assert torch.equal(after.view(torch.uint8), expected.view(torch.uint8))


def test_sparse_queries_share_compact_paged_kv_without_repeating_prefix_values():
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    length = 768
    slots = torch.arange(length)
    fresh = [*range(500, 635, 15), length - 1]
    init_metadata(backend, slots, [link((0, length), fresh)])
    plan = backend.pic_forward_metadata
    assert plan.pic_page_table is not None
    q = torch.randn(len(fresh), 1, 4)
    k, v = torch.randn(length, 1, 4), torch.randn(length, 1, 2)
    layer = SimpleNamespace(scaling=0.5, logit_cap=0.0, sliding_window_size=-1)
    def paged(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, **kwargs):
        assert k_cache.shape[:2] == v_cache.shape[:2] == (length // 64, 64)
        outputs = []
        for i, cache_len in enumerate(cache_seqlens.tolist()):
            lo, hi = cu_seqlens_q[i:i+2].tolist()
            pages = page_table[i, :(cache_len+63)//64].long()
            keys = k_cache[pages].flatten(0, 1)[:cache_len]
            values = v_cache[pages].flatten(0, 1)[:cache_len]
            outputs.append(reference_attention(q[lo:hi], keys, values, **kwargs))
        return torch.cat(outputs)
    backend.flash_attn_with_kvcache = Mock(side_effect=paged)
    backend.flash_attn_varlen_func = Mock(side_effect=AssertionError('sparse prefix values must not be repeated'))
    actual = backend._pic_attention(q, k[plan.pic_kv_gather_slots], v[plan.pic_kv_gather_slots], layer, plan)
    expected = torch.cat([reference_attention(q[i:i+1], k[:position+1], v[:position+1], 0.5)
                          for i, position in enumerate(fresh)])
    torch.testing.assert_close(actual, expected)
    backend.flash_attn_with_kvcache.assert_called_once()


def test_entire_short_hit_recomputed_needs_no_frozen_kv_operation():
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    slots = torch.arange(5)
    init_metadata(
        backend, slots,
        [link((0, 1), (0,)), link((1, 4), (1, 2, 3)), link((4, 5), (4,), "query")],
        pic_hit_segments=[(1, 4, b"doc")], pic_owned_hit_slots={(1, 4): slots[1:4]},
        pic_segment_entries={b"doc": SimpleNamespace(full_kv_slots=slots[1:4])},
    )
    assert backend.pic_forward_metadata.pic_hit_priv is None
    assert backend.pic_forward_metadata.pic_cu_seqlens_q.tolist() == [0, 5]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("paged", [False, True])
def test_gqa_reuses_native_output_real_rows_without_touching_capacity_tail(paged):
    from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

    torch.manual_seed(19)
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = False
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    slots = torch.tensor([13, 4, 19, 1, 25, 8], device="cuda")
    kbuf, vbuf = [torch.randn(32, 2, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    before = kbuf.clone(), vbuf.clone()
    backend.token_to_kv_pool = SimpleNamespace(get_kv_buffer=lambda _: (kbuf, vbuf))
    backend.flash_attn_varlen_func = Mock(wraps=flash_attn_varlen_func)
    backend.flash_attn_with_kvcache = Mock(wraps=flash_attn_with_kvcache)
    batch = init_metadata(backend, slots, [link((0, 6), (1, 3, 5))])
    if not paged:
        backend.pic_forward_metadata.pic_gqa_page_table = None
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=64, v_head_dim=64,
                            scaling=0.125, logit_cap=0.0, sliding_window_size=-1)
    q = torch.randn(3, 4, 64, device="cuda", dtype=torch.bfloat16)
    expected = backend.forward_extend(q, None, None, layer, batch, False).clone()
    owner = torch.full((7, 4 * 64), 17.0, device="cuda", dtype=q.dtype)
    batch._attn_output = owner
    actual = backend.forward_extend(q, None, None, layer, batch, False)
    assert actual.data_ptr() == owner.data_ptr()
    assert actual.shape == (3, 4 * 64)
    assert torch.equal(actual, expected)
    assert (owner[3:] == 17.0).all()
    assert torch.equal(kbuf, before[0]) and torch.equal(vbuf, before[1])
    kernel = backend.flash_attn_with_kvcache if paged else backend.flash_attn_varlen_func
    assert kernel.call_args.kwargs["out"].shape == (3, 4, 64)
    assert kernel.call_args.kwargs["out"].data_ptr() == owner.data_ptr()

def test_mla_varlen_groups_share_compact_prefix_without_kv_gather():
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = True
    backend.fa_impl_ver = 3
    backend.num_splits = 0
    backend.flash_attn_varlen_func = Mock(side_effect=reference_attention)
    init_metadata(backend, torch.arange(97), [link((0, 13), range(13), "system"), link((91, 97), range(91, 97), "query")])
    meta = backend.pic_forward_metadata
    assert meta.pic_k_gather_index is None
    assert meta.pic_cu_seqlens_k.tolist() == [0, 0, 97]
    assert meta.pic_cache_seqlens.tolist() == [13, 97]
    q, k, v = torch.randn(19, 2, 4), torch.randn(97, 2, 4), torch.randn(97, 2, 4)
    layer = SimpleNamespace(scaling=.5, logit_cap=0.)
    actual = backend._pic_attention(q, k, v, layer, meta)
    expected = torch.cat([reference_attention(q[:13], k[:13], v[:13], .5), reference_attention(q[13:], k, v, .5)])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert backend.flash_attn_varlen_func.call_args.kwargs['k'] is k
    assert backend.flash_attn_varlen_func.call_args.kwargs['v'] is v


def test_mla_varlen_nonmonotone_contexts_keep_existing_expansion():
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla = True
    backend.fa_impl_ver = 3
    init_metadata(backend, torch.arange(20), [link((0, 2), (0, 1), "system"),
        ("compile", (2, 8), "chunk", 0, tuple(range(2, 8))), link((19, 20), (19,), "query")],
        out_cache_loc=torch.tensor([0, 1, 30, 31, 32, 33, 34, 35, 19]),
        pic_miss_segment_slots={(2, 8): (torch.arange(2, 8), torch.arange(30, 36), None)})
    meta = backend.pic_forward_metadata
    assert meta.pic_k_gather_index is not None
    assert meta.pic_cu_seqlens_k.tolist() == [0, 2, 8, 28]
    assert meta.pic_cache_seqlens is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_mla_varlen_overlapping_prefix_uses_native_seqused_byte_exact():
    from sgl_kernel.flash_attn import flash_attn_varlen_func
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip('FA3 requires SM90')
    torch.manual_seed(27)
    device, dtype = torch.device('cuda'), torch.bfloat16
    n, heads, latent, prefix, fresh = 4096, 16, 512, 13, 26
    c = torch.randn(n, latent, device=device, dtype=dtype)
    weight = torch.randn(heads*256, latent, device=device, dtype=dtype)*.02
    projected = torch.nn.functional.linear(c, weight).view(n, heads, 256)
    pe = torch.randn(n, 1, 64, device=device, dtype=dtype)
    k = torch.cat([projected[..., :128], pe.expand(-1, heads, -1)], -1)
    v = projected[..., 128:]
    assert not v.is_contiguous() and v.stride(1) == 256
    before_k, before_projected = k.clone(), projected.clone()
    q = torch.randn(prefix+fresh, heads, 192, device=device, dtype=dtype)
    cuq = torch.tensor([0, prefix, prefix+fresh], device=device, dtype=torch.int32)
    idx = torch.cat([torch.arange(prefix, device=device), torch.arange(n, device=device)])
    expected = flash_attn_varlen_func(q=q, k=k[idx], v=v[idx], cu_seqlens_q=cuq,
        cu_seqlens_k=torch.tensor([0, prefix, prefix+n], device=device, dtype=torch.int32),
        max_seqlen_q=fresh, max_seqlen_k=n, causal=True, softmax_scale=192**-.5, num_splits=0)
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.num_splits = 0
    backend.flash_attn_varlen_func = flash_attn_varlen_func
    meta = FlashAttentionPICMetadata(pic_cu_seqlens_q=cuq,
        pic_cu_seqlens_k=torch.tensor([0, 0, n], device=device, dtype=torch.int32),
        pic_cache_seqlens=torch.tensor([prefix, n], device=device, dtype=torch.int32),
        pic_max_seqlen_q=fresh, pic_max_seqlen_k=n)
    actual = backend._pic_attention(q, k, v, SimpleNamespace(scaling=192**-.5, logit_cap=0.), meta)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(k.view(torch.uint8), before_k.view(torch.uint8))
    assert torch.equal(projected.view(torch.uint8), before_projected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('alias,encoded,physical', [(False, False, False), (True, False, False), (False, True, False), (False, False, True)])
def test_mla_phase_b_shared_raw_restore_matches_native_fallback(monkeypatch, alias, encoded, physical):
    from sglang.srt.mem_cache.utils import get_mla_kv_buffer_triton, set_mla_kv_buffer_triton
    from nebula.integrations.sglang.attention.rotary import copy_rope_kv

    torch.manual_seed(17)
    raw = torch.randn(40, 1, 576, device='cuda', dtype=torch.bfloat16)
    payload = torch.tensor([0x7fc1, 0x8000, 0, 0xffc2], device='cuda', dtype=torch.uint16).view(torch.bfloat16)
    raw[..., :4] = payload
    raw[..., 508:512] = payload
    source = torch.arange(1, 9, device='cuda')
    target = source + (1 if alias else 16)
    positions = torch.arange(8, device='cuda')
    angles = torch.arange(16, device='cuda')[:, None] * torch.linspace(.01, .3, 32, device='cuda')
    rotary = SimpleNamespace(cos_sin_cache=torch.cat([angles.cos(), angles.sin()], -1), is_neox_style=True)
    layer = SimpleNamespace(layer_id=0, rotary_emb=rotary)
    expected = raw.clone()
    c, pe = raw[source, :, :512].clone(), raw[source, :, 512:].clone()
    set_mla_kv_buffer_triton(expected, target, c, _pic_rotate(pe, rotary, positions, fused=True))
    def read(layer, slots, dtype):
        c = torch.empty((slots.numel(), 1, 512), device='cuda', dtype=dtype)
        pe = torch.empty((slots.numel(), 1, 64), device='cuda', dtype=dtype)
        get_mla_kv_buffer_triton(raw, slots, c, pe)
        return c, pe
    monkeypatch.setattr('nebula.integrations.sglang.attention.flashattention.get_parallel', lambda: SimpleNamespace(attn_dcp_size=1))
    pool = SimpleNamespace(store_dtype=torch.uint8 if encoded else raw.dtype, kv_lora_rank=512,
        requires_physical_write_loc=physical,
        qk_rope_head_dim=64, get_key_buffer=lambda _: raw, get_mla_kv_buffer=read,
        set_mla_kv_buffer=lambda layer, slots, c, pe: set_mla_kv_buffer_triton(raw, slots, c, pe))
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.token_to_kv_pool = pool
    backend.pic_forward_metadata = FlashAttentionPICMetadata(pic_hit_pub=source, pic_hit_priv=target,
        pic_hit_new_pos=positions, pic_hit_may_alias=alias)
    batch = SimpleNamespace(pic_algorithm=Mock(spec=FullAttentionPIC,
        settings=SimpleNamespace(position_correction=True)))
    with patch('nebula.integrations.sglang.attention.rotary.copy_rope_kv', wraps=copy_rope_kv) as fused:
        backend._prepare_pic_mla_kv(torch.empty(1, 16, 192, device='cuda', dtype=raw.dtype), layer, batch)
    assert fused.call_count == int(not alias and not encoded and not physical)
    assert torch.equal(raw.view(torch.uint8), expected.view(torch.uint8))


def test_selected_prefix_partition_reconstructs_each_query_visibility():
    from nebula.integrations.sglang.attention.selected_prefix import build_selected_prefix

    # Two requests, a hole within a block, a large gap, and a zero-length prefix.
    contexts = {0: torch.arange(400), 1: torch.arange(6) + 1000}
    groups = [(0, 1, 0, 1), (1, 3, 0, 6), (3, 4, 0, 330), (4, 6, 1, 5)]
    meta = build_selected_prefix(groups, contexts)
    expected = [(key, p) for start, end, key, n in groups for p in range(n-(end-start), n)]
    assert meta.empty_prefix_rows.tolist() == [True, True, True, False, False, False]
    assert meta.context_ids.tolist() == [0, 0, 1]
    for block, (begin, end) in enumerate(zip(meta.cu_q[:-1], meta.cu_q[1:])):
        for row in range(begin, end):
            key, pos = expected[row]
            prefix = meta.prefix_table[meta.context_ids[block], :meta.prefix_lengths[block]]
            tail_idx = meta.real_rows[row] - meta.cu_tail[block]
            combined = torch.cat((prefix, meta.tail_table[block, :tail_idx + 1]))
            assert combined.tolist() == contexts[key][:pos + 1].tolist()


@pytest.mark.parametrize("case", ["eligible", "fp16_model", "fp16_kv", "swa", "mamba"])
def test_warm_selector_defers_only_eligible_fallback_metadata(case):
    from nebula.algorithms.cacheblend import CacheBlendSetting

    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla, backend.has_swa = False, case == "swa"
    backend.page_size, backend.fa_impl_ver = 1, 3
    backend.kv_cache_dtype = torch.float16 if case == "fp16_kv" else torch.bfloat16
    backend._model_runner = SimpleNamespace(dtype=(
        torch.float16 if case == "fp16_model" else torch.bfloat16))
    slots = torch.arange(256)
    batch = init_metadata(backend, slots,
        [link((0, 255), range(48, 255, 7), "chunk"), link((255, 256), (255,), "query")],
        settings=CacheBlendSetting())
    backend.req_to_token_pool.mamba_allocator = object() if case == "mamba" else None
    batch.pic_token_selection = SimpleNamespace(layer_id=-1)
    # Exercise the CUDA metadata decision with CPU tensors, without allocating a GPU.
    batch.seq_lens = SimpleNamespace(is_cuda=True, device=slots.device)
    backend.init_forward_metadata(batch)
    meta = backend.pic_forward_metadata
    assert meta.pic_selected_prefix is not None
    assert (meta.pic_cu_seqlens_q is None) == (case == "eligible")

    if case == "eligible":
        expected = meta.pic_selected_prefix
        buffers = torch.zeros(256, 2, 8, dtype=torch.bfloat16)
        store = Mock()
        backend.token_to_kv_pool = SimpleNamespace(
            get_kv_buffer=lambda _: (buffers, buffers), set_kv_buffer=store)
        backend.flash_attn_with_kvcache = Mock(side_effect=lambda **kw: torch.zeros_like(kw["q"]))
        layer = SimpleNamespace(layer_id=0, sliding_window_size=-1, tp_q_head_num=4,
            head_dim=8, v_head_dim=8, scaling=0.5, logit_cap=0, k_scale=None, v_scale=None)
        count = batch.pic_segment_forward.input_ids.numel()
        q = torch.zeros(count, 32, dtype=torch.bfloat16)
        kv = torch.zeros(count, 16, dtype=torch.bfloat16)
        # A CPU query cannot use the selected fast path; materialize the original layout.
        result = backend._forward_extend_pic_gqa(q, kv, kv, layer, batch, True)
        assert result.shape == q.shape
        assert store.call_count == 1
        assert backend.flash_attn_with_kvcache.call_count == 1
        assert meta.pic_cu_seqlens_q is not None
        assert torch.equal(meta.pic_selected_prefix.real_rows, expected.real_rows)
        assert torch.equal(meta.pic_selected_prefix.prefix_table, expected.prefix_table)


@pytest.mark.parametrize("case", ["eligible", "alias", "dummy", "swa", "score"])
def test_mixed_selector_preserves_local_public_and_global_private_contexts(case):
    from nebula.algorithms.cacheblend import CacheBlendSetting

    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla, backend.has_swa = False, case == "swa"
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    slots = torch.arange(105)
    chosen = tuple(range(55, 100, 5))
    private, public = slots[100:104], torch.arange(110, 114)
    local = private if case == "alias" else public
    hot = ("score" if case == "score" else "link", (0, 100), "chunk", 0, chosen)
    batch = init_metadata(
        backend, slots, [hot, ("compile", (100, 104), "chunk", 0, (100, 101, 102, 103)),
                         link((104, 105), (104,), "query")],
        out_cache_loc=torch.cat([slots[list(chosen)], local, slots[-1:]]),
        settings=CacheBlendSetting(dummy_tokens=int(case == "dummy")),
        pic_miss_segment_slots={(100, 104): (private, None if case == "alias" else public, None)},
        pic_hit_segments=[(0, 100, b"hot")], pic_owned_hit_slots={(0, 100): slots[:100]},
        pic_segment_entries={b"hot": SimpleNamespace(full_kv_slots=torch.arange(200, 300))})
    batch.pic_token_selection = object()
    backend.init_forward_metadata(batch)
    meta = backend.pic_forward_metadata
    plan = meta.pic_selected_prefix
    if case != "eligible":
        assert plan is None
        return
    assert plan is not None
    # Each cold row sees only its public document, including no preceding hot KV.
    expected = [slots[:p+1] for p in chosen] + [public[:n] for n in range(1, 5)] + [slots]
    for block, (begin, end) in enumerate(zip(plan.cu_q[:-1], plan.cu_q[1:])):
        prefix = plan.prefix_table[plan.context_ids[block], :plan.prefix_lengths[block]]
        for row in range(begin, end):
            tail_end = plan.real_rows[row] - plan.cu_tail[block] + 1
            actual = torch.cat([prefix, plan.tail_table[block, :tail_end]])
            assert actual.tolist() == expected[row].tolist()
    # Every unselected hot row and every cold row still populates the request's KV.
    keep = [p for p in range(100) if p not in chosen]
    assert sorted(meta.pic_hit_priv.tolist()) == keep + private.tolist()
    assert sorted(meta.pic_hit_pub.tolist()) == sorted([200+p for p in keep] + public.tolist())


@pytest.mark.parametrize("case", [
    "eligible", "small_q", "small_k", "multiple_contexts", "cacheblend", "epic",
    "cacheblend_no_fine", "cacheblend_splits",
    "fp16", "head_dim", "query_heads", "kv_heads", "softcap", "sm80",
    "compile", "score", "mamba", "local",
])
def test_large_a3_fp8_dispatch_keeps_unvalidated_layouts_native(case):
    from nebula.algorithms.a3 import A3Algorithm, A3Setting
    from nebula.algorithms.cacheblend import CacheBlendAlgorithm, CacheBlendSetting
    from nebula.algorithms.epic import EPICAlgorithm, EPICSetting

    q_rows, k_rows = (1023 if case == "small_q" else 1024), (8191 if case == "small_k" else 8192)
    q_heads, kv_heads = (16 if case == "query_heads" else 32), (8 if case == "kv_heads" else 4)
    head_dim = 64 if case == "head_dim" else 128
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    algorithm = CacheBlendAlgorithm(CacheBlendSetting()) if case.startswith("cacheblend") else {
        "epic": EPICAlgorithm(EPICSetting())}.get(case, A3Algorithm(A3Setting()))
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.num_splits = 2 if case == "cacheblend_splits" else 0
    backend._pic_tail_fine_supported = case in ("cacheblend", "cacheblend_splits")
    backend._pic_row_cutoff = Mock(name="row_cutoff")
    backend.req_to_token_pool = SimpleNamespace(mamba_allocator=object() if case == "mamba" else None)
    buffers = torch.empty((1, kv_heads, head_dim), dtype=dtype)
    backend.token_to_kv_pool = SimpleNamespace(get_kv_buffer=lambda layer: (buffers, buffers))
    backend.flash_attn_varlen_func = Mock(name="native_varlen")
    backend.flash_attn_with_kvcache = Mock(name="native_paged")
    backend.pic_forward_metadata = FlashAttentionPICMetadata(
        pic_selected_prefix=SimpleNamespace(prefix_table=torch.empty(
            (2 if case == "multiple_contexts" else 1, k_rows), dtype=torch.int32)),
        pic_gqa_page_table=torch.zeros((1, 1), dtype=torch.int32),
        pic_local_kv_slots=torch.zeros(1, dtype=torch.long) if case == "local" else None,
    )
    layer = SimpleNamespace(layer_id=2, head_dim=head_dim, v_head_dim=head_dim,
                            tp_q_head_num=q_heads, tp_k_head_num=kv_heads,
                            sliding_window_size=-1, logit_cap=1.0 if case == "softcap" else 0.0)
    batch = SimpleNamespace(pic_algorithm=algorithm, pic_token_selection=SimpleNamespace(layer_id=1),
        pic_segment_forward=SimpleNamespace(works=[SimpleNamespace(kind=case if case in ("compile", "score") else "link")]))
    # Only dispatch metadata is simulated. The attention recorder executes no CUDA arithmetic.
    q = Mock(shape=(q_rows, q_heads * head_dim), dtype=dtype, is_cuda=True, device="cpu")
    q.view.return_value = torch.empty((q_rows, q_heads, head_dim), dtype=dtype)
    with patch("torch.cuda.get_device_capability", return_value=(8 if case == "sm80" else 9, 0)), patch(
        "nebula.integrations.sglang.attention.selected_prefix.attend_selected_prefix",
        return_value=q.view.return_value,
    ) as attend:
        backend._forward_extend_pic_gqa(q, None, None, layer, batch, save_kv_cache=False)
    selected = attend.call_args.kwargs["varlen_flash"]
    assert selected is (backend.flash_attn_varlen_func if case in ("eligible", "cacheblend") else None)
    if selected is not None:
        assert attend.call_args.kwargs["row_cutoff"] is (backend._pic_row_cutoff if case == "cacheblend" else None)


@pytest.mark.parametrize("available,splits", [(False, 0), (True, 0), (True, 2)])
@pytest.mark.parametrize("fp8", [False, True])
def test_native_tail_fine_preserves_prefix_and_merge(available, splits, fp8):
    import sys
    from nebula.integrations.sglang.attention.selected_prefix import build_selected_prefix, attend_selected_prefix

    positions = tuple(range(14, 714, 10))
    plan = build_selected_prefix([(i, i+1, 0, p+1) for i, p in enumerate(positions)],
                                 {0: torch.arange(2, 1026)})
    q = torch.zeros((len(positions), 32, 128), dtype=torch.bfloat16)
    pool = torch.zeros((1026, 4, 128), dtype=q.dtype)
    prefix, prefix_lse = torch.ones_like(q), torch.zeros((32, len(q)))
    tail, tail_lse = torch.full_like(q, 2), torch.ones((32, len(q)))
    def baseline(*, q, causal, **kwargs):
        if not causal:
            return prefix, prefix_lse
        return torch.full(q.shape, 2, dtype=torch.bfloat16), torch.ones((32, len(q)))
    flash = Mock(side_effect=baseline)
    varlen = Mock(side_effect=baseline) if fp8 else None
    quant = Mock(side_effect=lambda tensor: (tensor.to(torch.float8_e4m3fn), torch.tensor([.5])))
    native = Mock(return_value=(tail, tail_lse, None, None))
    namespace = SimpleNamespace(fwd=SimpleNamespace(default=native)) if available else SimpleNamespace()
    merge = Mock(return_value=(prefix, None))
    uses_native = available and splits in (0, 1)
    with patch.object(torch.ops, "sgl_kernel", namespace), patch("sgl_kernel.merge_state_v2", merge), patch.dict(
        sys.modules, {"sglang.kernels.ops.quantization.fp8_kernel": SimpleNamespace(scaled_fp8_quant=quant)},
    ):
        attend_selected_prefix(flash, plan, q, pool, pool, SimpleNamespace(scaling=.125, logit_cap=0),
                               splits, None, tail_fine=available, varlen_flash=varlen)
        prepared = plan.fp8_tail[0] if fp8 and uses_native else plan.tail_mask
        prepared_table = plan.fp8_tail[1] if fp8 and uses_native else plan.tail_table
        attend_selected_prefix(flash, plan, q, pool, pool, SimpleNamespace(scaling=.125, logit_cap=0),
                               splits, None, tail_fine=available, varlen_flash=varlen)
    called = varlen if fp8 else flash
    assert called.call_count == (2 if uses_native else 4)
    if fp8:
        assert called.call_args_list[0].kwargs["q"].shape == q.shape
    else:
        assert called.call_args_list[0].kwargs["q"] is q
    assert not called.call_args_list[0].kwargs["causal"]
    assert merge.call_args.args[0] is prefix
    assert torch.equal(merge.call_args.args[1], prefix_lse.T)
    assert torch.equal(merge.call_args.args[2], tail)
    assert torch.equal(merge.call_args.args[3], tail_lse.T)
    assert (plan.fp8_tail[0] if fp8 and uses_native else plan.tail_mask) is prepared
    if not uses_native:
        assert prepared is None
        return
    call = native.call_args.kwargs
    assert call["q"].shape == q.shape and call["page_table"] is prepared_table
    assert call["cu_seqlens_q"] is plan.cu_q and call["seqused_k"] is plan.tail_lengths
    assert call["cu_seqlens_k"] is None
    if fp8:
        assert call["q"].dtype == call["k"].dtype == call["v"].dtype == torch.float8_e4m3fn
        assert call["k"].shape[0] == plan.prefix_table.numel()
        for name in ("q_descale", "k_descale", "v_descale"):
            assert torch.equal(call[name], called.call_args.kwargs[name])
        for group, length in enumerate(plan.tail_lengths):
            assert prepared_table[group, :length].tolist() == list(range(int(plan.prefix_lengths[group]), int(plan.prefix_lengths[group] + length)))
            assert not prepared_table[group, length:].any()
        assert plan.tail_mask is None and prepared.shape[2] == 5
        assert prepared.stride(0) * prepared.element_size() % 128 == 0
        assert flash.call_count == 0 and quant.call_count == 6
    else:
        assert call["q"] is q and call["k"].data_ptr() == pool.data_ptr()
    assert call["pack_gqa"] and call["is_causal"] and call["num_splits"] == 1
    assert call["max_seqlen_q"] == plan.max_q and call["max_seqlen_k"] == plan.max_tail
    assert call["sparse_mask_fine"] is prepared
    for row, position in enumerate(positions):
        relative = position - positions[0 if row < 64 else 64]
        for key in (0, relative, relative + 1):
            local = key % (160 if fp8 else 128)
            lane, bit = (local // 32, local % 32) if fp8 else ((local % 8) // 2, (local // 8) * 2 + local % 2)
            visible = (int(prepared[row, key // (160 if fp8 else 128), lane]) >> bit) & 1
            assert visible == int(key <= relative)


@pytest.mark.parametrize("capability", [None, False, True])
def test_backend_caches_native_sparse_mask_capability_once(capability):
    query = Mock(return_value=capability)
    namespace = SimpleNamespace() if capability is None else SimpleNamespace(
        supports_fa3_sparse_mask=SimpleNamespace(default=query))
    def native_init(self, *args, **kwargs):
        self.fa_impl_ver = 3
    with patch.object(torch.ops, "sgl_kernel", namespace), patch.object(
        NativeFlashAttentionBackend, "__init__", native_init,
    ):
        backend = FlashAttentionBackend(SimpleNamespace())
        assert backend._pic_tail_fine_supported is (capability is True)
        assert backend._pic_tail_fine_supported is (capability is True)
    assert query.call_count == int(capability is not None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FP8 kernels")
def test_indexed_fp8_matches_native_with_strided_rows_and_zero_scale():
    from nebula.integrations.sglang.attention.indexed_fp8 import prepare_fp8_qkv, _native_fp8_qkv

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("indexed long-attention path targets SM90")
    for q_rows, count, dtype in ((7, 13, torch.int32), (11, 17, torch.int64)):
        # Q is a view into fused QKV. K and V also have padding between physical rows.
        q = torch.randn(q_rows, 40, 128, dtype=torch.bfloat16, device="cuda")[:, :32]
        keys = torch.zeros(23, 5, 128, dtype=q.dtype, device=q.device)[:, :4]
        values = torch.randn(23, 5, 128, dtype=q.dtype, device=q.device)[:, :4]
        slots = (torch.arange(count, device=q.device, dtype=dtype) * 7 % 23) - 1
        actual, scales = prepare_fp8_qkv(q, keys, values, slots)
        expected, reference_scales = _native_fp8_qkv(q, keys, values, slots)
        for a, b in zip((*actual, *scales), (*expected, *reference_scales)):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("save_kv", [True, False])
def test_epic_scatter_mixed_uses_live_public_pages(save_kv):
    from nebula.algorithms.epic import EPICSetting

    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.use_mla, backend.has_swa = False, False
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    backend._model_runner = SimpleNamespace(server_args=SimpleNamespace(disaggregation_mode="prefill"))
    private = torch.arange(6)
    public = torch.arange(8, 14)
    rows = [("compile", (0, 3), "chunk", 0, (0, 1, 2))] * 2
    batch = init_metadata(backend, private, rows, out_cache_loc=public, settings=EPICSetting(recompute_tokens=0),
        origin_input_ids=[1, 2, 3], pic_miss_segment_slots={(0, 3): (private[:3], public[:3], None)})
    batch.pic_segment_forward.works[1].request = 1
    batch.pic_segment_forward.extend_lengths = [3, 3]
    batch.batch_size = 2
    batch.seq_lens = batch.seq_lens_cpu = torch.tensor([3, 3])
    batch.pic_reqs.append(SimpleNamespace(**vars(batch.pic_reqs[0])))
    batch.pic_reqs[1].pic_miss_segment_slots = {(0, 3): (private[3:], public[3:], None)}
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=1, head_dim=4, v_head_dim=4, scaling=.5,
                            logit_cap=0., sliding_window_size=-1, rotary_emb=None, k_scale=None, v_scale=None)
    kbuf, vbuf = (torch.empty(16, 1, 4, dtype=torch.bfloat16) for _ in range(2))
    def write(layer, slots, keys, values, *args):
        kbuf[slots], vbuf[slots] = keys, values
    backend.token_to_kv_pool = SimpleNamespace(get_kv_buffer=lambda _: (kbuf, vbuf), set_kv_buffer=write)
    def read(k_cache, v_cache, page_table, **kwargs):
        idx = page_table.flatten().long()
        return k_cache[idx, 0] + v_cache[idx, 0]
    backend.flash_attn_with_kvcache = read
    k = torch.arange(24, dtype=kbuf.dtype).view(6, 1, 4)
    v = k + 40
    for scatter in (0, 1):
        for i, req in enumerate(batch.pic_reqs):
            req.pic_scatter_single_seg = i == scatter
        kbuf.fill_(-1)
        vbuf.fill_(-1)
        backend.init_forward_metadata_out_graph(batch)
        if not save_kv:
            write(layer, public, k, v)  # Fused RoPE already stored these rows.
        output = backend.forward_extend(k, k, v, layer, batch, save_kv).view_as(k)
        assert torch.equal(output, k + v)
        for buf, expected in ((kbuf, k), (vbuf, v)):
            assert torch.equal(buf[public], expected)
            assert (buf[private.chunk(2)[scatter]] == -1).all()
            assert torch.equal(buf[private.chunk(2)[1-scatter]], expected.chunk(2)[1-scatter])
