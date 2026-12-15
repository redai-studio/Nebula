"""Cached-prefix restoration, native load fences and allocation ownership."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
import nebula
from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
from nebula.algorithms.epic import EPICSetting
from nebula.integrations.sglang.execution.backend import _restore_early_prefix, _is_restored_native_suffix
from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
from nebula.integrations.sglang.attention.flashattention import FlashAttentionPICBackend, _pic_cos_sin
from nebula.integrations.sglang.attention.rotary import copy_rope_kv
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, UnquantizedKVCacheMethod
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionMetadata
from sglang.srt.layers.radix_attention import AttentionType


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def equal_bytes(a, b):
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("with_hicache", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_worker_restore_two_layers_and_allocation_readiness(monkeypatch, with_hicache, split):
    monkeypatch.setenv('SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX', '1')
    pool = MHATokenToKVPool(size=49, page_size=1, dtype=torch.bfloat16,
        head_num=2, head_dim=64, layer_num=2, device='cuda',
        enable_memory_saver=False, enable_alt_stream=False, kv_cache_layout='nhd')
    torch.manual_seed(519)
    for buffers in (pool.k_buffer, pool.v_buffer):
        for buffer in buffers:
            buffer.copy_(torch.randn_like(buffer))
    angles = torch.arange(32, device='cuda')[:, None] * torch.linspace(.001, .03, 32, device='cuda')
    rope = NS(cos_sin_cache=torch.cat([angles.cos(), angles.sin()], -1), is_neox_style=True)
    layers = [NS(attn=NS(layer_id=i), rotary_emb=rope) for i in range(2)]
    allocator = NS(get_kvcache=lambda: pool, page_size=1)
    runner = NS(token_to_kv_pool_allocator=allocator, req_to_token_pool=NS(mamba_allocator=None),
        model=NS(model=NS(layers=[NS(self_attn=layer) for layer in layers])))
    source = torch.arange(2, 14, device='cuda')
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner

    graph = object.__new__(PrefillCudaGraphRunner)
    runner.prefill_cuda_graph_runner = graph
    owned = {(2, 14): torch.arange(20, 32, device='cuda')}
    req = NS(pic_owned_hit_slots=owned, pic_hit_segments=[(2, 14, b'doc')],
        pic_segment_entries={b'doc': NS(full_kv_slots=source)}, pic_miss_segments=[],
        pending_bootstrap=False, prefix_len=10, host_hit_length=0, early_send_prefix_end=None,
        start_send_idx=5)
    settings = HYPICSetting(position_correction=True, recompute_tokens=0)
    sends, send_streams = [], []
    schedule_stream, forward_stream = torch.cuda.Stream(), torch.cuda.Stream()
    class Native:
        def maybe_send_cached_prefix_chunk(self, req):
            torch.cuda.current_stream().synchronize()
            sends.append(req.start_send_idx)
            send_streams.append(torch.cuda.current_stream().cuda_stream)
            req.start_send_idx = req.prefix_len
    class Scheduler(NebulaSchedulerMixin, Native):
        pass
    scheduler = Scheduler()
    scheduler.enable_overlap = True
    scheduler.tree_cache = NS(algorithm=HYPICAlgorithm(settings))
    scheduler.token_to_kv_pool_allocator = allocator
    scheduler.tp_worker = NS(model_runner=runner)
    scheduler._war_barrier_enabled = True
    fences = []
    pool.layer_transfer_counter = NS(wait_until=lambda layer: fences.append(layer)) if with_hicache else None
    parallel = NS(pp_size=1, dcp_enabled=False)

    for replacement in (False, True):
        if replacement:
            req.pic_owned_hit_slots = {(2, 14): torch.arange(32, 44, device='cuda')}
            req.start_send_idx = 5
        expected = [(k.clone(), v.clone()) for k, v in zip(pool.k_buffer, pool.v_buffer)]
        slots = req.pic_owned_hit_slots[(2, 14)]
        target = slots[:8]
        delta = torch.full((8,), 2, device='cuda', dtype=torch.int64)
        if split:
            # One complete span and one clipped by the cached-prefix boundary.
            req.pic_hit_segments = [(2, 6, b'first'), (6, 14, b'last')]
            req.pic_owned_hit_slots = {(2, 6): slots[:4], (6, 14): slots[4:]}
            req.pic_segment_entries = {b'first': NS(full_kv_slots=source[:4]),
                                       b'last': NS(full_kv_slots=source[4:])}
            delta[4:] = 6
        cos, sin = _pic_cos_sin(rope, delta, False, {})
        for k, v in expected:
            assert copy_rope_kv(k, v, source[:8], target, cos, sin, True)
        before_sends, before_fences = len(sends), len(fences)
        schedule_stream.wait_stream(torch.cuda.current_stream())
        with patch('sglang.srt.runtime_context.get_parallel', return_value=parallel):
            with torch.cuda.stream(schedule_stream):
                scheduler.maybe_send_cached_prefix_chunk(req)
                if with_hicache:
                    assert callable(req._pic_early_send)
            with torch.cuda.stream(forward_stream):
                forward_stream.wait_stream(schedule_stream)
                _restore_early_prefix(runner, NS(reqs=[req]), settings)
        assert send_streams[-1] == (forward_stream if with_hicache else schedule_stream).cuda_stream
        assert len(sends) == before_sends + 1
        assert fences[before_fences:] == ([0, 0, 1, 1] if with_hicache else [])
        for (k, v), (want_k, want_v) in zip(zip(pool.k_buffer, pool.v_buffer), expected):
            equal_bytes(k, want_k); equal_bytes(v, want_v)
        assert req._pic_restored_prefix[0] is req.pic_owned_hit_slots
        assert req._pic_restored_prefix[1] == 10
        assert hasattr(graph, "_pic_mha_layout") is (not with_hicache)
        # A repeated deferred invocation for the same allocation performs no writes or send.
        schedule_stream.wait_stream(torch.cuda.current_stream())
        with patch('sglang.srt.runtime_context.get_parallel', return_value=parallel):
            with torch.cuda.stream(schedule_stream):
                scheduler.maybe_send_cached_prefix_chunk(req)
            with torch.cuda.stream(forward_stream):
                forward_stream.wait_stream(schedule_stream)
                _restore_early_prefix(runner, NS(reqs=[req]), settings)
        assert len(sends) == before_sends + 1 and len(fences) == before_fences + (4 if with_hicache else 0)
        for (k, v), (want_k, want_v) in zip(zip(pool.k_buffer, pool.v_buffer), expected):
            equal_bytes(k, want_k); equal_bytes(v, want_v)


@pytest.mark.parametrize("settings", [HYPICSetting(recompute_tokens=0),
    EPICSetting(recompute_tokens=0, dummy_tokens=4),
    EPICSetting(recompute_tokens=0, dummy_content="custom canonical context")])
def test_existing_gqa_fixture_omits_only_this_allocation_ready_range(settings):
    fixture = _existing_fixture()
    with torch.device('cuda'):
        owned = {(4, 10): torch.arange(4, 10)}
        for ready, expected in ((None, list(range(4, 10))), ((owned, 8), [8, 9]),
                                ((owned, 10), []), ((dict(owned), 8), list(range(4, 10)))):
            backend = fixture.FlashAttentionBackend.__new__(fixture.FlashAttentionBackend)
            backend.use_mla = True  # Existing minimal metadata fixture, shared warm-copy logic.
            fixture.init_metadata(backend, torch.arange(19), [fixture.link((18, 19), (18,), 'query')],
                pic_hit_segments=[(4, 10, b'doc')], pic_owned_hit_slots=owned,
                pic_segment_entries={b'doc': NS(full_kv_slots=torch.arange(32, 38))},
                _pic_restored_prefix=ready, settings=settings)
            meta = backend.pic_forward_metadata
            assert (meta.pic_hit_priv.tolist() if meta.pic_hit_priv is not None else []) == expected
            assert (meta.pic_hit_pub.tolist() if meta.pic_hit_pub is not None else []) == [p + 28 for p in expected]
            assert meta.pic_kv_gather_slots.tolist() == list(range(19))
            assert meta.pic_max_seqlen_k == 19  # Copy filtering must not drop attention context.


@pytest.mark.parametrize(("settings", "with_hicache"), [
    (HYPICSetting(position_correction=True, recompute_tokens=0), False),
    (EPICSetting(recompute_tokens=0, dummy_tokens=4), False),
    (EPICSetting(recompute_tokens=0, dummy_content="custom canonical context"), False),
    (EPICSetting(recompute_tokens=0, dummy_tokens=0), True),
])
def test_mla_prefix_restores_latent_and_rotary_bytes_before_one_send(settings, with_hicache):
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb

    pool = MLATokenToKVPool(size=40, page_size=1, dtype=torch.bfloat16,
        kv_lora_rank=512, qk_rope_head_dim=64, layer_num=2, device="cuda",
        enable_memory_saver=False)
    torch.manual_seed(519)
    for raw in pool.kv_buffer:
        raw.copy_(torch.randn_like(raw))
    rope = RotaryEmbedding(head_size=64, rotary_dim=64, max_position_embeddings=32,
        base=10000, is_neox_style=False, dtype=torch.bfloat16).to("cuda")
    layers = [NS(attn_mqa=NS(layer_id=i), rotary_emb=rope,
                 q_lora_rank=None, use_dsa=False, dcp_size=1) for i in range(2)]
    backend = FlashAttentionPICBackend.__new__(FlashAttentionPICBackend)
    backend.use_mla, backend.use_sliding_window_kv_pool = True, False
    runner = NS(attn_backend=backend, req_to_token_pool=NS(mamba_allocator=None),
        token_to_kv_pool_allocator=NS(get_kvcache=lambda: pool, page_size=1),
        model=NS(model=NS(layers=[NS(self_attn=layer) for layer in layers])))
    source = torch.tensor([2, 4, 6, 8], device="cuda")
    target = torch.tensor([20, 22, 24, 26], device="cuda")
    owned = {(3, 7): target}
    req = NS(pic_owned_hit_slots=owned, pic_hit_segments=[(3, 7, b"doc")],
        pic_segment_entries={b"doc": NS(full_kv_slots=source)},
        pic_segments=[(0, 3), (3, 7), (7, 9)], pic_segment_cacheable=[False, True, False],
        pic_miss_segments=[(7, 9)], pic_hit_seam_positions={}, pic_segment_workspace={},
        pic_miss_segment_slots={(7, 9): (object(), None, None)}, pending_bootstrap=False,
        prefix_len=7, host_hit_length=0, early_send_prefix_end=None, start_send_idx=0)
    cos, sin = _pic_cos_sin(rope, torch.full((4,), 3, device="cuda", dtype=torch.int64), False, {})
    expected = [raw.clone() for raw in pool.kv_buffer]
    for raw, want in zip(pool.kv_buffer, expected):
        want[target, :, :512] = raw[source, :, :512]
        want[target, :, 512:] = apply_rotary_emb(raw[source, :, 512:], cos, sin, False)
    sends = []
    def send(req):
        for raw, want in zip(pool.kv_buffer, expected):
            equal_bytes(raw, want)
        sends.append(req._pic_restored_prefix[1])
        req.start_send_idx = req.prefix_len
    req._pic_early_send = send
    batch = NS(reqs=[req])
    fb = NS(extend_prefix_lens_cpu=[7], extend_seq_lens_cpu=[2], seq_lens_cpu=torch.tensor([9]),
            return_logprob=False, pic_segment_forward=None)
    if with_hicache:
        from nebula.integrations.sglang.cache.uni_cache import UniCache
        cache = batch.tree_cache = object.__new__(UniCache)
        counter = pool.layer_transfer_counter = NS(consumer_index=-1, wait_until=lambda layer: None)
        cc = cache.cache_controller = NS(layer_done_counter=counter, load_queue=[], ack_load_queue=[])
        cache.pic = NS(_hicache_controller=cc, _early_loads={})
        cache.radix = NS(linker=None, buffer_pipeline=None, ongoing_load_back={})
        batch.hicache_consumer_index = -1
        req.is_pic_combine = True
    with patch("sglang.srt.runtime_context.get_parallel", return_value=NS(pp_size=1, tp_size=1, dcp_enabled=False)):
        assert not _is_restored_native_suffix(runner, batch, fb, settings)
        if with_hicache:
            for obj, name, pending in (
                (batch, "hicache_consumer_index", object()), (counter, "consumer_index", 0),
                (cc, "load_queue", [object()]), (cc, "ack_load_queue", [object()]),
                (cache.radix, "ongoing_load_back", {1: object()}),
                (cache.pic, "_early_loads", {-1: object()}),
                (req, "_pic_loading_hit_spans", {(3, 7)}),
            ):
                with patch.object(obj, name, pending, create=True):
                    req._pic_early_send = send
                    _restore_early_prefix(runner, batch, settings)
                    assert not sends and not hasattr(req, "_pic_restored_prefix")
            req._pic_early_send = send
        _restore_early_prefix(runner, batch, settings)
        assert _is_restored_native_suffix(runner, batch, fb, settings) is (
            not settings.dummy_tokens and settings.dummy_content is None)
        # Consuming the callback or retrying the sent range never sends it twice.
        _restore_early_prefix(runner, batch, settings)
        req._pic_early_send = send
        _restore_early_prefix(runner, batch, settings)
    assert sends == [7]
    assert req._pic_restored_prefix[0] is owned and req._pic_restored_prefix[1] == 7
    for raw, want in zip(pool.kv_buffer, expected):
        equal_bytes(raw, want)  # Includes source and every non-target latent/K_PE slot.


def _existing_fixture():
    path = Path(nebula.__file__).parents[2] / "tests/integrations/sglang/test_gqa_pic_attention.py"
    spec = importlib.util.spec_from_file_location("_nativehot_gqa_fixture", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_restored_prefix_native_suffix_matches_pic_and_all_kv_bytes():
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    fixture = _existing_fixture()
    torch.manual_seed(649)
    pool = MHATokenToKVPool(size=40, page_size=1, dtype=torch.bfloat16,
        head_num=2, head_dim=64, layer_num=1, device="cuda",
        enable_memory_saver=False, enable_alt_stream=False, kv_cache_layout="nhd")
    kbuf, vbuf = pool.get_kv_buffer(0)
    kbuf.copy_(torch.randn_like(kbuf)); vbuf.copy_(torch.randn_like(vbuf))
    slots = torch.tensor([16, 18, 20, 22, 24, 26, 28, 30], device="cuda")
    source = torch.arange(1, 4, device="cuda")
    angles = torch.arange(8, device="cuda")[:, None] * torch.linspace(0.001, 0.03, 32, device="cuda")
    rope = NS(cos_sin_cache=torch.cat((angles.cos(), angles.sin()), -1), is_neox_style=True)
    # Represent the already-completed private-prefix restoration, before either attention path.
    cos, sin = _pic_cos_sin(rope, torch.full((3,), 2, device="cuda", dtype=torch.int64), False, {})
    assert copy_rope_kv(kbuf, vbuf, source, slots[2:5], cos, sin, True)
    before = kbuf.clone(), vbuf.clone()
    backend = FlashAttentionPICBackend.__new__(FlashAttentionPICBackend)
    backend.use_mla = False
    backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
    backend.token_to_kv_pool = pool
    backend.flash_attn_with_kvcache = flash_attn_with_kvcache
    owned = {(2, 5): slots[2:5]}
    batch = fixture.init_metadata(backend, slots, [fixture.link((5, 8), (5, 6, 7), "query")],
        pic_hit_segments=[(2, 5, b"doc")], pic_owned_hit_slots=owned,
        pic_segment_entries={b"doc": NS(full_kv_slots=source)}, _pic_restored_prefix=(owned, 5))
    layer = NS(layer_id=0, tp_q_head_num=4, tp_k_head_num=2, tp_v_head_num=2,
        head_dim=64, v_head_dim=64, scaling=0.125, logit_cap=0.0,
        sliding_window_size=-1, is_cross_attention=False, attn_type=AttentionType.DECODER,
        k_scale=None, v_scale=None)
    q = torch.randn(3, 4, 64, device="cuda", dtype=torch.bfloat16)
    k, v = [torch.randn(3, 2, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    original = backend.forward_extend(q, k, v, layer, batch, True).clone()
    want_k, want_v = kbuf.clone(), vbuf.clone()
    kbuf.copy_(before[0]); vbuf.copy_(before[1])
    native_batch = copy.copy(batch)
    native_batch.pic_segment_forward = None
    native_batch.out_cache_loc_is_physical = True
    backend.forward_metadata = FlashAttentionMetadata(
        page_table=slots[None, :].int(), cache_seqlens_int32=torch.tensor([8], device="cuda", dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 3], device="cuda", dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 8], device="cuda", dtype=torch.int32), max_seq_len_q=3, max_seq_len_k=8)
    backend.kv_cache_dtype_str, backend.kv_cache_is_mxfp8 = "auto", False
    backend.fa_skip_kv_cache, backend.use_sliding_window_kv_pool = False, False
    backend.local_attn_builder, backend.full_cg_prefill_metadata = None, None
    backend.topk = 1
    with patch("sglang.srt.layers.attention.flashattention_backend.is_cp_active", return_value=False):
        actual = backend.forward_extend(q, k, v, layer, native_batch, True)
    assert torch.equal(actual.view(torch.uint8), original.view(torch.uint8))
    assert torch.equal(kbuf.view(torch.uint8), want_k.view(torch.uint8))
    assert torch.equal(vbuf.view(torch.uint8), want_v.view(torch.uint8))
    untouched = torch.ones(kbuf.shape[0], device="cuda", dtype=torch.bool)
    untouched[slots[5:]] = False
    assert torch.equal(kbuf[untouched].view(torch.uint8), before[0][untouched].view(torch.uint8))
    assert torch.equal(vbuf[untouched].view(torch.uint8), before[1][untouched].view(torch.uint8))


def _guard_case():
    owned = {(0, 5): object()}
    req = NS(pic_owned_hit_slots=owned, _pic_restored_prefix=(owned, 5),
        pic_hit_seam_positions={}, pic_segments=[(0, 5), (5, 8)],
        pic_segment_cacheable=[True, False], pic_miss_segments=[(5, 8)],
        pic_segment_workspace={}, pic_miss_segment_slots={(5, 8): (object(), None, None)})
    backend = FlashAttentionPICBackend.__new__(FlashAttentionPICBackend)
    backend.use_mla = backend.use_sliding_window_kv_pool = False
    pool = MHATokenToKVPool.__new__(MHATokenToKVPool)
    pool.kv_cache_layout, pool.quant_method = "nhd", UnquantizedKVCacheMethod()
    runner = NS(attn_backend=backend, req_to_token_pool=NS(mamba_allocator=None),
        token_to_kv_pool_allocator=NS(get_kvcache=lambda: pool))
    batch = NS(reqs=[req])
    fb = NS(extend_prefix_lens_cpu=[5], extend_seq_lens_cpu=[3], seq_lens_cpu=torch.tensor([8]),
            return_logprob=False, pic_segment_forward=None)
    settings = NS(correction_kind="range", position_correction=True, recompute_positions=False)
    return runner, batch, fb, settings


def test_dispatch_rejects_incomplete_cold_holey_mixed_and_hybrid_cases():
    parallel = NS(pp_size=1, dcp_enabled=False)
    with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
        assert _is_restored_native_suffix(*_guard_case())
        from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
        runner, batch, fb, settings = _guard_case()
        pc = copy.deepcopy(batch.reqs[0])
        pc.pic_owned_hit_slots = {}
        pc._pic_restored_prefix = None
        pc.pic_hit_segments = [(0, 5, RADIX_PREFIX_SEG0_HASH)]
        assert _is_restored_native_suffix(runner, NS(reqs=[pc]), fb, settings)
        # A selector uses native GQA only for a borrowed radix prefix with a contiguous query.
        token = NS(correction_kind="token", position_correction=True, recompute_positions=False)
        assert _is_restored_native_suffix(runner, NS(reqs=[pc]), fb, token)
        assert not _is_restored_native_suffix(runner, batch, fb, token)  # private PIC hit
        fb.pic_token_selection = object()
        assert not _is_restored_native_suffix(runner, NS(reqs=[pc]), fb, token)
        fb.pic_token_selection = None
        batch.reqs.append(pc)
        fb.extend_prefix_lens_cpu.append(5); fb.extend_seq_lens_cpu.append(3)
        fb.seq_lens_cpu = torch.tensor([8, 8])
        assert _is_restored_native_suffix(runner, batch, fb, settings)
        pc.pic_hit_segments = [(0, 5, b"unknown-pic-entry")]
        assert not _is_restored_native_suffix(runner, batch, fb, settings)
        for failure in ("missing", "partial", "identity", "cold", "hole", "mixed", "hybrid", "seam"):
            runner, batch, fb, settings = _guard_case()
            req = batch.reqs[0]
            if failure == "missing": del req._pic_restored_prefix
            elif failure == "partial": req._pic_restored_prefix = (req.pic_owned_hit_slots, 4)
            elif failure == "identity": req._pic_restored_prefix = (dict(req.pic_owned_hit_slots), 5)
            elif failure == "cold": req.pic_segment_cacheable[1] = True
            elif failure == "hole": req.pic_segments[1] = (6, 8); req.pic_miss_segments = [(6, 8)]
            elif failure == "mixed":
                second = copy.deepcopy(req); del second._pic_restored_prefix
                batch.reqs.append(second); fb.extend_prefix_lens_cpu.append(5)
                fb.extend_seq_lens_cpu.append(3); fb.seq_lens_cpu = torch.tensor([8, 8])
            elif failure == "hybrid": runner.req_to_token_pool.mamba_allocator = object()
            elif failure == "seam": req.pic_hit_seam_positions = {(0, 5): [4]}
            assert not _is_restored_native_suffix(runner, batch, fb, settings), failure


@pytest.mark.parametrize("settings", [EPICSetting(recompute_tokens=0, dummy_tokens=4),
    EPICSetting(recompute_tokens=0, dummy_content="custom canonical context")])
@pytest.mark.parametrize("certificate", ["missing", "partial", "full", "identity_mismatch"])
def test_early_mla_restore_keeps_expanded_attention_and_all_pool_bytes(settings, certificate):
    from sgl_kernel.flash_attn import flash_attn_varlen_func
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("Existing expanded FA3 requires SM90")
    fixture = _existing_fixture()
    torch.manual_seed(1649)
    pool = MLATokenToKVPool(size=40, page_size=1, dtype=torch.bfloat16,
        kv_lora_rank=512, qk_rope_head_dim=64, layer_num=2, device="cuda", enable_memory_saver=False)
    for raw in pool.kv_buffer: raw.copy_(torch.randn_like(raw))
    original = [raw.clone() for raw in pool.kv_buffer]
    rope = RotaryEmbedding(head_size=64, rotary_dim=64, max_position_embeddings=32,
        base=10000, is_neox_style=False, dtype=torch.bfloat16).to("cuda")
    source = torch.tensor([2, 4, 6, 8], device="cuda")
    target = torch.tensor([20, 22, 24, 26], device="cuda")
    slots = torch.cat([torch.tensor([28, 29, 30], device="cuda"), target,
                       torch.tensor([32, 33], device="cuda")])
    heads = 16
    weights = [torch.randn(heads * 256, 512, device="cuda", dtype=torch.bfloat16) * .02 for _ in range(2)]
    layers = [NS(layer_id=i, attn_mqa=NS(layer_id=i), rotary_emb=rope,
        q_lora_rank=None, use_dsa=False, dcp_size=1, tp_q_head_num=heads,
        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, head_dim=192,
        scaling=192 ** -.5, logit_cap=0., sliding_window_size=-1,
        kv_b_proj=lambda x, w=w: (torch.nn.functional.linear(x, w), None),
        concat_and_cast_mha_k=lambda k, pe, fb: torch.cat([k, pe.expand(-1, heads, -1)], -1))
        for i, w in enumerate(weights)]
    q = torch.randn(2, heads, 192, device="cuda", dtype=torch.bfloat16)
    parallel = NS(pp_size=1, dcp_enabled=False, attn_dcp_size=1, attn_tp_rank=0, attn_tp_size=1)
    def make_batch():
        backend = fixture.FlashAttentionBackend.__new__(fixture.FlashAttentionBackend)
        backend.use_mla = True
        backend.page_size, backend.fa_impl_ver, backend.kv_cache_dtype = 1, 3, torch.bfloat16
        backend.token_to_kv_pool = pool
        backend.flash_attn_varlen_func = flash_attn_varlen_func
        batch = fixture.init_metadata(backend, slots, [fixture.link((7, 9), (7, 8), 'query')],
            settings=settings, pic_hit_segments=[(3, 7, b'doc')],
            pic_owned_hit_slots={(3, 7): target}, pic_segment_entries={b'doc': NS(full_kv_slots=source)},
            pic_segments=[(0, 3), (3, 7), (7, 9)], pic_segment_cacheable=[False, True, False],
            pic_miss_segments=[(7, 9)], pic_hit_seam_positions={}, pic_segment_workspace={},
            pic_miss_segment_slots={(7, 9): (slots[7:], None, None)}, pending_bootstrap=False,
            prefix_len=7, host_hit_length=0, early_send_prefix_end=None, start_send_idx=0)
        return backend, batch
    with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel), \
         patch("nebula.integrations.sglang.attention.flashattention.get_parallel", return_value=parallel):
        backend, fb = make_batch()
        expected_outputs = [backend.forward_extend(q, None, None, layer, fb, False).clone() for layer in layers]
        expected_raw = [raw.clone() for raw in pool.kv_buffer]
        for raw, before in zip(pool.kv_buffer, original): raw.copy_(before)
        backend, fb = make_batch()
        req = fb.pic_reqs[0]
        sends = []
        if certificate in ("partial", "full"):
            if certificate == "partial": req.early_send_prefix_end = 5
            def send(req):
                sends.append(req._pic_restored_prefix[1])
                req.start_send_idx = req._pic_restored_prefix[1]
            req._pic_early_send = send
            runner = NS(token_to_kv_pool_allocator=NS(get_kvcache=lambda: pool, page_size=1),
                req_to_token_pool=NS(mamba_allocator=None),
                model=NS(model=NS(layers=[NS(self_attn=layer) for layer in layers])))
            _restore_early_prefix(runner, NS(reqs=[req]), settings)
        elif certificate == "identity_mismatch":
            req._pic_restored_prefix = (dict(req.pic_owned_hit_slots), 7)
        backend.init_forward_metadata(fb)
        keep = [] if certificate == "full" else ([24, 26] if certificate == "partial" else target.tolist())
        meta = backend.pic_forward_metadata
        assert (meta.pic_hit_priv.tolist() if meta.pic_hit_priv is not None else []) == keep
        assert meta.pic_kv_gather_slots.tolist() == slots.tolist()
        actual_outputs = [backend.forward_extend(q, None, None, layer, fb, False) for layer in layers]
        for actual, expected in zip(actual_outputs, expected_outputs): equal_bytes(actual, expected)
        for raw, expected in zip(pool.kv_buffer, expected_raw): equal_bytes(raw, expected)
        assert sends == ([5] if certificate == "partial" else [7] if certificate == "full" else [])
