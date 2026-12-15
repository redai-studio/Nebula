"""Segment execution keeps compilation local and linking in logical coordinates."""
from array import array
from types import SimpleNamespace
from dataclasses import dataclass
from unittest.mock import Mock

import torch
import pytest

from nebula.algorithms.epic import EPICAlgorithm, EPICSetting
from nebula.integrations.sglang.execution.segment_forward import build_segment_forward, segment_batch_view
from nebula.integrations.sglang.attention.flashattention import FlashAttentionPICBackend, FlashAttentionPICMetadata, _pic_rotate


def history_rows(backend, source):
    indices, valid = getattr(backend, f"_pic_history_{source}_read")
    return indices.masked_fill(~valid.squeeze(-1), -1)


def request_and_batch():
    ids = list(range(1, 10))
    req = SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=0), get_fill_ids=lambda: ids,
        pic_segments=[(0, 2), (2, 6), (6, 8), (8, 9)],
        pic_segment_cacheable=[True, True, True, False],
        pic_segment_roles=['system', 'chunk', 'chunk', 'query'],
        pic_miss_segments=[(0, 2), (2, 6), (6, 8), (8, 9)],
        pic_hit_segments=[], pic_hit_seam_positions={}, pic_owned_hit_slots={},
        pic_segment_workspace={(2, 6): torch.arange(100, 104), (6, 8): torch.arange(104, 108)},
        pic_miss_segment_slots={
            (0, 2): (torch.arange(2), torch.arange(30, 32), None),
            (2, 6): (torch.arange(2, 6), torch.arange(40, 44), None),
            (6, 8): (torch.arange(6, 8), torch.arange(50, 52), None),
            (8, 9): (torch.tensor([8]), None, None),
        },
    )
    pool = SimpleNamespace(req_to_token=torch.arange(9)[None, :])
    batch = SimpleNamespace(reqs=[req], req_to_token_pool=pool,
                            tree_cache=SimpleNamespace(dummy_token_ids=(10,) * 4))
    original = SimpleNamespace(input_ids=torch.tensor(ids), out_cache_loc=torch.arange(9),
        seq_lens_cpu=torch.tensor([9]), extend_seq_lens_cpu=[9])
    return req, batch, original


@pytest.mark.parametrize("lengths", [[9], [9, 5]])
def test_cold_scatter_reuses_scheduler_rows_and_publishes_public_slots(lengths):
    from copy import copy

    req, batch, fwd = request_and_batch()
    batch.tree_cache.algorithm = EPICAlgorithm(EPICSetting(dummy_tokens=0, recompute_tokens=0))
    batch.tree_cache.dummy_token_ids = ()
    batch.reqs = []
    for i, n in enumerate(lengths):
        row = copy(req)
        row.get_fill_ids = lambda n=n: list(range(1, n + 1))
        row.pic_scatter_single_seg = True
        row.pic_segments = row.pic_miss_segments = [(0, n)]
        row.pic_segment_roles = ["chunk"]
        row.pic_segment_cacheable = [True]
        row.pic_miss_token_positions = torch.arange(n)
        public = torch.arange(n) * 3 + 80 * (i + 1)
        row.pic_miss_segment_slots = {(0, n): (torch.arange(n), public, None)}
        row.pic_segment_workspace = {}
        batch.reqs.append(row)
    fwd.positions = torch.cat([row.pic_miss_token_positions for row in batch.reqs])
    fwd.input_ids = fwd.positions + 1
    fwd.out_cache_loc = torch.arange(sum(lengths))
    fwd.seq_lens_cpu = torch.tensor(lengths)
    fwd.extend_seq_lens_cpu = lengths
    fwd.extend_prefix_lens_cpu = [0] * len(lengths)
    plan = build_segment_forward(batch, fwd)
    assert plan.input_ids is fwd.input_ids and plan.positions is fwd.positions
    for row, n in zip(batch.reqs, lengths):
        assert row._pic_independent_compile_spans == {(0, n)}
    batch.reqs[-1].pic_scatter_single_seg = False
    generic = build_segment_forward(batch, fwd)
    assert generic.input_ids is not fwd.input_ids
    assert generic.works == plan.works
    for key in ("positions", "out_cache_loc", "input_ids"):
        assert torch.equal(getattr(plan, key), getattr(generic, key))


def real_rows(plan):
    by_position = {
        position: work.real_row_start + offset
        for work in plan.works
        for offset, position in enumerate(work.real_positions)
    }
    return [by_position[position] for position in sorted(by_position)]


def warm_score_request():
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

    req, batch, forward = request_and_batch()
    req.get_fill_ids = lambda: array("q", range(1, 10))
    req.pic_hit_segments = [(0, 2, RADIX_PREFIX_SEG0_HASH), (2, 6, b"first"), (6, 8, b"second")]
    req.pic_miss_segments = [(8, 9)]
    batch.req_to_token_pool.req_to_token = torch.tensor([[8, 4, 3, 0, 1, 7, 5, 2, 6]], dtype=torch.int32)
    forward.input_ids = torch.tensor([9])
    forward.extend_seq_lens_cpu = [1]
    return req, batch, forward


@pytest.mark.parametrize("mixed", [False, True])
def test_scoring_batch_preserves_logical_works_and_private_compile_slots(mixed):
    from torch.utils._python_dispatch import TorchDispatchMode

    req, batch, forward = warm_score_request()
    other, _, _ = warm_score_request()
    other.kv.req_pool_idx = 1
    other.pic_hit_segments.pop(0)  # Score the first request from 2 and the second from 0.
    other.pic_segment_cacheable[0] = False
    other.pic_miss_segments.insert(0, (0, 2))
    if mixed:
        other.pic_hit_segments.pop()
        other.pic_miss_segments.append((6, 8))
    batch.reqs.append(other)
    slots = batch.req_to_token_pool.req_to_token
    batch.req_to_token_pool.req_to_token = torch.cat([slots, slots + 10])
    forward.seq_lens_cpu = torch.tensor([9, 9])
    forward.extend_seq_lens_cpu = [1, 5 if mixed else 3]

    class CheckSlots(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if not mixed:
                assert func != torch.ops.aten.index.Tensor, "dense scoring must use request slot slices"
            return func(*args, **(kwargs or {}))

    with CheckSlots():
        result = build_segment_forward(batch, forward, score_hits=True)
    compiled = [r._pic_independent_compile_spans for r in batch.reqs]
    assert compiled == [set(), {(6, 8)} if mixed else set()]
    assert result.extend_lengths == [7, 15 if mixed else 9]
    # List-backed requests use the generic row builder, including dummy and public slots.
    for r in batch.reqs:
        r.get_fill_ids = lambda: list(range(1, 10))
    expected = build_segment_forward(batch, forward, score_hits=True)
    assert result.works == expected.works
    for field in ("input_ids", "positions", "out_cache_loc"):
        torch.testing.assert_close(getattr(result, field), getattr(expected, field))


def test_scoring_suffix_keeps_full_work_crossing_radix_boundary_and_rejects_holes():
    req, batch, forward = warm_score_request()
    radix_key = req.pic_hit_segments[0][2]
    req.pic_hit_segments[0] = (0, 3, radix_key)
    plan = build_segment_forward(batch, forward, score_hits=True)
    assert plan.positions.tolist() == list(range(2, 9))
    assert plan.works[0].span == (2, 6)
    assert plan.out_cache_loc.tolist() == [3, 0, 1, 7, 5, 2, 6]

    req.pic_segments[1] = (4, 6)
    req.pic_hit_segments[1] = (4, 6, b"first")
    with pytest.raises(AssertionError, match="PIC real rows disagree with scheduler"):
        build_segment_forward(batch, forward, score_hits=True)


def test_warm_scoring_preserves_cache_only_compile_under_radix():
    req, batch, forward = warm_score_request()
    req._pic_home_fused_spans = {(0, 2): 17}
    req.pic_miss_segment_slots[(0, 2)] = (torch.empty(0, dtype=torch.int64), torch.tensor([80, 81]), None)
    plan = build_segment_forward(batch, forward, score_hits=True)
    assert [work.kind for work in plan.works] == ["compile", "score", "score", "score"]
    assert plan.works[0].cache_only and req._pic_independent_compile_spans == {(0, 2)}
    assert plan.out_cache_loc.tolist() == [80, 81, 3, 0, 1, 7, 5, 2, 6]


def test_dummy_rows_do_not_change_request_or_logical_kv_map():
    req, batch, original = request_and_batch()
    plan = build_segment_forward(batch, original)
    assert plan.input_ids.tolist() == [1, 2, *([10]*4), 3, 4, 5, 6, *([10]*4), 7, 8, 9]
    assert plan.positions.tolist() == [0, 1, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 8]
    assert real_rows(plan) == [0, 1, 6, 7, 8, 9, 14, 15, 16]
    assert plan.extend_lengths == [17]
    assert plan.input_ids[real_rows(plan)].tolist() == original.input_ids.tolist()
    assert plan.out_cache_loc.tolist() == [30, 31, *range(100, 104), *range(40, 44),
                                          *range(104, 108), 50, 51, 8]
    assert req.get_fill_ids() == list(range(1, 10))
    assert not hasattr(req, 'pic_dummy_token_ids')
    assert batch.req_to_token_pool.req_to_token.tolist() == [list(range(9))]
    assert [(work.role, work.kind) for work in plan.works] == [
        ('system', 'compile'), ('chunk', 'compile'), ('chunk', 'compile'), ('query', 'link')]


@pytest.mark.parametrize("dummy", [False, True])
def test_virtual_rows_rebase_native_mrope_buffer_without_changing_logical_batch(dummy):
    @dataclass
    class Batch:
        input_ids: object
        positions: object
        out_cache_loc: object
        extend_seq_lens: object
        extend_seq_lens_cpu: object
        extend_prefix_lens: object
        extend_prefix_lens_cpu: object
        mrope_positions: object
        pic_segment_forward: object = None
        return_logprob: bool = False
        global_num_token_non_padded: object = None
        num_token_non_padded: object = None

    req, batch, forward = request_and_batch()
    if not dummy:
        batch.tree_cache.dummy_token_ids = ()
    plan = build_segment_forward(batch, forward)
    mrope = torch.arange(9).expand(3, -1).contiguous()
    original = Batch(forward.input_ids, torch.arange(9), forward.out_cache_loc,
                     torch.tensor([9]), [9], torch.tensor([0]), [0], mrope)
    translator = SimpleNamespace(bind_own_plan=Mock())
    runner = SimpleNamespace(kv_index_translator=translator)
    view = segment_batch_view(runner, original, plan)
    assert view.mrope_positions.shape == (3, plan.positions.numel())
    torch.testing.assert_close(view.mrope_positions, plan.positions.expand(3, -1))
    assert original.mrope_positions is mrope and mrope.shape == (3, 9)
    translator.bind_own_plan.assert_called_once_with(view)


def attention(q, k, v, scale):
    scores = torch.einsum('qhd,khd->hqk', q, k) * scale
    causal = torch.arange(k.shape[0])[None, :] <= torch.arange(q.shape[0])[:, None] + k.shape[0]-q.shape[0]
    scores.masked_fill_(~causal, -torch.inf)
    return torch.einsum('hqk,khd->qhd', scores.softmax(-1), v)


def test_fragmented_queries_use_one_dense_context_with_exact_causal_positions():
    from nebula.algorithms.cacheblend import CacheBlendAlgorithm

    positions = tuple(range(1, 129, 2)) + (128,)
    work = SimpleNamespace(kind='link', request=0, span=(0,129), real_positions=positions,
        real_row_start=0, row_start=0, row_end=len(positions))
    req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0), pic_hit_segments=[])
    plan = SimpleNamespace(works=[work], input_ids=torch.arange(len(positions)))
    backend = FlashAttentionPICBackend.__new__(FlashAttentionPICBackend)
    backend.num_splits = 0
    backend.req_to_token_pool = SimpleNamespace(req_to_token=torch.arange(129)[None,:])
    view = SimpleNamespace(pic_segment_forward=plan, pic_reqs=[req], seq_lens_cpu=torch.tensor([129]),
        out_cache_loc=torch.arange(len(positions)), pic_algorithm=CacheBlendAlgorithm())
    meta = FlashAttentionPICMetadata()
    backend._init_segment_metadata(view, meta, 'cpu')
    assert meta.pic_page_table is None
    assert meta.pic_dense_q_index.tolist() == list(positions)
    def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, **kwargs):
        return torch.cat([attention(q[qs:qe], k[ks:ke], v[ks:ke], softmax_scale)
            for qs, qe, ks, ke in zip(cu_seqlens_q[:-1], cu_seqlens_q[1:], cu_seqlens_k[:-1], cu_seqlens_k[1:])])
    backend.flash_attn_varlen_func = varlen
    torch.manual_seed(3)
    q = torch.randn(len(positions), 2, 4)
    k, v = torch.randn(129, 2, 4), torch.randn(129, 2, 4)
    layer = SimpleNamespace(scaling=0.5, logit_cap=0.0, sliding_window_size=-1)
    result = backend._pic_attention(q, k, v, layer, meta)
    expected = torch.cat([attention(q[i:i+1], k[:p+1], v[:p+1], 0.5) for i,p in enumerate(positions)])
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize('scratch_span', [None, (2, 6), (6, 8)])
@pytest.mark.parametrize('seam', [0, 1])
def test_one_forward_compiles_each_dummy_chunk_independently_and_query_excludes_dummy(scratch_span, seam):
    req, batch, original = request_and_batch()
    if scratch_span is not None:
        start, end = scratch_span
        req.pic_miss_segment_slots[scratch_span] = (torch.arange(start, end), None, None)
        req.pic_segment_workspace[scratch_span] = torch.arange(120, 124+end-start)
    algorithm = EPICAlgorithm(EPICSetting(recompute_tokens=seam,dummy_tokens=4))
    original.pic_algorithm = algorithm
    plan = build_segment_forward(batch, original)
    view = SimpleNamespace(pic_segment_forward=plan, pic_algorithm=algorithm, pic_reqs=[req],
        req_pool_indices=torch.tensor([0]), seq_lens=torch.tensor([9]), seq_lens_cpu=torch.tensor([9]),
        out_cache_loc=plan.out_cache_loc)
    backend = FlashAttentionPICBackend.__new__(FlashAttentionPICBackend)
    backend.num_splits = 0
    backend.use_mla = False
    backend.req_to_token_pool = batch.req_to_token_pool
    keys, values = torch.zeros(128, 2, 4), torch.zeros(128, 2, 4)
    def write(layer, slots, k, v, *args):
        keys[slots], values[slots] = k, v
    backend.token_to_kv_pool = SimpleNamespace(set_kv_buffer=write, get_kv_buffer=lambda _: (keys, values))
    def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, **kwargs):
        return torch.cat([attention(q[qs:qe], k[ks:ke], v[ks:ke], softmax_scale)
            for qs, qe, ks, ke in zip(cu_seqlens_q[:-1], cu_seqlens_q[1:], cu_seqlens_k[:-1], cu_seqlens_k[1:])])
    backend.flash_attn_varlen_func = varlen
    angle = torch.arange(32)[:, None] * torch.tensor([0.3, 0.07])
    rope = SimpleNamespace(cos_sin_cache=torch.cat([angle.cos(), angle.sin()], -1), is_neox_style=True)
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=2, tp_k_head_num=2, head_dim=4,
        v_head_dim=4, scaling=0.5, k_scale=None, v_scale=None, rotary_emb=rope,
        logit_cap=0.0, sliding_window_size=-1)
    torch.manual_seed(3)
    q_base, k_base, v_base = [torch.randn(12, 2, 4) for _ in range(3)]
    q = _pic_rotate(q_base[plan.input_ids], rope, plan.positions)
    k = _pic_rotate(k_base[plan.input_ids], rope, plan.positions)
    v = v_base[plan.input_ids]
    backend.init_forward_metadata(view)
    output = backend._forward_extend_pic_gqa(q, k, v, layer, view, True).view(-1, 2, 4)
    # Independent dummy+chunk reference; sys and other chunks cannot affect either output.
    for work in plan.works:
        if work.kind != 'compile' or work.role != 'chunk':
            continue
        start,end = work.row_start,work.row_end
        expected = attention(q[start:end], k[start:end], v[start:end], 0.5)
        torch.testing.assert_close(output[start:end], expected)
    expected_public = _pic_rotate(k_base[torch.tensor([3, 4, 5, 6])], rope, torch.arange(4))
    if scratch_span != (2, 6):
        torch.testing.assert_close(keys[40:44], expected_public)
    expected_global = _pic_rotate(k_base[torch.arange(1, 10)], rope, torch.arange(9))
    torch.testing.assert_close(keys[:9], expected_global)
    for work in plan.works:
        if work.kind == 'link':
            end = work.real_positions[-1]+1
            torch.testing.assert_close(output[work.row_start:work.row_end],
                attention(q[work.row_start:work.row_end],keys[:end],values[:end],0.5))
    torch.testing.assert_close(output[-1:], attention(q[-1:], keys[:9], values[:9], 0.5))
    assert backend.pic_forward_metadata.pic_kv_gather_slots.tolist() == list(range(9))


def test_scoring_view_uses_full_logical_rows_despite_scheduler_cache_hits():
    req, batch, original = request_and_batch()
    req.pic_miss_segments.remove((2, 6))
    req.pic_hit_segments = [(2, 6, b'hit')]
    original.input_ids = torch.tensor([1, 2, 7, 8, 9])
    original.out_cache_loc = torch.tensor([0, 1, 6, 7, 8])
    original.extend_seq_lens_cpu = [5]
    plan = build_segment_forward(batch, original, score_hits=True)
    assert plan.input_ids[real_rows(plan)].tolist() == list(range(1, 10))
    assert sum(work.kind == 'compile' for work in plan.works) == 2
    assert sum(work.kind == 'score' for work in plan.works) == 4


def test_content_selection_keeps_compile_lanes_and_protects_fresh_hit_kv():
    from nebula.algorithms.cacheblend import CacheBlendAlgorithm
    from nebula.integrations.sglang.execution.segment_forward import select_segment_forward

    req,batch,original = request_and_batch()
    span = (2,6)
    req.pic_miss_segments.remove(span)
    req.pic_hit_segments = [(2,6,b'hit')]
    req.pic_owned_hit_slots = {span:torch.arange(2,6)}
    req.pic_segment_entries = {b'hit':SimpleNamespace(full_kv_slots=torch.arange(40,44))}
    original.extend_seq_lens_cpu = [5]
    plan = build_segment_forward(batch,original,score_hits=True)
    selected,rows = select_segment_forward(plan,[[3,5]])
    assert [(w.span,w.kind,w.real_positions) for w in selected.works] == [
        ((0,2),'compile',(0,1)),((2,6),'link',(3,5)),
        ((6,8),'compile',(6,7)),((8,9),'link',(8,))]
    assert selected.input_ids.tolist() == plan.input_ids[rows].tolist()
    backend = FlashAttentionPICBackend.__new__(FlashAttentionPICBackend)
    backend.req_to_token_pool = batch.req_to_token_pool
    view = SimpleNamespace(pic_segment_forward=selected,pic_algorithm=CacheBlendAlgorithm(),pic_reqs=[req],
        req_pool_indices=torch.tensor([0]),seq_lens_cpu=torch.tensor([9]),seq_lens=torch.tensor([9]),
        out_cache_loc=selected.out_cache_loc)
    backend.init_forward_metadata(view)
    relocation = backend.pic_forward_metadata.pic_hit_priv.tolist()
    assert 2 in relocation and 4 in relocation
    assert 3 not in relocation and 5 not in relocation


def test_redknot_reads_offline_data_from_matched_entries():
    from nebula.algorithms.redknot import RedKnotAlgorithm, RedKnotSetting
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

    req, batch, original = request_and_batch()
    req.pic_hit_segments = [(0, 2, RADIX_PREFIX_SEG0_HASH), (2, 6, b"zoff"), (6, 8, b"kv_only")]
    req.pic_miss_segments = [(8, 9)]
    req.pic_hit_seam_positions = {(2, 6): [2, 3, 4, 5], (6, 8): [6, 7]}
    cached_zoff = torch.arange(4).view(4, 1, 1)
    req.pic_segment_entries = {
        RADIX_PREFIX_SEG0_HASH: SimpleNamespace(full_kv_slots=torch.arange(2), z_off=None),
        b"zoff": SimpleNamespace(full_kv_slots=torch.arange(40, 44), z_off={0: cached_zoff}),
        b"kv_only": SimpleNamespace(full_kv_slots=torch.arange(50, 52), z_off=None),
    }
    original.extend_seq_lens_cpu = [7]
    original.pic_algorithm = RedKnotAlgorithm(RedKnotSetting())
    plan = build_segment_forward(batch, original)
    original.pic_segment_forward = plan
    original.pic_reqs = [req]
    backend = FlashAttentionPICBackend.__new__(FlashAttentionPICBackend)
    backend.req_to_token_pool = batch.req_to_token_pool
    meta = FlashAttentionPICMetadata()
    backend._init_segment_metadata(original, meta, "cpu")

    assert meta.pic_redknot_local_pub.tolist() == [40, 41, 42, 43, 50, 51]
    torch.testing.assert_close(meta.pic_redknot_zoff[0], cached_zoff)
    assert meta.pic_redknot_zoff_row_idx.tolist() == [0, 1, 2, 3]
    assert meta.pic_redknot_partial_zoff


def linear_batch(req, plan, algorithm, miss_slots, hit_slots=None):
    req.uni_used_radix = False
    req.pic_segment_entries = {
        key: SimpleNamespace(mamba_state_slot=slot) for key, slot in (hit_slots or {}).items()
    }
    req.pic_miss_segment_slots = {
        span: (*slots[:2], miss_slots.get(span)) for span, slots in req.pic_miss_segment_slots.items()
    }
    return SimpleNamespace(pic_segment_forward=plan, pic_algorithm=algorithm, batch_size=1, pic_reqs=[req])


def init_gdn_metadata(forward_batch, state_shape):
    from nebula.integrations.sglang.attention.gdn import GDNPICMixin

    backend = GDNPICMixin()
    backend.forward_metadata = SimpleNamespace(
        mamba_cache_indices=torch.tensor([10], dtype=torch.int32),
    )
    cache = SimpleNamespace(temporal=torch.empty(12, *state_shape), conv=[torch.empty(12, 1, 3)])
    backend.req_to_token_pool = SimpleNamespace(mamba2_layer_cache=lambda _: cache)
    backend.init_pic_metadata(forward_batch)
    return backend


@pytest.mark.parametrize('sub_min',[False,True])
def test_linear_plan_excludes_dummy_from_global_state_and_keeps_short_real_tails(sub_min):
    from nebula.algorithms.hypic import HYPICAlgorithm,HYPICSetting

    req,batch,original = request_and_batch()
    plan = build_segment_forward(batch,original)
    slots = {(0,2):0,(2,6):1,(6,8):2,(8,9):3}
    if sub_min:
        slots.pop((6,8))
    algorithm = HYPICAlgorithm(HYPICSetting(recompute_tokens=1,dummy_tokens=4))
    fb = linear_batch(req, plan, algorithm, slots)
    backend = init_gdn_metadata(fb, (1, 2, 2))
    C = backend._pic_compute_cu_seqlens.numel() - 1
    states = torch.arange(1,C+1).float()[:,None,None,None].expand(C,1,2,2).clone()
    transitions = torch.eye(2)[None,None].expand(C,1,2,2).clone()
    initial = torch.zeros_like(states)
    final = torch.zeros(len(backend._pic_compose_plan),1,2,2)
    algorithm.compose_recurrent_states(backend._pic_compose_plan,((None,None),(states,transitions)),initial,final)
    before = final[0].clone()
    dummy_rows = [i for i,work in enumerate(plan.works) if work.real_row_start>work.row_start]
    # Dummy compute rows are the first row of each local chunk order.
    dummy_compute = [order[0][1] for order in backend._pic_compose_plan[1:] if len(order)>2]
    assert len(dummy_compute) == len(dummy_rows) == 2
    states[dummy_compute] += 1000
    final.zero_()
    algorithm.compose_recurrent_states(backend._pic_compose_plan,((None,None),(states,transitions)),initial,final)
    torch.testing.assert_close(final[0],before)
    assert history_rows(backend, "cache")[-2].tolist() == ([1,-1,-1] if sub_min else [1,2,2])
    assert history_rows(backend, "input")[-2].tolist() == [9,14,15]


def test_all_cacheable_prompt_keeps_last_logical_token_last():
    req,batch,original = request_and_batch()
    req.pic_segments = req.pic_segments[:-1]
    req.pic_segment_roles = ['system','chunk','chunk']
    req.pic_miss_segments = [(0,2),(6,8)]
    req.pic_hit_segments = [(2,6,b'hit')]
    req.pic_hit_seam_positions = {(2,6):[2]}
    original.seq_lens_cpu = torch.tensor([8])
    original.extend_seq_lens_cpu = [5]
    plan = build_segment_forward(batch,original)
    assert plan.input_ids[-1].item() == req.get_fill_ids()[7]
    assert [w.span for w in plan.works] == [(0,2),(2,6),(6,8)]


def test_cold_seam_links_seed_from_the_assembled_prefix_not_local_compile():
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting

    req,batch,original = request_and_batch()
    batch.tree_cache.dummy_token_ids = ()
    req.pic_segment_workspace = {}
    batch.req_to_token_pool.mamba_allocator = object()
    algorithm = HYPICAlgorithm(HYPICSetting(recompute_tokens=1))
    original.pic_algorithm = algorithm
    plan = build_segment_forward(batch,original)
    assert [(w.kind,w.span,w.real_positions) for w in plan.works] == [
        ('compile',(0,2),(0,1)), ('compile',(2,6),(2,3,4,5)),
        ('link',(2,6),(2,)), ('compile',(6,8),(6,7)),
        ('link',(6,8),(6,)), ('link',(8,9),(8,))]
    assert plan.extend_lengths == [11]
    assert plan.input_ids[real_rows(plan)].tolist() == list(range(1,10))
    fb = linear_batch(req, plan, algorithm, {span: i for i, span in enumerate(req.pic_segments)})
    backend = init_gdn_metadata(fb, (1, 1, 1))
    states = torch.tensor([2,100,5,3,100,7,11,13]).float().view(-1,1,1,1)
    cached = torch.tensor([2,5,7,0]).float().view(-1,1,1,1)
    initial = torch.zeros_like(states)
    final = torch.zeros(len(backend._pic_compose_plan),1,1,1)
    algorithm.compose_recurrent_states(backend._pic_compose_plan,
        ((cached,torch.ones_like(cached)),(states,torch.ones_like(states))),initial,final)
    assert initial[[3,6,7]].flatten().tolist() == [2,10,28]
    assert final[0].item() == 41


@pytest.mark.parametrize("role", ["global", "chunk"])
def test_global_padding_is_contextual_and_never_uses_local_dummy_or_public_storage(role):
    req, batch, original = request_and_batch()
    req.pic_segment_roles = ['system', 'chunk', role, 'query']
    req.pic_segment_cacheable = [False, True, False, False]
    req.pic_miss_segment_slots[(0, 2)] = (torch.arange(2), None, None)
    req.pic_miss_segment_slots[(6, 8)] = (torch.arange(6, 8), None, None)
    req.pic_segment_workspace.pop((6, 8))
    plan = build_segment_forward(batch, original)
    assert [(w.role, w.kind) for w in plan.works] == [
        ('system', 'link'), ('chunk', 'compile'), (role, 'link'), ('query', 'link')]
    padding = next(w for w in plan.works if w.span == (6, 8))
    assert padding.real_row_start == padding.row_start
    assert plan.positions[padding.row_start:padding.row_end].tolist() == [6, 7]
    assert plan.out_cache_loc[padding.row_start:padding.row_end].tolist() == [6, 7]
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
    from nebula.integrations.sglang.cache.allocation import resolve_request_storage
    algorithm = HYPICAlgorithm(HYPICSetting(dummy_tokens=4, recompute_tokens=1))
    storage = resolve_request_storage(req, algorithm,
                                      has_state=True, min_tokens=0, dummy_ids=batch.tree_cache.dummy_token_ids)
    assert next(m.temporary_tokens for m in storage.misses if (m.start, m.end) == (6,8)) == 0
    assert plan.input_ids[real_rows(plan)].tolist() == original.input_ids.tolist()


@pytest.mark.parametrize("role", ["global", "chunk"])
def test_global_conv_history_uses_forward_rows_without_a_pic_snapshot(role):
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting

    req, batch, original = request_and_batch()
    req.pic_segment_cacheable = [False, True, False, False]
    req.pic_segment_roles = ['system', 'chunk', role, 'query']
    req.pic_miss_segment_slots[(0, 2)] = (torch.arange(2), None, 0)
    req.pic_miss_segment_slots[(6, 8)] = (torch.arange(6, 8), None, 2)
    req.pic_segment_workspace.pop((6, 8))
    plan = build_segment_forward(batch, original)
    fb = linear_batch(req, plan, HYPICAlgorithm(HYPICSetting(recompute_tokens=0)),
                      {span: i for i, span in enumerate(req.pic_segments)})
    backend = init_gdn_metadata(fb, (1, 2, 2))
    assert backend._pic_requires_fresh_transition
    assert backend._pic_compute_persist_dst.tolist() == [1]
    assert history_rows(backend, "cache")[-2].tolist() == [1, 2, 2]
    assert history_rows(backend, "input")[-2].tolist() == [9,10,11]


def test_naive_conv_plan_ignores_cached_and_fresh_history():
    from nebula.algorithms import get_algorithm

    req, batch, original = request_and_batch()
    batch.tree_cache.dummy_token_ids = ()
    req.pic_miss_segments.remove((2, 6))
    req.pic_hit_segments = [(2, 6, b'hit')]
    original.pic_algorithm = get_algorithm("naive")
    original.extend_seq_lens_cpu = [5]
    plan = build_segment_forward(batch, original)
    fb = linear_batch(req, plan, original.pic_algorithm, {(0, 2): 0, (6, 8): 2}, {b"hit": 1})
    backend = init_gdn_metadata(fb, (1, 2, 2))
    assert [work.span for work in plan.works] == [(0, 2), (6, 8), (8, 9)]
    assert backend._pic_phys_seg_has_initial_states.tolist() == [False, False, False]
    rows, destinations = backend._pic_conv_writeback
    assert rows.tolist() == [2]
    assert destinations.tolist() == [10]


def test_selector_keeps_global_system_and_padding_after_the_check_layer():
    from nebula.integrations.sglang.execution.segment_forward import select_segment_forward
    req,batch,original = request_and_batch()
    req.pic_segment_cacheable = [False,True,False,False]
    req.pic_segment_roles = ['system','chunk','global','query']
    req.pic_miss_segments.remove((2,6))
    req.pic_hit_segments = [(2,6,b'hit')]
    plan = build_segment_forward(batch,original,score_hits=True)
    active,_ = select_segment_forward(plan,[[]])
    assert [(work.role,work.real_positions) for work in active.works] == [
        ('system',(0,1)),('global',(6,7)),('query',(8,))]


def test_decode_tail_after_final_local_uses_real_tokens_across_global_boundary():
    from nebula.algorithms.hypic import HYPICAlgorithm,HYPICSetting
    from nebula.integrations.sglang.attention.conv_tails import capture_conv_tails
    req,batch,original = request_and_batch()
    req.pic_segment_cacheable = [False,True,False,True]
    req.pic_segment_roles = ['system','chunk','global','chunk']
    req.pic_miss_segment_slots[(0,2)] = (torch.arange(2),None,0)
    req.pic_miss_segment_slots[(6,8)] = (torch.arange(6,8),None,2)
    req.pic_miss_segment_slots[(8,9)] = (torch.tensor([8]),torch.tensor([60]),3)
    req.pic_segment_workspace.pop((6,8))
    req.pic_segment_workspace[(8,9)] = torch.arange(120,124)
    plan = build_segment_forward(batch,original)
    fb = linear_batch(req, plan, HYPICAlgorithm(HYPICSetting(recompute_tokens=0)),
                      {span: i for i, span in enumerate(req.pic_segments)})
    backend = init_gdn_metadata(fb, (1, 1, 1))
    assert history_rows(backend, "cache").shape == (len(plan.works)+1,3)
    tails = torch.zeros(12,1,3)
    capture_conv_tails(mixed_qkv=plan.input_ids.float()[:,None],src_rows=backend._pic_tail_rows,
        valid=backend._pic_tail_valid,persist_dst_slot=backend._pic_compute_persist_dst,
        conv_tails_layer=tails)
    slots,offsets = history_rows(backend, "cache")[-1],backend._pic_history_offsets[-1]
    assert tails[3,0].tolist() == [0.,0.,9.]
    rows = history_rows(backend, "input")[-1]
    history = torch.where(rows >= 0,plan.input_ids[rows.clamp(min=0)],tails[slots,0,offsets])
    assert history.tolist() == [7.,8.,9.]


def test_selector_never_allocates_compile_workspace_for_global_chunk_role():
    from nebula.algorithms.cacheblend import CacheBlendAlgorithm
    from nebula.integrations.sglang.cache.allocation import resolve_request_storage
    req, _, _ = request_and_batch()
    req.pic_segment_cacheable = [False, True, False, False]
    req.pic_segment_roles = ['system', 'chunk', 'chunk', 'query']
    req.pic_hit_segments = [(2, 6, b'hit')]
    req.pic_miss_segments.remove((2, 6))
    req.pic_segment_entries = {b'hit': SimpleNamespace(full_kv_slots=torch.arange(4))}
    storage = resolve_request_storage(req, CacheBlendAlgorithm(), has_state=False, min_tokens=0)
    assert next(m.temporary_tokens for m in storage.misses if (m.start,m.end)==(6,8)) == 0


def _cache_only_pc_forward(span, dummy):
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

    ids = list(range(1, 8))
    original_spans = [(0, 6), (6, 7)] if span[0] == 0 else [(0, 2), span, (6, 7)]
    original_roles = ["chunk", "query"] if span[0] == 0 else ["system", "chunk", "query"]
    prefix = SimpleNamespace(mamba_state_slot=7, full_kv_slots=torch.arange(6))
    req = SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=0), get_fill_ids=lambda: ids,
        pic_segments=[(0, 6), (6, 7)], pic_segment_cacheable=[True, False],
        pic_segment_roles=["system", "query"],
        pic_prebase_segments=original_spans, pic_prebase_roles=original_roles,
        uni_radix_prefix_len=6, uni_used_radix=True,
        pic_miss_segments=[(6, 7)], pic_hit_segments=[(0, 6, RADIX_PREFIX_SEG0_HASH)],
        pic_hit_seam_positions={}, pic_owned_hit_slots={},
        pic_segment_entries={RADIX_PREFIX_SEG0_HASH: prefix},
        _pic_home_fused_spans={span: 123},
        pic_miss_segment_slots={
            span: (torch.empty(0, dtype=torch.int64), torch.arange(40, 40 + span[1] - span[0]), 1),
            (6, 7): (torch.tensor([6]), None, None),
        },
        pic_segment_workspace={span: torch.arange(100, 100 + dummy)} if dummy else {},
    )
    pool = SimpleNamespace(req_to_token=torch.arange(7)[None, :], mamba_allocator=object())
    batch = SimpleNamespace(reqs=[req], req_to_token_pool=pool,
                            tree_cache=SimpleNamespace(dummy_token_ids=(99,) * dummy))
    algorithm = HYPICAlgorithm(HYPICSetting(recompute_tokens=1, dummy_tokens=dummy))
    original = SimpleNamespace(input_ids=torch.tensor([7]), out_cache_loc=torch.tensor([6]),
                              seq_lens_cpu=torch.tensor([7]), extend_seq_lens_cpu=[1],
                              pic_algorithm=algorithm)
    mapping = pool.req_to_token.clone()
    plan = build_segment_forward(batch, original)
    torch.testing.assert_close(pool.req_to_token, mapping)
    fb = SimpleNamespace(pic_segment_forward=plan, pic_algorithm=algorithm,
                         batch_size=1, pic_reqs=[req])
    return req, pool, fb


@pytest.mark.parametrize("span", [(0, 6), (2, 6)])
@pytest.mark.parametrize("dummy", [0, 2])
def test_cache_only_compile_keeps_pc_state_history_and_slot_ownership(span, dummy):
    from nebula.integrations.sglang.attention.conv_tails import (
        capture_conv_tails, gather_conv_history,
    )
    from nebula.integrations.sglang.attention.gdn import _compose_pic_states

    req, pool, fb = _cache_only_pc_forward(span, dummy)
    plan = fb.pic_segment_forward
    assert [(work.kind, work.cache_only) for work in plan.works] == [
        ("compile", True), ("link", False)]
    assert plan.out_cache_loc[-1].item() == 6
    backend = init_gdn_metadata(fb, (1, 1, 1))
    query = backend._pic_query_rows.item()
    assert backend._pic_compose_plan[0] == [(0, 7, None), (1, query, query)]
    assert backend._pic_compute_persist_dst.tolist() == [1]
    assert not backend._pic_isolated_compile
    assert history_rows(backend, "cache")[1].tolist() == [7, 7, 7]
    assert history_rows(backend, "input")[1].tolist() == [-1, -1, -1]

    # Extra S/T may change its own snapshot, never the retained PC state or
    # query seed, including when original and synthetic prefix spans coincide.
    count = len(backend._pic_compute_lengths)
    fresh = torch.arange(1, count + 1).float().view(-1, 1, 1, 1)
    fresh[query] = 5
    transition = torch.ones_like(fresh)
    states = torch.arange(12).float().view(-1, 1, 1, 1)
    states[7] = 13
    transitions = torch.ones_like(states)
    before_states, before_transitions = states.clone(), transitions.clone()
    _compose_pic_states(backend, fb, states, transitions, fresh, transition)
    assert states[10].item() == 18
    assert backend._pic_recompute_kernel_h0[query].item() == 13
    persisted = backend._pic_compute_persist_src.item()
    torch.testing.assert_close(states[1], fresh[persisted])
    untouched_states = torch.tensor([i for i in range(12) if i not in (1, 10)])
    untouched_transitions = torch.tensor([i for i in range(12) if i != 1])
    torch.testing.assert_close(states[untouched_states], before_states[untouched_states])
    torch.testing.assert_close(transitions[untouched_transitions], before_transitions[untouched_transitions])
    fresh[:query] += 1000
    transition[:query] *= 3
    _compose_pic_states(backend, fb, states, transitions, fresh, transition)
    assert states[10].item() == 18
    assert backend._pic_recompute_kernel_h0[query].item() == 13
    torch.testing.assert_close(states[1], fresh[persisted])
    torch.testing.assert_close(transitions[1], transition[persisted])

    # Only the extra public tail slot changes. Query convolution still reads
    # contextual PC history, rather than overlapping independent compile rows.
    tails = torch.arange(36).float().view(12, 1, 3)
    before_tails = tails.clone()
    raw = plan.input_ids.float()[:, None]
    capture_conv_tails(mixed_qkv=raw, src_rows=backend._pic_tail_rows,
                       valid=backend._pic_tail_valid,
                       persist_dst_slot=backend._pic_compute_persist_dst,
                       conv_tails_layer=tails)
    assert tails[1, 0].tolist() == [4, 5, 6]
    other_slots = torch.tensor([i for i in range(12) if i != 1])
    torch.testing.assert_close(tails[other_slots], before_tails[other_slots])
    history = gather_conv_history(raw, tails, backend._pic_history_cache_read,
                                  backend._pic_history_offsets,
                                  backend._pic_history_input_read, layout="gdn")
    torch.testing.assert_close(history[1, :, 0], before_tails[7, 0])
    torch.testing.assert_close(pool.req_to_token, torch.arange(7)[None, :])


def test_lightning_cache_only_compile_keeps_pc_assembly_and_publication():
    from nebula.integrations.sglang.attention.lightning import (
        LightningPICMixin, compose_lightning_segments,
    )

    req, pool, fb = _cache_only_pc_forward((0, 6), 2)
    backend = LightningPICMixin()
    backend.init_pic_metadata(fb)
    plan = backend._pic_plan
    assert plan.orders[0][0] == dict(kind="hit", length=6, slot=7, rotation=0)
    assert len(plan.orders[0]) == 2
    query = plan.orders[0][1]["forward_row"]
    assert plan.published == [(query - 1, 1, 2)]
    initial = torch.zeros(plan.row_count, 1)
    final = compose_lightning_segments(
        plan.orders[0], fb.pic_algorithm, torch.zeros(1), initial,
        lambda step: torch.tensor([13. if step["kind"] == "hit" else 5.]),
        lambda length: torch.ones(1),
    )
    assert final.item() == 18
    assert initial[query].item() == 13
    assert req.pic_miss_segment_slots[(0, 6)][0].numel() == 0
    torch.testing.assert_close(pool.req_to_token, torch.arange(7)[None, :])


@pytest.mark.parametrize("with_transition", [False, True])
def test_query_final_state_writeback_preserves_public_states_and_transitions(with_transition):
    from nebula.integrations.sglang.attention.gdn import _write_pic_query_state

    backend = SimpleNamespace(
        _pic_req_dst_indices_long=torch.tensor([5, 2, 4]),
        _pic_query_destinations=torch.tensor([2, 0]),
        _pic_query_rows=torch.tensor([3, 1]),
    )
    states = torch.arange(24, dtype=torch.float32).view(6, 1, 2, 2)
    transitions = states.clone() + 1000 if with_transition else None
    before = states.clone()
    before_transitions = transitions.clone() if transitions is not None else None
    h0 = (torch.arange(16, dtype=torch.float32) + 100).view(4, 1, 2, 2)
    before_h0 = h0.clone()

    _write_pic_query_state(backend, states, transitions, h0)

    expected = before.clone()
    expected[4] = torch.tensor([[[112., 113.], [114., 115.]]])
    expected[5] = torch.tensor([[[104., 105.], [106., 107.]]])
    torch.testing.assert_close(states, expected, rtol=0, atol=0)
    torch.testing.assert_close(h0, before_h0, rtol=0, atol=0)
    if transitions is not None:
        torch.testing.assert_close(transitions, before_transitions, rtol=0, atol=0)
