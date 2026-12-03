"""Validate checkpoint selection and handoff at native decoder boundaries."""
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("layers", [(), (1, 2), (-1,), (2,), (True,), ("1",), [1], None])
def test_invalid_external_layer_plan_fails_before_forward(layers):
    from nebula.integrations.sglang.execution import token_selection

    settings = SimpleNamespace(check_layers=layers)
    algorithm = SimpleNamespace(settings=settings)
    runner = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[object(), object()])))
    with pytest.raises(ValueError, match="exactly one valid decoder layer"):
        token_selection.prepare_token_selection(runner, None, None, algorithm)


def test_selector_requires_paired_native_layer_boundary():
    from nebula.integrations.sglang.execution.token_selection import prepare_token_selection

    algorithm = SimpleNamespace(settings=SimpleNamespace(check_layers=(0,)))
    runner = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[object()])))
    with pytest.raises(RuntimeError, match="check-layer handoff"):
        prepare_token_selection(runner, None, None, algorithm)


@pytest.mark.parametrize("field", ["token_indices_to_pool", "multi_item_delimiter_indices"])
def test_selector_rejects_prefill_scoring_at_untrimmed_positions(field):
    from nebula.integrations.sglang.execution.token_selection import prepare_token_selection

    model = SimpleNamespace(supports_pic_token_selection=True, layers=[
        SimpleNamespace(self_attn=SimpleNamespace(q_lora_rank=None, use_dsa=False))
    ])
    runner = SimpleNamespace(
        model=SimpleNamespace(model=model),
        server_args=SimpleNamespace(pp_size=1, attn_cp_size=1, dcp_size=1),
    )
    batch = SimpleNamespace(
        global_num_tokens_cpu=None, input_embeds=None, replace_embeds=None,
        is_prefill_only=True, token_indices_to_pool=None, multi_item_delimiter_indices=None,
    )
    setattr(batch, field, [[2]])
    algorithm = SimpleNamespace(settings=SimpleNamespace(check_layers=(0,)))
    with pytest.raises(ValueError, match="untrimmed prompt positions"):
        prepare_token_selection(runner, None, batch, algorithm)


@pytest.mark.parametrize('positions', [
    [1], [[1]], [1.0], [-1], [0], [4], [100],
])
def test_external_selection_rejected_before_indexing(positions):
    import torch
    from nebula.integrations.sglang.execution.token_selection import validate_selection

    chunks = ((1, 4),)
    value = positions if positions == [1] else torch.tensor(positions)
    with pytest.raises((ValueError, RuntimeError), match='selected_positions'):
        validate_selection(value, chunks, torch.device('cpu'))


def test_external_selection_accepts_candidate_membership_across_gaps():
    import torch
    from nebula.integrations.sglang.execution.token_selection import validate_selection

    chunks = ((1, 3), (5, 7))
    selected = validate_selection(torch.tensor([6, 1], dtype=torch.int32),
                                  chunks, torch.device('cpu'))
    assert selected.dtype == torch.int64
    assert selected.tolist() == [6, 1]


@pytest.mark.parametrize("name", ["a3", "cacheblend"])
def test_token_correction_requires_budget_and_independent_hit(name):
    from nebula.algorithms import get_algorithm
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
    from nebula.integrations.sglang.execution.segment_plan import scores_independent_hits, scoring_suffix_start

    req = SimpleNamespace(pic_hit_segments=[(0, 10, RADIX_PREFIX_SEG0_HASH)])
    algorithm = get_algorithm(name)
    settings = algorithm.settings
    assert not scores_independent_hits(req, settings)
    req.pic_hit_segments.append((10, 20, b"independent-segment"))
    assert scores_independent_hits(req, settings)
    assert not scores_independent_hits(req, type(settings)(recompute_tokens=0))
    assert scoring_suffix_start(req) == 10


@pytest.mark.parametrize("name", ["a3", "cacheblend"])
def test_selector_radix_publication_boundaries(name):
    from nebula.algorithms import get_algorithm
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH, selector_radix_end

    settings = get_algorithm(name).settings
    req = SimpleNamespace(
        pic_segments=[(0, 3), (3, 7), (7, 9)], pic_segment_cacheable=[True, True, False],
        pic_segment_roles=["chunk", "chunk", "query"],
        pic_miss_segments=[(0, 3), (3, 7), (7, 9)], pic_hit_segments=[],
    )
    # Only the leading cold chunk can see its true prefix during isolated compilation.
    assert selector_radix_end(req, 11, settings, ()) == 3
    assert selector_radix_end(req, 11, settings, (99,)) == 0
    req.pic_segment_roles[0] = "system"
    assert selector_radix_end(req, 11, settings, (99,)) == 3

    req.uni_radix_prefix_len = 3
    req.pic_miss_segments = [(7, 9)]
    req.pic_hit_segments = [(0, 3, RADIX_PREFIX_SEG0_HASH), (3, 7, b"doc")]
    assert selector_radix_end(req, 11, settings, ()) == 3
    req.pic_global_scoring_len = 9
    assert selector_radix_end(req, 11, settings, ()) == 11
    req.pic_global_scoring_len = 0
    assert selector_radix_end(req, 11, type(settings)(recompute_tokens=0), ()) == 11


@pytest.mark.parametrize("name", ["a3", "cacheblend"])
def test_check_layer_compacts_native_batch_and_residual(monkeypatch, name):
    import torch

    from nebula.algorithms import get_algorithm
    from nebula.integrations.sglang.execution import token_selection
    from nebula.integrations.sglang.execution.segment_forward import SegmentForward, SegmentWork
    from sglang.srt.layers.layer_boundary import PLAIN_ADD
    from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream

    work = SegmentWork(0, (0, 3), "chunk", True, "score", 0, 0, 3, (0, 1, 2))
    query = SegmentWork(0, (3, 4), "query", False, "score", 3, 3, 4, (3,))
    plan = SegmentForward(torch.tensor([9, 10, 11, 12]), torch.arange(4),
                          torch.arange(20, 24), [4], [work, query])
    translator = SimpleNamespace(bind_own_plan=lambda batch: None)
    selection = token_selection.TokenSelection(1, translator, [[1]])
    hidden, stream = ResidualStream.from_handoff(
        torch.arange(4).view(-1, 1), torch.arange(10, 14).view(-1, 1), PLAIN_ADD)
    batch = SimpleNamespace(
        pic_token_selection=selection, pic_segment_forward=plan,
        pic_algorithm=get_algorithm(name), pic_reqs=[SimpleNamespace()],
        input_ids=plan.input_ids, positions=plan.positions, out_cache_loc=plan.out_cache_loc,
        extend_prefix_lens=torch.tensor([0]), return_logprob=False,
        global_num_token_non_padded=None, num_token_non_padded=None, residual_stream=stream,
    )
    metadata = []
    monkeypatch.setattr(token_selection, "get_attn_backend",
                        lambda: SimpleNamespace(init_forward_metadata=metadata.append))

    hidden = token_selection.finish_token_selection(batch, hidden)
    hidden, residual = batch.residual_stream.export(hidden)
    assert hidden.flatten().tolist() == [1, 3]
    assert residual.flatten().tolist() == [11, 13]
    assert batch.input_ids.tolist() == [10, 12]
    assert batch.positions.tolist() == [1, 3]
    assert batch.out_cache_loc.tolist() == [21, 23]
    assert batch.extend_seq_lens_cpu == [2]
    assert batch.pic_reqs[0].pic_global_scoring_len == 4
    assert metadata == [batch]


def test_native_model_initialization_publishes_selector_handoff():
    from nebula.integrations.sglang.execution.token_selection import enable_token_selection

    model, result = SimpleNamespace(), object()
    assert enable_token_selection(result, model, config=object()) is result
    assert model.supports_pic_token_selection


@pytest.mark.parametrize("enabled", [False, True])
def test_native_decoder_handoff_uses_live_rows_after_full_check_layer(monkeypatch, enabled):
    import torch
    from nebula.integrations.sglang.execution import token_selection

    stale, live = torch.arange(4), torch.tensor([2, 5, 8, 10])
    batch = SimpleNamespace(positions=live, pic_token_selection=(
        SimpleNamespace(layer_id=1) if enabled else None))
    events, row_counts = [], []
    capture = object()

    def native(layer, positions, hidden, forward_batch, *, capture_output):
        assert forward_batch is batch and capture_output is capture
        assert positions is (batch.positions if enabled else stale)
        row_counts.append(positions.numel())
        events.extend([(layer.self_attn.attn.layer_id, "attention"),
                       (layer.self_attn.attn.layer_id, "ffn")])
        return hidden + 1

    def finish(forward_batch, hidden):
        assert events[-1] == (1, "ffn")
        events.append((1, "compact"))
        forward_batch.positions = live[[0, 3]]
        return hidden[[0, 3]]

    monkeypatch.setattr(token_selection, "finish_token_selection", finish)
    hidden = torch.arange(4)
    for layer_id in range(3):
        layer = SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_id=layer_id)))
        hidden = token_selection.forward_token_selection_layer(
            native, layer, stale, hidden, batch, capture_output=capture)
    assert row_counts == ([4, 4, 2] if enabled else [4, 4, 4])
    assert events.count((1, "compact")) == int(enabled)
    assert hidden.tolist() == ([3, 6] if enabled else [3, 4, 5, 6])


@pytest.mark.parametrize("enabled", [False, True])
def test_native_logits_handoff_preserves_keywords_and_optional_arguments(enabled):
    from nebula.integrations.sglang.execution.token_selection import forward_token_selection_logits

    original_ids, compact_ids, hidden, head, aux, before, processor = (object() for _ in range(7))
    batch = SimpleNamespace(input_ids=compact_ids)
    if enabled:
        batch.pic_token_selection = object()

    def native(self, input_ids, hidden_states, lm_head, logits_metadata,
               aux_hidden_states=None, hidden_states_before_norm=None):
        assert (self, hidden_states, lm_head, logits_metadata) == (processor, hidden, head, batch)
        assert (aux_hidden_states, hidden_states_before_norm) == (aux, before)
        return input_ids

    expected = compact_ids if enabled else original_ids
    assert forward_token_selection_logits(
        native, processor, original_ids, hidden, head, batch, aux, before) is expected
    assert forward_token_selection_logits(
        native, processor, input_ids=original_ids, hidden_states=hidden, lm_head=head,
        logits_metadata=batch, aux_hidden_states=aux, hidden_states_before_norm=before) is expected


@pytest.mark.parametrize("name, radix_rows", [
    ("cacheblend", 0), ("cacheblend", 5), ("a3", 0), ("a3", 5), ("query_only", 0),
])
def test_gqa_selection_consumes_only_declared_native_projections(monkeypatch, name, radix_rows):
    import torch
    from nebula.algorithms.registry import get_algorithm
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
    from nebula.integrations.sglang.execution import token_selection
    from nebula.integrations.sglang.execution.segment_forward import SegmentWork

    algorithm = (SimpleNamespace(
        settings=SimpleNamespace(needs_fresh_k=False, needs_old_k=False, needs_query_q=True),
        candidate_chunks=lambda chunks: chunks,
    ) if name == "query_only" else get_algorithm(name))
    # Two compile rows precede scoring. Unproven radix rows also take part in scoring.
    hit_row = 2 + radix_rows
    query_row = hit_row + 4
    q = torch.arange((query_row + 1) * 8, dtype=torch.float32).view(-1, 4, 2)
    k = torch.arange((query_row + 1) * 4, dtype=torch.float32).view(-1, 2, 2)
    old = torch.zeros_like(k[:4])
    req = SimpleNamespace(
        pic_hit_segments=[(0, 5, RADIX_PREFIX_SEG0_HASH), (5, 9, b"doc")],
        pic_segments=[(0, 5), (5, 9), (9, 10)],
        pic_segment_entries={b"doc": SimpleNamespace(full_kv_slots=torch.arange(4))},
    )
    works = [
        SegmentWork(0, (3, 5), "chunk", True, "compile", 0, 0, 2, (3, 4), cache_only=True),
    ]
    if radix_rows:
        works.append(SegmentWork(0, (0, 5), "system", True, "score", 2, 2, 7, (0, 1, 2, 3, 4)))
    works.extend([
        SegmentWork(0, (5, 9), "chunk", True, "score", hit_row, hit_row, query_row, (5, 6, 7, 8)),
        SegmentWork(0, (9, 10), "query", False, "score", query_row, query_row, query_row + 1, (9,)),
    ])
    batch = SimpleNamespace(pic_algorithm=algorithm, pic_reqs=[req],
                            pic_token_selection=SimpleNamespace(selected=None),
                            pic_segment_forward=SimpleNamespace(works=works))
    layer = SimpleNamespace(layer_id=1, rotary_emb=object())
    group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(token_selection, "get_parallel", lambda: SimpleNamespace(attn_tp_group=group))
    monkeypatch.setattr(token_selection, "get_token_to_kv_pool",
                        lambda: SimpleNamespace(get_key_buffer=lambda layer_id: old))
    monkeypatch.setattr(token_selection, "_pic_rotate", lambda value, rope, offset: value)
    native_select = (lambda self, state: torch.tensor([5])) if name == "query_only" else type(algorithm).select
    states = []

    def select(self, state):
        states.append(state)
        return native_select(self, state)

    if name == "query_only":
        algorithm.select = lambda state: select(algorithm, state)
    else:
        monkeypatch.setattr(type(algorithm), "select", select)
    token_selection.score_token_selection(layer, q, batch, k=None if name == "query_only" else k)
    state, = states
    assert state.hit_chunks == ((5, 9),)
    assert len(batch.pic_token_selection.selected[0]) == 1
    assert 5 <= batch.pic_token_selection.selected[0][0] < 9
    if name == "query_only":
        assert not state.fresh_k_by_chunk and not state.old_k_by_chunk
        torch.testing.assert_close(state.query_q, q[query_row:])
        return
    expected_k = k[hit_row:query_row]
    if name == "a3":
        torch.testing.assert_close(state.fresh_k_by_chunk[0], expected_k.repeat_interleave(2, dim=1))
        torch.testing.assert_close(state.query_q, q[query_row:])
        assert not state.old_k_by_chunk
    else:
        torch.testing.assert_close(state.fresh_k_by_chunk[0], expected_k)
        torch.testing.assert_close(state.old_k_by_chunk[0], old)
        assert state.fresh_k_by_chunk[0].shape[1] == 2


def test_custom_selection_reads_hit_subspan_with_empty_trailing_query(monkeypatch):
    import torch
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
    from nebula.integrations.sglang.execution import token_selection
    from nebula.integrations.sglang.execution.segment_forward import SegmentWork

    k = torch.arange(4, dtype=torch.float32).view(4, 1, 1)
    q = k + 10

    def select(state):
        assert state.hit_chunks == ((6, 8),)
        assert not state.old_k_by_chunk
        torch.testing.assert_close(state.fresh_k_by_chunk[0], k[1:3])
        torch.testing.assert_close(state.query_q, q[:0])
        return torch.tensor([7])

    algorithm = SimpleNamespace(
        settings=SimpleNamespace(needs_fresh_k=True, needs_old_k=False, needs_query_q=True),
        candidate_chunks=lambda spans: tuple((a + 1, b - 1) for a, b in spans),
        select=select,
    )
    req = SimpleNamespace(pic_hit_segments=[(0, 5, RADIX_PREFIX_SEG0_HASH), (5, 9, b"doc")],
                          pic_segments=[(0, 5), (5, 9), (9, 9)])
    work = SegmentWork(0, (5, 9), "chunk", True, "score", 0, 0, 4, (5, 6, 7, 8))
    batch = SimpleNamespace(pic_algorithm=algorithm, pic_reqs=[req],
                            pic_token_selection=SimpleNamespace(selected=None),
                            pic_segment_forward=SimpleNamespace(works=[work]))
    monkeypatch.setattr(token_selection, "get_parallel", lambda: SimpleNamespace(
        attn_tp_group=SimpleNamespace(world_size=1)))
    monkeypatch.setattr(token_selection, "get_token_to_kv_pool", lambda: None)
    token_selection.score_token_selection(None, q, batch, k=k)
    assert batch.pic_token_selection.selected == [[7]]
