"""Lightning SegmentForward planning and recurrent composition."""
import weakref
from types import SimpleNamespace

import pytest
import torch

from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
from nebula.algorithms import get_algorithm
from nebula.integrations.sglang.execution.segment_forward import SegmentForward, SegmentWork


def batch(*, works=(), hits=(), misses=(), miss_slots=None, algorithm=None):
    total = works[-1].row_end if works else 0
    rows = torch.arange(total)
    return SimpleNamespace(
        pic_segment_forward=SegmentForward(rows, rows, rows, [total], list(works)),
        pic_algorithm=algorithm or get_algorithm("naive"),
        batch_size=1, pic_reqs=[SimpleNamespace(
            pic_hit_segments=[(s, e, key) for s, e, key, _ in hits],
            pic_segment_entries={key: SimpleNamespace(mamba_state_slot=slot) for _, _, key, slot in hits},
            pic_miss_segments=list(misses),
            pic_miss_segment_slots={span: (None, None, (miss_slots or {}).get(span)) for span in misses},
        )],
    )


def work(kind, span, begin, end, *, dummy=0, role="chunk"):
    real = tuple(range(span[0], span[0] + end - begin - dummy))
    return SegmentWork(0, span, role, role == "chunk" or kind == "compile", kind,
                       begin, begin + dummy, end, real)


def test_plan_rejects_legacy_batches():
    from nebula.integrations.sglang.attention.lightning import LightningPICMixin

    legacy = batch(hits=[(0, 4, b"hit", 1)])
    del legacy.pic_segment_forward
    with pytest.raises(ValueError, match="requires a SegmentForward"):
        LightningPICMixin().init_pic_metadata(legacy)


def test_plan_refreshes_cached_slots_for_each_batch():
    from nebula.integrations.sglang.attention.lightning import LightningPICMixin

    backend = LightningPICMixin()
    first = batch(hits=[(0, 4, b"first", 1)])
    plan_ref = weakref.ref(first.pic_segment_forward)
    backend.init_pic_metadata(first)
    assert backend._pic_plan.orders[0][0]["slot"] == 1
    del first
    backend.init_pic_metadata(batch(hits=[(0, 4, b"second", 2)]))
    assert backend._pic_plan.orders[0][0]["slot"] == 2
    assert plan_ref() is None


@pytest.mark.parametrize("compose, expected", [
    ("naive", 18), ("transition", 11.6875),
])
def test_lightning_seeds_misses_before_ordered_composition(compose, expected):
    import torch

    from nebula.integrations.sglang.attention.lightning import compose_lightning_segments

    steps = [{"kind": "hit", "length": 1},
             {"kind": "miss", "length": 2, "forward_row": 0},
             {"kind": "hit", "length": 3}]
    initial = torch.zeros(1, 1, 1, 1)
    values = {1: 2, 2: 5, 3: 11}
    result = compose_lightning_segments(
        steps, get_algorithm("naive") if compose == "naive" else HYPICAlgorithm(HYPICSetting(position_correction=False, recompute_tokens=0)), torch.zeros(1, 1, 1), initial,
        lambda step: torch.full((1, 1, 1), values[step["length"]]),
        lambda length: pytest.fail("addition must not calculate decay")
        if compose == "naive" else 0.5 ** length,
    )
    assert initial.item() == 2
    assert result.item() == expected


def test_lightning_fused_hits_skip_scalar_loads_and_seed_next_miss():
    import torch

    from nebula.integrations.sglang.attention.lightning import compose_lightning_segments

    steps = [{"kind": "hit"}, {"kind": "hit"}, {"kind": "miss", "forward_row": 0}]
    loaded = []
    initial = torch.zeros(1, 1, 1, 1)

    def load(step):
        loaded.append(step)
        return torch.full((1, 1, 1), 5)

    result = compose_lightning_segments(
        steps, get_algorithm("naive"), torch.zeros(1, 1, 1), initial, load, None,
        compose_cached_hits=lambda state, steps, index: (state + 4, 2) if index == 0 else None,
    )
    assert loaded == [steps[2]]
    assert initial.item() == 4
    assert result.item() == 9


def test_lightning_seam_seeds_output_but_advances_through_full_cached_state():
    import torch

    from nebula.integrations.sglang.attention.lightning import compose_lightning_segments

    initial = torch.zeros(2, 1, 1, 1)
    steps = [
        {"kind": "miss", "forward_row": 0, "length": 1},
        {"kind": "hit", "forward_row": 1, "length": 2},
        {"kind": "hit", "length": 3},
    ]
    contributions = {1: 3.0, 2: 7.0, 3: 11.0}
    def load(step):
        if step["length"] == 2:
            assert initial[1].item() == 5  # Seed seam before reading the full hit.
        return torch.full((1, 1, 1), contributions[step["length"]])

    state = compose_lightning_segments(
        steps, HYPICAlgorithm(HYPICSetting(position_correction=False, recompute_tokens=0)), torch.full((1, 1, 1), 2.0),
        initial, load, lambda length: 1.0,
    )
    assert initial.flatten().tolist() == [2, 5]
    assert state.item() == 23  # Seam output does not add its state twice.


def lightning_backend(pool):
    from nebula.integrations.sglang.attention.lightning import LightningPICMixin

    backend = LightningPICMixin()
    backend.linear_backend, backend.kv_cache_dtype_str = "seg_la", "auto"
    backend.req_to_token_pool = SimpleNamespace(mamba2_layer_cache=lambda _: SimpleNamespace(temporal=pool))
    backend.forward_metadata = SimpleNamespace(mamba_cache_indices=torch.tensor([len(pool) - 1]))
    backend.tp_slope = torch.zeros(1, 1, 1, 1)
    backend._pic_decay_cache = {}
    return backend


def test_lightning_hit_reads_reused_state_slot():
    pool = torch.zeros(3, 1, 1, 1)
    backend = lightning_backend(pool)
    fb = batch(hits=[(0, 1, b"new", 1)])
    backend.init_pic_metadata(fb)
    pool[1] = 7  # DMA wrote a new segment into this physical slot after planning.
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=1, v_head_dim=1)
    empty = torch.empty(0, 1, 1)
    backend.forward_extend_naive(empty, empty, empty, layer, fb)
    assert pool[2].item() == 7


@pytest.mark.parametrize("dummy", [0, 4])
def test_dummy_global_state_replays_published_canonical_state(dummy, monkeypatch):
    from nebula.integrations.sglang.attention import lightning

    pool = torch.zeros(3, 1, 2, 1)
    fresh = torch.tensor([[[3.123], [-1.234]]])
    angles = torch.arange(32)[:, None] * 0.3
    rope = lightning.RopeArgs(True, torch.cat([angles.cos(), angles.sin()], -1).bfloat16(), True, 2)
    fb = batch(works=[work("compile", (9, 10), 0, 1 + dummy, dummy=dummy),
                      work("link", (10, 11), 1 + dummy, 2 + dummy, role="query")],
               misses=[(9, 10), (10, 11)], miss_slots={(9, 10): 1},
               algorithm=HYPICAlgorithm(HYPICSetting(recompute_tokens=0, dummy_tokens=dummy)))
    backend = lightning_backend(pool)
    backend.pic_state_needs_rope_rerotate = True
    backend.init_pic_metadata(fb)
    calls = []

    def run(q, s, meta, **kwargs):
        if not calls:
            s[int(dummy > 0)].copy_(fresh)
        calls.append(meta)
        return q.new_zeros(q.shape[0], 1, 1)

    monkeypatch.setattr(lightning, "seg_la_fwd", run)
    q = torch.zeros(2 + dummy, 1, 1)
    backend.forward_extend_hypic(
        q, q, q, SimpleNamespace(layer_id=0, tp_q_head_num=1, v_head_dim=1), fb,
        pic_rope_cos_sin_cache=rope.cos_sin_cache, pic_rope_rotary_dim=rope.rotary_dim,
    )
    expected = lightning.rotate_lightning_state(pool[1], 9, rope)
    torch.testing.assert_close(pool[2], expected, rtol=0, atol=0)
    assert calls[0] is calls[1]


@pytest.mark.parametrize("max_rows", [2, 64])
def test_cold_ring_seam_replaces_the_cached_prefix_in_state_composition(max_rows, monkeypatch):
    from nebula.integrations.sglang.attention import lightning

    fb = batch(works=[work("compile", (0, 2), 0, 2, role="system"),
                      work("compile", (2, 6), 2, 6),
                      work("link", (2, 6), 6, 7),
                      work("link", (6, 7), 7, 8, role="query")],
               misses=[(0, 2), (2, 6), (6, 7)], miss_slots={(0, 2): 0, (2, 6): 1},
               algorithm=HYPICAlgorithm(HYPICSetting(recompute_tokens=1)))
    pool = torch.zeros(4, 1, 1, 1)
    backend = lightning_backend(pool)
    monkeypatch.setenv("PIC_LIGHTNING_BATCH_MISS_MAX_SEGMENTS", str(max_rows))
    backend.init_pic_metadata(fb)
    calls = []
    groups = backend._pic_plan.groups
    cold_states = torch.tensor([2, 100, 7, 3, 13]).view(5, 1, 1, 1)

    def run(q, s, **kwargs):
        if len(calls) < len(groups):
            s.copy_(cold_states[groups[len(calls)][0]])
        calls.append(s.clone())
        return q.new_zeros(q.shape[0], 1, 1)

    monkeypatch.setattr(lightning, "seg_la_fwd", run)
    assert torch.cat([meta.q_lengths for _, _, meta in groups]).tolist() == [2, 1, 3, 1, 1]
    assert backend._pic_plan.published == [(0, 0, 0), (2, 1, 0)]
    q = torch.zeros(8, 1, 1)
    backend.forward_extend_hypic(q, q, q, SimpleNamespace(layer_id=0, tp_q_head_num=1, v_head_dim=1), fb)
    assert torch.cat(calls[len(groups):]).flatten().tolist() == [0, 0, 100, 2, 12]
    assert pool[3].item() == 25


def test_naive_global_lightning_rows_evolve_the_prefix_instead_of_adding_only():
    import torch
    from nebula.integrations.sglang.attention.lightning import compose_lightning_segments
    initial = torch.zeros(1,1,1,1)
    steps = [{'kind':'hit','length':1},
             {'kind':'miss','length':2,'forward_row':0,'contextual':True},
             {'kind':'hit','length':3}]
    result = compose_lightning_segments(steps,get_algorithm('naive'),torch.zeros(1,1,1),initial,
        lambda step:torch.full((1,1,1),{1:2,2:5,3:11}[step['length']]),lambda length: .5**length)
    assert initial.item() == 2
    assert result.item() == 16.5
