"""Execution hit views never narrow the storage owner's allocation record."""
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from nebula.algorithms.interface import FullAttentionPIC
import nebula.integrations.sglang.cache.allocation as allocation
import nebula.integrations.sglang.cache.allocation as storage


def allocate_hit(monkeypatch, *, hybrid, seam):
    table = torch.full((1, 16), -1, dtype=torch.int32)
    pool = SimpleNamespace(
        req_to_token=table,
        write=lambda index, value: table.__setitem__(index, value),
    )
    if hybrid:
        pool.mamba_allocator = object()
    request = SimpleNamespace(
        pic_hit_segments=[(10, 16, "chunk")], pic_miss_segments=[],
        pic_segments=[(10, 16)], pic_hit_seam_positions={(10, 16): seam},
        pic_miss_token_positions=torch.tensor(seam, dtype=torch.int64),
        pic_segment_entries={"chunk": SimpleNamespace(full_kv_slots=torch.arange(100, 106))},
    )
    settings = SimpleNamespace(position_correction=True, recompute_positions=True, keep_published_kv=True)
    cache = SimpleNamespace(
        algorithm=Mock(spec=FullAttentionPIC, settings=settings),
        add_inflight=lambda *args: None,
    )
    batch = SimpleNamespace(tree_cache=cache, req_to_token_pool=pool, reqs=[request], device="cpu")
    monkeypatch.setattr(allocation, "alloc_req_slots", lambda *args: [0])
    monkeypatch.setattr(allocation, "alloc_token_slots", lambda cache, count: torch.arange(200, 200 + count))
    monkeypatch.setattr(storage, "get_server_args", lambda: SimpleNamespace(pic_segment_min_tokens=-1))
    output, _, _ = storage.alloc_for_extend(batch)
    assert output.dtype == torch.int64
    assert request.pic_owned_hit_slots[10, 16].tolist() == [200, 201, 202, 203, 204, 205]
    assert request.pic_inflight_tokens == 6
    assert request.pic_inflight_mamba == 0
    assert request.pic_borrowed_hit_slots == {}
    slots = request.pic_owned_hit_slots[10, 16]
    return slots, table[0, 10:16], output


def test_hybrid_seams_keep_full_slot_ownership(monkeypatch):
    private, request_slots, output = allocate_hit(monkeypatch, hybrid=True, seam=[10, 15])
    assert private.tolist() == request_slots.tolist() == [200, 201, 202, 203, 204, 205]
    assert output.tolist() == [200, 205]


def test_hybrid_zero_seam_keeps_full_mapping(monkeypatch):
    private, request_slots, output = allocate_hit(monkeypatch, hybrid=True, seam=[])
    assert torch.equal(private, request_slots) and len(private) == 6
    assert output.numel() == 0


def test_nonhybrid_only_forwards_the_seams(monkeypatch):
    private, request_slots, output = allocate_hit(monkeypatch, hybrid=False, seam=[10, 15])
    assert torch.equal(private, request_slots)
    assert request_slots.tolist() == [200, 201, 202, 203, 204, 205]
    assert output.tolist() == [200, 205]


def test_nonhybrid_all_seams_keep_full_ownership(monkeypatch):
    private, request_slots, output = allocate_hit(monkeypatch, hybrid=False, seam=list(range(10, 16)))
    assert torch.equal(private, request_slots)
    assert torch.equal(output, request_slots)
