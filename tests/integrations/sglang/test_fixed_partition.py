"""Hard cache quotas do not restrict request-owned execution workspace."""
from types import SimpleNamespace

import pytest
import torch

import nebula.integrations.sglang.cache.picache as picache_module
from nebula.integrations.sglang.cache.picache import PICache, acquire_segment_lock
from nebula.algorithms import get_algorithm
from nebula.algorithms.hypic import HYPICSetting
from nebula.integrations.sglang.serving.segments import segment_hash
from nebula.integrations.sglang.cache.uni_cache import UniCache
from nebula.integrations.sglang.cache.radix import NebulaRadixCache
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.test.test_utils import published_topology

FULL, MAMBA = ComponentType.FULL, ComponentType.MAMBA


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    monkeypatch.setenv("PIC_CACHE_PARTITION", "fixed")
    monkeypatch.setenv("PIC_BACKED_EVICT_FIRST", "0")
    monkeypatch.setenv("PIC_HOST_DEVICE_EVICT_FIRST", "0")
    with published_topology(device="cpu") as args:
        args._mamba_cache_chunk_size = 1
        monkeypatch.setattr(picache_module, "get_server_args", lambda: SimpleNamespace(pic_segment_min_tokens=-1))
        yield


def caches(kv=8, mamba=4, algorithm=None, hybrid=False):
    freed, mamba_freed = [], []
    allocator = SimpleNamespace(size=kv, size_full=kv, page_size=1, device="cpu", free=freed.append,
        free_segment=lambda indices, **_: freed.append(indices),
        free_segments=lambda segments: freed.extend(indices for indices, _ in segments))
    pool = SimpleNamespace(mamba_allocator=SimpleNamespace(size=mamba, free=mamba_freed.append),
        free=lambda req: setattr(req.kv, "req_pool_idx", None),
        req_to_token=torch.arange(100, 164).reshape(1, 64),
        write=lambda index, value: pool.req_to_token.__setitem__(index, value))
    if hybrid:
        from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

        hybrid_pool = object.__new__(HybridReqToTokenPool)
        hybrid_pool.__dict__.update(pool.__dict__)
        hybrid_pool.enable_mamba_extra_buffer = False
        hybrid_pool.mamba_pool = SimpleNamespace(replayssm_write_pos=None)
        pool = hybrid_pool
    pic = PICache(pool, allocator, None, 1, False,
                  algorithm=algorithm if algorithm is not None else get_algorithm(
                      "hypic", HYPICSetting(position_correction=False, recompute_tokens=0)))
    radix = NebulaRadixCache(CacheInitParams(disable=False, req_to_token_pool=pool,
        token_to_kv_pool_allocator=allocator, page_size=1, tree_components=(FULL, MAMBA) if hybrid else (FULL,), tree_core_backend="python"))
    return UniCache(radix, pic), freed, mamba_freed


def insert(pic, tokens, slots=None, mamba=None):
    ids = torch.tensor(tokens)
    return pic._insert_segment(segment_hash(tokens), ids,
        torch.tensor(slots if slots is not None else tokens), mamba)


def req_for(tokens):
    req = SimpleNamespace(rid="quota-release", origin_input_ids=tokens, full_untruncated_fill_ids=tokens,
        refresh_fill_ids=lambda: None, skip_radix_cache_insert=False,
        pic_segments=[(0, len(tokens))], pic_segment_cacheable=[True], pic_miss_segments=[],
        pic_miss_segment_slots={}, pic_segment_entries={}, pic_settled_miss_segments=set(),
        pic_entry_locks={}, pic_pin_published=True, pic_owned_hit_slots={}, pic_borrowed_hit_slots={},
        pic_inflight_tokens=0, pic_inflight_mamba=0,
        extra_key=None, cache_salt=None, priority=0, session=None, session_id=None, kv_rotation_base=None,
        lock=None, last_node=None, finished=lambda: True,
        kv=ReqKvInfo(req_pool_idx=0, kv_committed_len=len(tokens), kv_allocated_len=len(tokens)),
        owned_kv_len=lambda: len(tokens))
    return req


@pytest.mark.parametrize("unified", [False, True])
@pytest.mark.parametrize("cached_rank", [False, True])
def test_scatter_fallback_forces_same_miss_without_evicting_other_hits(unified, cached_rank):
    from nebula.integrations.sglang.serving.request import apply_cache_match
    from nebula.integrations.sglang.transfer.scatter_xfer import _fallback_terminal_segment
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixKey

    uni, freed, _ = caches(kv=32, algorithm=get_algorithm("naive"))
    tokens = [1, 2, 3, 4, 5, 6, 7]
    first = insert(uni.pic, tokens[:3], [21, 22, 23]) if cached_rank else None
    other = insert(uni.pic, tokens[3:6], [24, 25, 26])
    key = RadixKey(tokens)
    if unified and cached_rank:
        uni.radix.insert(InsertParams(key=RadixKey(tokens[:6]), value=torch.arange(30, 36)))
        assert uni.radix.match_prefix(MatchPrefixParams(key=key)).device_prefix_len == 6

    req = req_for(tokens)
    req.pic_segments = [(0, 3), (3, 6), (6, 7)]
    req.pic_segment_cacheable = [True, True, False]
    req.is_pic_combine = True
    # The completed rank has already removed the leg before the deadline vote.
    req.pic_combine = [] if cached_rank else [{"room": 7, "seg_index": 0}]
    req._pic_combine_seg_hashes = {0: segment_hash(tokens[:3])}
    parked = {"req": req, "hashes": list(req._pic_combine_seg_hashes.values())}
    _fallback_terminal_segment(SimpleNamespace(tree_cache=uni), parked, (7, 0), "data deadline")
    assert req._pic_recompute_segments == {0}
    assert req.pic_combine == []

    cache = uni if unified else uni.pic
    for _ in range(2):
        result = cache.match_prefix(MatchPrefixParams(key=key, req=req))
        apply_cache_match(req, result)
        assert result.pic_segment_entries == [None, other, None]
        assert req.pic_miss_segments == [(0, 3), (6, 7)]
        assert req.pic_hit_segments == [(3, 6, other.seg_hash)]
        assert req._pic_prefix_indices.tolist() == [24, 25, 26]
        assert req.pic_segments == [(0, 3), (3, 6), (6, 7)]
        if unified:
            assert req.uni_radix_prefix_len == 0
    assert not freed
    assert uni.pic._entries[other.seg_hash] is other
    if cached_rank:
        assert uni.pic._entries[first.seg_hash] is first
        del req._pic_recompute_segments
        assert uni.pic.match_prefix(MatchPrefixParams(key=key, req=req)).pic_segment_entries[0] is first
        if unified:
            # UniCache scopes the caller key in place; inspect the original native key.
            assert uni.radix.match_prefix(MatchPrefixParams(key=RadixKey(tokens))).device_prefix_len == 6


def test_fixed_pic_cannot_borrow_idle_pc_half():
    uni, _, _ = caches()
    entry = insert(uni.pic, [1, 2, 3, 4, 5])
    assert entry is None
    assert uni.pic.total_size() == 0


def test_fixed_pc_checkpoint_cannot_borrow_idle_pic_half():
    uni, _, _ = caches()
    req = req_for([1, 2, 3, 4, 5])
    uni.checkpoint(req, up_to=5)
    assert uni.radix.full_evictable_size() + uni.radix.full_protected_size() == 0
    assert req.kv.cache_protected_len == 0
    assert not getattr(req, "_pic_radix_adopted", False)


def test_pic_locked_entries_force_rejection_and_duplicate_does_not_double_count():
    uni, freed, _ = caches()
    entry = insert(uni.pic, [1, 2, 3], mamba=1)
    acquire_segment_lock(uni, entry)
    assert insert(uni.pic, [1, 2, 3], [21, 22, 23], 2) is entry
    assert insert(uni.pic, [4, 5], mamba=2) is None
    assert not freed
    assert uni.pic.total_size() == 3


def test_pic_evicts_only_its_own_partition():
    uni, freed, _ = caches()
    first = insert(uni.pic, [1, 2, 3])
    second = insert(uni.pic, [4, 5, 6])
    assert first.seg_hash not in uni.pic._entries
    assert second.seg_hash in uni.pic._entries
    assert [x.tolist() for x in freed] == [[1, 2, 3]]


def test_pic_mamba_quota_is_independent_of_kv_quota():
    uni, _, _ = caches(kv=20, mamba=2)
    first = insert(uni.pic, [1], mamba=1)
    acquire_segment_lock(uni, first)
    assert insert(uni.pic, [2], mamba=2) is None
    assert uni.pic.total_size() == 1


@pytest.mark.parametrize("abort", [False, True])
def test_rejected_public_slots_are_settled_once_at_finish_or_abort(abort):
    uni, freed, mamba_freed = caches(kv=4)
    req = req_for([1, 2, 3])
    req.pic_miss_segments = [(0, 3)]
    req.pic_miss_segment_slots = {(0, 3): (torch.tensor([11, 12, 13]), torch.tensor([21, 22, 23]), 7)}
    uni.pic.add_inflight(6, 1)
    req.pic_inflight_tokens, req.pic_inflight_mamba = 6, 1
    uni.pic.cache_unfinished_req(req)
    uni.pic.cache_unfinished_req(req)
    assert uni.pic._entries == {}
    assert req.pic_settled_miss_segments == {(0, 3)}
    uni.req_to_token_pool.req_to_token[0, :3] = req.pic_miss_segment_slots[(0, 3)][0]
    release_kv_cache(req, uni.pic, checkpoint=not abort)
    assert sorted(x for slots in freed for x in slots.tolist()) == [11, 12, 13, 21, 22, 23]
    assert [x.tolist() for x in mamba_freed] == [[7]]
    assert (uni.pic._inflight_full_tokens, uni.pic._inflight_mamba_slots) == (0, 0)


def test_pc_checkpoint_evicts_its_own_cache_and_duplicate_does_not_grow():
    uni, _, _ = caches()
    first = req_for([1, 2, 3])
    uni.checkpoint(first, up_to=3)
    uni.unlock(first.lock)
    second = req_for([4, 5, 6])
    uni.checkpoint(second, up_to=3)
    assert uni.radix.full_evictable_size() + uni.radix.full_protected_size() == 3
    third = req_for([4, 5, 6])
    uni.checkpoint(third, up_to=3)
    assert uni.radix.full_evictable_size() + uni.radix.full_protected_size() == 3


def test_pc_locked_cache_cannot_be_borrowed_by_new_checkpoint():
    uni, _, _ = caches()
    first = req_for([1, 2, 3])
    uni.checkpoint(first, up_to=3)
    second = req_for([4, 5])
    uni.checkpoint(second, up_to=2)
    assert not getattr(second, "_pic_radix_adopted", False)
    assert uni.radix.full_evictable_size() + uni.radix.full_protected_size() == 3


def test_fixed_and_hicache_are_explicitly_incompatible():
    uni, _, _ = caches()
    with pytest.raises(ValueError, match="fixed.*hierarchical"):
        uni.init_hicache(None, None)


def test_soft_mode_keeps_existing_borrowing(monkeypatch):
    monkeypatch.setenv("PIC_CACHE_PARTITION", "soft")
    uni, _, _ = caches()
    assert insert(uni.pic, [1, 2, 3, 4, 5]) is not None
    req = req_for([1, 2, 3, 4, 5])
    uni.checkpoint(req, up_to=5)
    assert req.kv.cache_protected_len == 5


def test_injected_oversize_segment_is_active_only_until_combine_release():
    from nebula.integrations.sglang.transfer.scatter_xfer import release_combine_holds

    uni, freed, mamba_freed = caches(kv=4)
    tokens = [1, 2, 3]
    entry = uni.pic.inject_received_segment(segment_hash(tokens), torch.tensor(tokens), torch.tensor([21, 22, 23]), 7)
    assert entry.transient
    assert entry.lock_ref == 1
    assert uni.fixed_partition_residency()[1] == (0, 0)
    combine = SimpleNamespace(_pic_combine_hold_hashes=[entry.seg_hash], pic_combine=[])
    release_combine_holds(SimpleNamespace(tree_cache=uni), combine)
    assert uni.pic._entries == {}
    assert [x.tolist() for x in freed] == [[21, 22, 23]]
    assert [x.tolist() for x in mamba_freed] == [[7]]
    release_combine_holds(SimpleNamespace(tree_cache=uni), combine)
    assert len(freed) == len(mamba_freed) == 1


@pytest.mark.parametrize("abort", [False, True])
def test_pc_mamba_quota_keeps_finished_request_owned_state_for_cleanup(abort):
    uni, _, mamba_freed = caches(kv=20, mamba=2, hybrid=True)
    first = req_for([1])
    first.kv.mamba_pool_idx = torch.tensor(1)
    uni.checkpoint(first, up_to=1)
    assert uni.fixed_partition_residency()[0] == (1, 1)
    second = req_for([2])
    second.kv.mamba_pool_idx = torch.tensor(2)
    if not abort:
        uni.checkpoint(second, up_to=1)
        assert not getattr(second, "_pic_radix_adopted", False)
    uni.on_release(second, checkpointed=not abort)
    assert [x.tolist() for x in mamba_freed] == [[2]]
    assert second.kv.mamba_pool_idx is None
    assert uni.fixed_partition_residency()[0] == (1, 1)


def test_pc_hybrid_duplicate_keeps_one_checkpoint_slot():
    uni, _, mamba_freed = caches(kv=20, mamba=2, hybrid=True)
    for slot in (1, 2):
        req = req_for([1, 2])
        req.kv.mamba_pool_idx = torch.tensor(slot)
        uni.checkpoint(req, up_to=2)
    assert uni.fixed_partition_residency()[0] == (2, 1)
    assert [x.tolist() for x in mamba_freed] == [[2]]


def test_transient_segment_is_not_advertised_as_retained_cache():
    uni, _, _ = caches(kv=4)
    uni.pic.inject_received_segment(segment_hash([1, 2, 3]), torch.tensor([1, 2, 3]), torch.tensor([21, 22, 23]), 7)
    assert uni.pic.resident_seg_token_hashes() == []
    assert uni.pic.resident_seg_tiers() == {}
    assert uni.pic.resident_seg_hashes() == []
    assert uni.pic._pic_residency_deltas == {}


def test_pending_transfer_keeps_transient_source_alive_through_write_handoff(monkeypatch):
    from nebula.integrations.sglang.transfer import scatter_xfer

    uni, freed, _ = caches(kv=4)
    entry = uni.pic.inject_received_segment(segment_hash([1, 2, 3]), torch.tensor([1, 2, 3]), torch.tensor([21, 22, 23]), 7)
    item = dict(room="r", seg_index=0, seg_hash=entry.seg_hash, deadline=float("inf"), hold_released=False)
    scheduler = SimpleNamespace(tree_cache=uni, _pic_push_pending=[item], _pic_scatter_handles={("r", 0): SimpleNamespace()})
    def start(*args):
        assert entry.seg_hash in uni.pic._entries
        assert entry.lock_ref == 1
        acquire_segment_lock(uni, entry)
    monkeypatch.setattr(scatter_xfer, "_start_write", start)
    scatter_xfer.try_push_pending(scheduler)
    assert entry.lock_ref == 1 and not freed
    from nebula.integrations.sglang.cache.picache import release_segment_lock
    release_segment_lock(uni, entry)
    assert uni.pic._entries == {} and len(freed) == 1


@pytest.mark.parametrize("abort", [False, True])
def test_computed_scatter_over_quota_is_released_on_finish_or_abort(abort):
    uni, freed, mamba_freed = caches(kv=4)
    req = req_for([1, 2, 3])
    req.pic_scatter_single_seg = True
    req.pic_miss_segments = [(0, 3)]
    req.pic_miss_segment_slots = {(0, 3): (torch.tensor([11, 12, 13]), torch.tensor([21, 22, 23]), 7)}
    uni.pic.add_inflight(6, 1)
    req.pic_inflight_tokens, req.pic_inflight_mamba = 6, 1
    uni.pic.cache_unfinished_req(req)
    entry = req.pic_segment_entries[segment_hash([1, 2, 3])]
    assert entry.transient and entry.lock_ref == 1
    uni.req_to_token_pool.req_to_token[0, :3] = req.pic_miss_segment_slots[(0, 3)][0]
    release_kv_cache(req, uni.pic, checkpoint=not abort)
    assert uni.pic._entries == {}
    assert sorted(x for slots in freed for x in slots.tolist()) == [11, 12, 13, 21, 22, 23]
    assert [x.tolist() for x in mamba_freed] == [[7]]
    assert (uni.pic._inflight_full_tokens, uni.pic._inflight_mamba_slots) == (0, 0)


def test_pc_hybrid_kv_quota_rejects_even_when_mamba_has_capacity():
    uni, _, mamba_freed = caches(kv=4, mamba=8, hybrid=True)
    req = req_for([1, 2, 3])
    req.kv.mamba_pool_idx = torch.tensor(1)
    uni.checkpoint(req, up_to=3)
    assert uni.fixed_partition_residency()[0] == (0, 0)
    uni.on_release(req, checkpointed=True)
    assert [x.tolist() for x in mamba_freed] == [[1]]


def test_pc_replayssm_checkpoint_uses_effective_state_boundary_for_quota():
    uni, _, _ = caches(kv=20, mamba=2, hybrid=True)
    first = req_for([1, 2, 3])
    first.kv.mamba_pool_idx = torch.tensor(1)
    uni.checkpoint(first, up_to=3)
    uni.req_to_token_pool.mamba_pool.replayssm_write_pos = torch.tensor([0, 0, 1])
    second = req_for([1, 2, 3])
    second.kv.mamba_pool_idx = torch.tensor(2)
    uni.checkpoint(second, up_to=3)
    assert not getattr(second, "_pic_radix_adopted", False)
    assert uni.fixed_partition_residency()[0] == (3, 1)


@pytest.mark.parametrize("checkpoint", [True, False])
def test_native_release_frees_declined_checkpoint_and_abort_exactly_once(checkpoint):
    uni, freed, mamba_freed = caches(kv=4)
    req = req_for([1, 2, 3])
    uni.req_to_token_pool.req_to_token[0, :3] = torch.tensor([11, 12, 13])
    req.pic_miss_segments = [(0, 3)]
    req.pic_miss_segment_slots = {(0, 3): (torch.tensor([11, 12, 13]), torch.tensor([21, 22, 23]), 7)}
    uni.pic.add_inflight(6, 1)
    req.pic_inflight_tokens, req.pic_inflight_mamba = 6, 1
    release_kv_cache(req, uni, checkpoint=checkpoint)
    assert uni.pic._entries == {} and uni.fixed_partition_residency()[0] == (0, 0)
    assert sorted(x for slots in freed for x in slots.tolist()) == [11, 12, 13, 21, 22, 23]
    assert [x.tolist() for x in mamba_freed] == [[7]]
    assert (uni.pic._inflight_full_tokens, uni.pic._inflight_mamba_slots) == (0, 0)
    assert req.kv.is_kv_released


def test_declined_radix_adoption_releases_only_this_requests_shared_hold():
    uni, _, _ = caches()
    first = req_for([1, 2, 3])
    uni.checkpoint(first, up_to=3)
    entry = insert(uni.pic, [9])
    acquire_segment_lock(uni, entry, 2)  # This request and another active request.
    declined = req_for([4, 5])
    declined.pic_segment_entries = {entry.seg_hash: entry}
    declined.pic_entry_locks = {entry.seg_hash: (entry, 1)}
    release_kv_cache(declined, uni, checkpoint=True)
    assert entry.lock_ref == 1


def test_fixed_partition_acks_valid_half_share_updates_without_changing_quotas():
    uni, _, _ = caches()
    quotas = uni._fixed_quotas
    assert uni.set_cache_partition(0.5, 1)
    assert uni.set_cache_partition(0.5, 1)
    assert uni.set_cache_partition(0.5, 2)
    for share, version in ((0.4, 3), (0.6, 3), (0.5, 1), (True, 3), (0.5, True), (0.5, -1), (0.5, 2**64)):
        assert not uni.set_cache_partition(share, version)
    assert uni._dynamic_cache_p == 0.5 and uni._dynamic_cache_version == 2
    assert uni._fixed_quotas == quotas


def test_native_declined_checkpoint_releases_transferred_radix_match_lock():
    uni, freed, _ = caches(kv=4)
    first = req_for([1])
    uni.checkpoint(first, up_to=1)
    uni.unlock(first.lock)
    req = req_for([1, 2, 3])
    req.last_node, req.uni_radix_prefix_len = first.last_node, 1
    uni.inc_lock_ref(req)
    assert uni.radix.full_protected_size() == 1
    uni.req_to_token_pool.req_to_token[0, :3] = torch.tensor([100, 11, 12])
    release_kv_cache(req, uni, checkpoint=True)
    assert uni.radix.full_protected_size() == 0
    assert uni.radix.full_evictable_size() == 1
    assert req.lock is None and req._pic_radix_lock is None
    assert [x.tolist() for x in freed] == [[11, 12]]


def test_fixed_partition_rejects_disabled_unicache(monkeypatch):
    from nebula.integrations.sglang.cache.factory import build_cache

    monkeypatch.setenv("PIC_DISABLE_UNICACHE", "1")
    uni, _, _ = caches()
    ctx = SimpleNamespace(server_args=SimpleNamespace(page_size=1, disaggregation_mode=None,
            pic_enable=True, pic_checkpoint_algo=None, pic_redknot_enable=False),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen3_5MoeForCausalLM"])),
        params=SimpleNamespace(req_to_token_pool=uni.req_to_token_pool, token_to_kv_pool_allocator=uni.token_to_kv_pool_allocator))
    with pytest.raises(ValueError, match="fixed.*PIC_DISABLE_UNICACHE"):
        build_cache(ctx)


def test_transient_request_lock_counts_preserve_dma_owner():
    uni, freed, _ = caches(kv=4)
    entry = uni.pic.inject_received_segment(segment_hash([1, 2, 3]),
        torch.tensor([1, 2, 3]), torch.tensor([21, 22, 23]), None)
    req = req_for([1, 2, 3])
    uni.pic._acquire_req_entry_lock(req, entry)
    uni.pic._acquire_req_entry_lock(req, entry)
    uni.pic.dec_lock_ref(req)
    assert entry.lock_ref == 2
    uni.pic.release_req_segment_locks(req)
    assert entry.lock_ref == 1 and not freed
    from nebula.integrations.sglang.cache.picache import release_segment_lock
    release_segment_lock(uni, entry)
    assert uni.pic._entries == {} and len(freed) == 1
