from types import SimpleNamespace

import torch
import pytest
import nebula.integrations.sglang.cache.picache as picache
from nebula.integrations.sglang.cache.picache import PICache, acquire_segment_lock
from nebula.integrations.sglang.serving.segments import segment_hash
from nebula.algorithms import get_algorithm
from nebula.algorithms.hypic import HYPICSetting


class _Args:
    pic_segment_min_tokens = -1


def _pc():
    picache.get_server_args = lambda: _Args()

    class A:
        page_size = 1
        device = "cpu"
        def available_size(self): return 4096
        def alloc(self, n): return torch.arange(n, dtype=torch.int64)
        def free(self, idx): self.last_free = idx
    class M:
        def available_size(self): return 64
        def free(self, idx): self.last_free = idx

    allocator = A()
    mamba = M()

    class R:
        mamba_allocator = mamba

        def write(self, indices, values):
            self.last_write = (indices, values)

    return PICache(R(), allocator, mamba, page_size=1, disable=False, algorithm=get_algorithm("naive")), A, M


def _allocate_state(pc, req, *, pin_published=False):
    """Supply the resource facts normally recorded by request init + allocation."""
    req.pic_entry_locks = {}
    req._pic_locks_released = False
    req.pic_owned_hit_slots = {}
    req.pic_borrowed_hit_slots = {}
    req.pic_pin_published = pin_published
    slots = getattr(req, "pic_miss_segment_slots", None) or {}
    req.pic_inflight_tokens = sum(
        private.numel() + (public.numel() if public is not None else 0)
        for private, public, _mamba in slots.values()
    )
    req.pic_inflight_mamba = sum(mamba is not None for _private, _public, mamba in slots.values())
    pc.add_inflight(req.pic_inflight_tokens, req.pic_inflight_mamba)


def _release_private_row(pc, req, slots):
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.test.test_utils import published_topology

    length = slots.numel()
    req.kv = ReqKvInfo(req_pool_idx=0, kv_committed_len=length, kv_allocated_len=length)
    req.owned_kv_len = lambda: length
    req.skip_radix_cache_insert = False
    req.refresh_fill_ids = lambda: None
    req.finished = lambda: True
    req.lock = None
    req.pic_borrowed_hit_slots = {}
    pc._active_kv_reqs[id(req.kv)] = req
    pc.req_to_token_pool.req_to_token = slots.unsqueeze(0)
    pc.req_to_token_pool.free = lambda req: setattr(req.kv, "req_pool_idx", None)
    allocator = pc.token_to_kv_pool_allocator
    allocator.free_segments = lambda segments: allocator.free(segments[0][0])
    with published_topology(device="cpu"):
        release_kv_cache(req, pc, checkpoint=True)


def test_cache_unfinished_req_inserts_miss_segments():
    pc, _, _ = _pc()
    seg_ids = [1, 2, 3]
    h = segment_hash(seg_ids)

    class Req:
        pass
    req = Req()
    req.origin_input_ids = seg_ids + [4, 5]
    req.pic_segments = [(0, 3), (3, 5)]
    req.pic_segment_cacheable = [True, False]
    req.pic_miss_segments = [(0, 3)]
    req.pic_segment_entries = {}
    req.pic_settled_miss_segments = set()
    req.pic_miss_segment_slots = {
        (0, 3): (
            torch.tensor([877, 878, 879], dtype=torch.int64),  # private
            torch.tensor([777, 778, 779], dtype=torch.int64),  # public -> entry
            99,
        )
    }

    _allocate_state(pc, req, pin_published=False)
    pc.cache_unfinished_req(req)
    assert h in pc._entries
    e = pc._entries[h]
    assert e.full_kv_slots.tolist() == [777, 778, 779]  # entry owns PUBLIC
    assert e.mamba_state_slot == 99
    assert h in req.pic_segment_entries


@pytest.mark.parametrize("has_state", [True, False])
def test_cache_unfinished_req_inserts_single_segment(has_state):
    pc, _, _ = _pc()
    copies = []
    if not has_state:
        pc.mamba_allocator = None
        pc.token_to_kv_pool_allocator.translate_kv_indices_for_transfer = lambda indices: indices
        pc.token_to_kv_pool_allocator.get_kvcache = lambda: SimpleNamespace(
            move_kv_cache=lambda dst, src: copies.append((dst.tolist(), src.tolist())))
    seg_ids = [1, 2, 3]
    h = segment_hash(seg_ids)

    class Req:
        pass

    req = Req()
    req.origin_input_ids = seg_ids
    req.pic_segments = [(0, 3)]
    req.pic_segment_cacheable = [True]
    req.pic_miss_segments = [(0, 3)]
    req.pic_segment_entries = {}
    req.pic_settled_miss_segments = set()
    req.pic_miss_segment_slots = {
        (0, 3): (
            torch.tensor([877, 878, 879], dtype=torch.int64),  # private
            torch.tensor([777, 778, 779], dtype=torch.int64),  # public -> entry
            99 if has_state else None,
        )
    }

    _allocate_state(pc, req, pin_published=False)
    pc.cache_unfinished_req(req)
    assert h in pc._entries
    assert pc._entries[h].full_kv_slots.tolist() == [777, 778, 779]
    assert copies == ([] if has_state else [([777, 778, 779], [877, 878, 879])])


def test_cache_unfinished_req_idempotent_frees_dup():
    pc, A, M = _pc()
    seg_ids = [1, 2, 3]
    h = segment_hash(seg_ids)
    pre = pc._insert_segment(h, torch.tensor(seg_ids), torch.tensor([100,101,102]), 5)

    class Req: pass
    req = Req()
    req.origin_input_ids = seg_ids + [4]
    req.pic_segments = [(0, 3), (3, 4)]
    req.pic_segment_cacheable = [True, False]
    req.pic_miss_segments = [(0, 3)]
    req.pic_segment_entries = {}
    req.pic_settled_miss_segments = set()
    dup_slots = torch.tensor([200, 201, 202], dtype=torch.int64)  # public (freed on dup)
    dup_priv = torch.tensor([210, 211, 212], dtype=torch.int64)
    req.pic_miss_segment_slots = {(0, 3): (dup_priv, dup_slots, 6)}
    req.kv = SimpleNamespace(req_pool_idx=0, mamba_pool_idx=None)

    _allocate_state(pc, req, pin_published=False)
    pc.cache_unfinished_req(req)
    assert pc._entries[h] is pre
    assert req.pic_segment_entries[h] is pre
    assert hasattr(pc.token_to_kv_pool_allocator, "last_free")


def test_combine_miss_keeps_context_dependent_snapshot_private():
    pc, _, _ = _pc()
    pc._seg_token_hash_from_ids = lambda ids: 1000 + int(ids[0])
    context_ids = [1, 2, 3]
    query_ids = [4, 5]
    context_hash = segment_hash(context_ids)
    query_hash = segment_hash(query_ids)

    req = SimpleNamespace(
        origin_input_ids=context_ids + query_ids,
        pic_segments=[(0, 3), (3, 5)],
        pic_segment_cacheable=[True, False],
        pic_miss_segments=[(0, 3), (3, 5)],
        pic_segment_entries={},
        pic_settled_miss_segments=set(),
        pic_miss_segment_slots={
            (0, 3): (torch.tensor([90, 91, 92]), torch.tensor([100, 101, 102]), 10),
            (3, 5): (torch.tensor([103, 104]), None, 11),  # query: no public
        },
        is_pic_combine=True,
    )

    _allocate_state(pc, req, pin_published=False)
    pc.cache_unfinished_req(req)

    assert context_hash not in pc._entries
    assert query_hash not in pc._entries
    assert pc._pic_residency_deltas == {}
    assert req.pic_inflight_tokens == 5
    assert req.pic_inflight_mamba == 1  # Query snapshot remains request-owned.


@pytest.mark.parametrize("stale", [False, True])
def test_inline_stale_combine_publishes_only_independent_original_snapshot(stale):
    pc, _, _ = _pc()
    pc._seg_token_hash_from_ids = lambda ids: 1000 + int(ids[0])
    req = SimpleNamespace(
        origin_input_ids=[1, 2, 3, 4, 5],
        pic_segments=[(0, 3), (3, 5)],
        pic_segment_cacheable=[True, False],
        pic_miss_segments=[(0, 3), (3, 5)],
        pic_segment_entries={}, pic_settled_miss_segments=set(),
        pic_miss_segment_slots={
            (0, 3): (torch.tensor([90, 91, 92]), torch.tensor([100, 101, 102]), 10),
            (3, 5): (torch.tensor([103, 104]), None, 11),
        },
        is_pic_combine=True,
        _pic_inline_recompute_spans={(0, 3)} if stale else set(),
    )
    _allocate_state(pc, req, pin_published=False)
    pc.cache_unfinished_req(req)
    key = pc.segment_key(req, (0, 3))
    assert (key in pc._entries) is stale
    assert pc.segment_key(req, (3, 5)) not in pc._entries
    if stale:
        entry = pc._entries[key]
        assert entry.full_kv_slots.tolist() == [100, 101, 102]
        assert entry.mamba_state_slot == 10
        assert entry.seg_token_hash == 1001
        assert not entry.is_replica
        assert pc._pic_residency_deltas[1001].op == "store"
        assert entry.hit_count == 1
    else:
        assert pc._pic_residency_deltas == {}


def test_last_query_segment_skipped_with_list_typed_segments():
    """Regression (7p1d rope scatter crash): routed requests arrive with
    pic_segments as lists-of-lists (JSON/msgpack over the wire), not tuples.
    cache_unfinished_req must still recognize and skip the last (query)
    segment. Comparing the (start, end) tuple against a list entry silently
    failed, so the query segment got cached — harmless in transition, but a
    'must have a public slot' assertion crash in rope modes."""
    pc, _, _ = _pc()
    pc._seg_token_hash_from_ids = lambda ids: 1000 + int(ids[0])
    context_ids = [1, 2, 3]
    query_ids = [4, 5]
    context_hash = segment_hash(context_ids)
    query_hash = segment_hash(query_ids)

    req = SimpleNamespace(
        origin_input_ids=context_ids + query_ids,
        pic_segments=[[0, 3], [3, 5]],  # LISTS, as after wire deserialization
        pic_segment_cacheable=[True, False],
        pic_miss_segments=[(0, 3), (3, 5)],
        pic_segment_entries={},
        pic_settled_miss_segments=set(),
        pic_miss_segment_slots={
            (0, 3): (torch.tensor([90, 91, 92]), torch.tensor([100, 101, 102]), 10),
            (3, 5): (torch.tensor([103, 104]), None, 11),  # query: no public
        },
        is_pic_combine=True,
    )

    _allocate_state(pc, req, pin_published=False)
    pc.cache_unfinished_req(req)

    assert context_hash not in pc._entries  # Combine MISS is prefix-dependent.
    assert query_hash not in pc._entries  # last/query segment still skipped


def test_combine_miss_does_not_advertise_existing_unrelated_snapshot():
    pc, _, _ = _pc()
    pc._seg_token_hash_from_ids = lambda _ids: 2001
    seg_ids = [1, 2, 3]
    seg_hash = segment_hash(seg_ids)
    existing = pc._insert_segment(
        seg_hash,
        torch.tensor(seg_ids),
        torch.tensor([10, 11, 12]),
        5,
    )
    req = SimpleNamespace(
        origin_input_ids=seg_ids + [4],
        pic_segments=[(0, 3), (3, 4)],
        pic_segment_cacheable=[True, False],
        pic_miss_segments=[(0, 3)],
        pic_segment_entries={},
        pic_settled_miss_segments=set(),
        pic_miss_segment_slots={
            (0, 3): (torch.tensor([20, 21, 22]), torch.tensor([20, 21, 22]), 6),
        },
        kv=SimpleNamespace(req_pool_idx=0, mamba_pool_idx=None),
        is_pic_combine=True,
    )

    _allocate_state(pc, req, pin_published=False)
    pc.cache_unfinished_req(req)

    assert pc._entries[seg_hash] is existing
    assert existing.seg_token_hash is None
    assert pc._pic_residency_deltas == {}


def test_flag_overrides_position_last_seg_cacheable():
    """Engine obeys pic_segment_cacheable, not position. When the LAST segment is
    flagged cacheable, it MUST be cached — the positional 'skip last seg' rule is
    gone from the engine (cacheability is decided upstream)."""
    pc, _, _ = _pc()
    a_ids = [1, 2, 3]
    b_ids = [4, 5]
    a_hash = segment_hash(a_ids)
    b_hash = segment_hash(b_ids)
    req = SimpleNamespace(
        origin_input_ids=a_ids + b_ids,
        pic_segments=[(0, 3), (3, 5)],
        pic_segment_cacheable=[True, True],  # LAST seg cacheable per flag
        pic_miss_segments=[(0, 3), (3, 5)],
        pic_segment_entries={},
        pic_settled_miss_segments=set(),
        pic_miss_segment_slots={
            (0, 3): (torch.tensor([80, 81, 82]), torch.tensor([100, 101, 102]), 10),
            (3, 5): (torch.tensor([83, 84]), torch.tensor([103, 104]), 11),
        },
    )
    _allocate_state(pc, req, pin_published=False)
    pc.cache_unfinished_req(req)
    assert a_hash in pc._entries
    assert b_hash in pc._entries  # last seg cached BECAUSE the flag says cacheable


def test_release_dec_locks_all_entries():
    pc, _, _ = _pc()
    h = segment_hash([1,2,3])
    e = pc._insert_segment(h, torch.tensor([1,2,3]), torch.tensor([10,11,12]), 5)
    class Req: pass
    req = Req()
    req.kv = SimpleNamespace(req_pool_idx=None, mamba_pool_idx=None)
    req.pic_segment_entries = {h: e}
    _allocate_state(pc, req)
    pc.inc_lock_ref(req)
    pc.on_release(req, checkpointed=False)
    assert e.lock_ref == 0


def test_transition_duplicate_misses_settle_exactly_once():
    picache.get_server_args = lambda: _Args()

    class Allocator:
        page_size = 1
        device = "cpu"

        def __init__(self):
            self.free_calls = []

        def free(self, slots):
            self.free_calls.append(slots)

    class MambaAllocator:
        def __init__(self):
            self.free_calls = []

        def available_size(self):
            return 64

        def free(self, slots):
            self.free_calls.append(slots)

    class ReqPool:
        def __init__(self, mamba_allocator):
            self.mamba_allocator = mamba_allocator
            self.writes = []

        def write(self, indices, values):
            self.writes.append((indices, values.clone()))

    allocator = Allocator()
    mamba = MambaAllocator()
    req_pool = ReqPool(mamba)
    pc = PICache(
        req_pool,
        allocator,
        mamba,
        page_size=1,
        disable=False,
        algorithm=get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0)),
    )
    duplicate_ids = [1, 2, 3]
    inserted_ids = [4, 5, 6]
    canonical_slots = torch.tensor([100, 101, 102])
    # public slots (registered into entries / freed on dup); private slots stay
    # with the request until native release.
    duplicate_slots = torch.tensor([200, 201, 202])
    second_duplicate_slots = torch.tensor([300, 301, 302])
    inserted_slots = torch.tensor([400, 401, 402])
    first_priv = torch.tensor([500, 501, 502])
    second_priv = torch.tensor([510, 511, 512])
    inserted_priv = torch.tensor([520, 521, 522])
    req = SimpleNamespace(
        origin_input_ids=duplicate_ids + duplicate_ids + inserted_ids + [9],
        pic_segments=[(0, 3), (3, 6), (6, 9), (9, 10)],
        pic_segment_cacheable=[True, True, True, False],
        pic_miss_segments=[(0, 3), (3, 6), (6, 9)],
        pic_segment_entries={},
        pic_miss_segment_slots={
            (0, 3): (first_priv, duplicate_slots, 6),
            (3, 6): (second_priv, second_duplicate_slots, 7),
            (6, 9): (inserted_priv, inserted_slots, 8),
        },
        pic_settled_miss_segments=set(),
        kv=SimpleNamespace(req_pool_idx=0, mamba_pool_idx=None),
    )
    duplicate_hash = pc.segment_key(req, (0, 3))
    inserted_hash = pc.segment_key(req, (6, 9))
    duplicate_entry = pc._insert_segment(
        duplicate_hash,
        torch.tensor(duplicate_ids),
        canonical_slots,
        5,
    )
    acquire_segment_lock(pc, duplicate_entry)
    remove_calls = []
    remove_inflight = pc.remove_inflight

    def track_remove(tokens, mamba_slots):
        remove_calls.append((tokens, mamba_slots))
        remove_inflight(tokens, mamba_slots)

    pc.remove_inflight = track_remove

    _allocate_state(pc, req, pin_published=True)
    pc.cache_unfinished_req(req)

    inserted_entry = pc._entries[inserted_hash]
    assert pc._entries[duplicate_hash] is duplicate_entry
    assert req.pic_segment_entries == {
        duplicate_hash: duplicate_entry,
        inserted_hash: inserted_entry,
    }
    assert req.pic_settled_miss_segments == {(0, 3), (3, 6), (6, 9)}
    assert duplicate_entry.lock_ref == 2
    assert inserted_entry.lock_ref == 1
    # dup public slots freed (entry keeps its canonical copy); private untouched.
    assert [slots.tolist() for slots in allocator.free_calls] == [
        duplicate_slots.tolist(),
        second_duplicate_slots.tolist(),
    ]
    assert [slots.tolist() for slots in mamba.free_calls] == [[6], [7]]
    # No req_to_token rewrite on dup: private already holds the correct K/V.
    assert req_pool.writes == []
    # Handoff removes only the entry-owned PUBLIC inflight (9 tokens, 3 mamba);
    # the 9 private tokens stay inflight until native release.
    assert remove_calls == [(9, 3)]

    pc.cache_unfinished_req(req)

    assert duplicate_entry.lock_ref == 2
    assert inserted_entry.lock_ref == 1
    assert len(allocator.free_calls) == 2
    assert len(mamba.free_calls) == 2
    assert len(req_pool.writes) == 0
    assert remove_calls == [(9, 3)]

    _release_private_row(pc, req, torch.cat([first_priv, second_priv, inserted_priv, torch.tensor([599])]))
    assert duplicate_entry.lock_ref == 1
    assert inserted_entry.lock_ref == 0
    # Native release frees the entire private row, including the query.
    assert len(allocator.free_calls) == 3
    assert allocator.free_calls[-1].tolist() == (
        first_priv.tolist() + second_priv.tolist() + inserted_priv.tolist() + [599]
    )
    assert len(mamba.free_calls) == 2  # no query mamba here (query not a miss)
    assert remove_calls == [(9, 3), (9, 0)]  # +9 private tokens cleared


def test_transition_cacheable_miss_entry_owns_public_private_freed():
    """Transition publication owns the public KV; release returns the private row."""
    picache.get_server_args = lambda: _Args()

    class Allocator:
        page_size = 1
        device = "cpu"

        def __init__(self):
            self.freed = []

        def free(self, slots):
            self.freed.append(slots.tolist())

    class MambaAllocator:
        def __init__(self):
            self.freed = []

        def available_size(self):
            return 64

        def free(self, slots):
            self.freed.append(slots.tolist())

    class ReqPool:
        def __init__(self, m):
            self.mamba_allocator = m

        def write(self, indices, values):
            pass

    mamba = MambaAllocator()
    pc = PICache(
        ReqPool(mamba), Allocator(), mamba,
        page_size=1, disable=False, algorithm=get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0)),
    )

    seg_ids = [1, 2, 3]
    private = torch.tensor([50, 51, 52], dtype=torch.int64)
    public = torch.tensor([60, 61, 62], dtype=torch.int64)
    req = SimpleNamespace(
        origin_input_ids=seg_ids + [9],       # + a query token
        pic_segments=[(0, 3), (3, 4)],
        pic_segment_cacheable=[True, False],  # (3, 4) is the query
        pic_miss_segments=[(0, 3)],           # query is not a miss here
        pic_segment_entries={},
        pic_settled_miss_segments=set(),
        pic_miss_segment_slots={(0, 3): (private, public, 7)},
        kv=SimpleNamespace(req_pool_idx=0, mamba_pool_idx=None),
    )
    key = pc.segment_key(req, (0, 3))

    _allocate_state(pc, req, pin_published=True)
    pc.cache_unfinished_req(req)
    assert pc._entries[key].full_kv_slots.tolist() == public.tolist()  # entry owns PUBLIC

    freed_before = len(pc.token_to_kv_pool_allocator.freed)
    private_row = torch.cat((private, torch.tensor([53])))
    _release_private_row(pc, req, private_row)
    new_frees = pc.token_to_kv_pool_allocator.freed[freed_before:]
    # private freed at finish; public stays with the entry (freed only on evict).
    assert new_frees == [private_row.tolist()]


@pytest.mark.parametrize("checkpointed", [True, False])
def test_native_release_does_not_free_private_row_twice(checkpointed):
    pc = object.__new__(PICache)
    freed = []
    pc.algorithm = get_algorithm("naive")
    pc.token_to_kv_pool_allocator = SimpleNamespace(free=freed.append)
    pc.req_to_token_pool = SimpleNamespace()
    pc._inflight_full_tokens, pc._inflight_mamba_slots = 8, 0
    kv = SimpleNamespace(mamba_pool_idx=None)
    private, public, query = torch.arange(3), torch.arange(10, 13), torch.arange(3, 5)
    req = SimpleNamespace(
        kv=kv, pic_segments=[(0, 3), (3, 5)], pic_segment_cacheable=[True, False],
        pic_miss_segment_slots={(0, 3): (private, public, None), (3, 5): (query, None, None)},
        pic_settled_miss_segments={(0, 3)}, pic_segment_entries={},
        pic_entry_locks={}, pic_owned_hit_slots={}, pic_inflight_tokens=8,
        pic_inflight_mamba=0,
    )
    pc._active_kv_reqs = {id(kv): req}
    # The native release already returned the request's private row.
    freed.append(torch.cat((private, query)))
    pc.on_release(req, checkpointed=checkpointed)
    assert len(freed) == 1
    assert pc._inflight_full_tokens == pc._inflight_mamba_slots == 0
    assert id(kv) not in pc._active_kv_reqs


@pytest.mark.parametrize("checkpointed", [True, False])
def test_native_release_reclaims_decode_tail_after_pic_prefill(checkpointed):
    """PIC extend must seed the native row length before decode increments it."""
    from types import MethodType
    from sglang.test.test_utils import published_topology
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.common import release_kv_cache
    from .test_pic_alloc import _make_picache, _make_req, _FakeReqToTokenPool, _FakeMambaPool

    with published_topology(device="cpu"):
        pc = _make_picache()
        pool = _FakeReqToTokenPool(1, 64, _FakeMambaPool())
        pool.free = lambda req: setattr(req.kv, "req_pool_idx", None)
        pc.req_to_token_pool = pool
        freed = []
        allocator = pc.token_to_kv_pool_allocator
        allocator.free_segments = lambda segments: freed.extend(slots.tolist() for slots, _ in segments)
        req = _make_req()
        req.origin_input_ids = list(range(13))
        req.output_ids = list(range(6))
        req.pic_segments = [(0, 13)]
        req.pic_segment_cacheable = [False]
        req.pic_miss_segments = [(0, 13)]
        req.finished_len = None
        req.reasoning_tokens = 0
        req.skip_radix_cache_insert = False
        req.finished = lambda: True
        req.refresh_fill_ids = lambda: None
        req.owned_kv_len = MethodType(Req.owned_kv_len, req)
        req.lock = None
        batch = SimpleNamespace(reqs=[req], tree_cache=pc, req_to_token_pool=pool,
                                device="cpu", seq_lens_cpu=torch.tensor([13]))
        pc.alloc_for_extend(batch)
        assert req.kv.kv_allocated_len == req.kv.kv_committed_len == 13
        # Native decode advances both counters and appends its slots to this row.
        tail = torch.arange(2000, 2006)
        pool.write((0, slice(13, 19)), tail)
        req.kv.kv_allocated_len += 6
        req.kv.kv_committed_len += 6
        expected = pool.req_to_token[0, :19].tolist()
        release_kv_cache(req, pc, checkpoint=checkpointed)
        assert [slot for batch_slots in freed for slot in batch_slots] == expected
        assert req.kv.is_kv_released
        assert pc._inflight_full_tokens == pc._inflight_mamba_slots == 0


def test_unpinned_publication_does_not_release_another_request_hold():
    pc, _, _ = _pc()
    ids = [1, 2, 3]
    seg_hash = segment_hash(ids)
    entry = pc._insert_segment(seg_hash, torch.tensor(ids), torch.arange(10, 13), 1)
    owner = SimpleNamespace(pic_segment_entries={seg_hash: entry}, pic_entry_locks={})
    pc.inc_lock_ref(owner)
    req = SimpleNamespace(
        origin_input_ids=ids, pic_segments=[(0, 3)], pic_segment_cacheable=[True],
        pic_miss_segments=[(0, 3)], pic_segment_entries={},
        pic_settled_miss_segments=set(),
        pic_miss_segment_slots={(0, 3): (torch.arange(20, 23), torch.arange(30, 33), 2)},
        kv=SimpleNamespace(req_pool_idx=None, mamba_pool_idx=None),
    )
    _allocate_state(pc, req, pin_published=False)
    _release_private_row(pc, req, torch.arange(20, 23))
    assert entry.lock_ref == 1
    assert req.pic_entry_locks == {}
    pc.release_req_segment_locks(owner)
    pc.release_req_segment_locks(owner)
    assert entry.lock_ref == 0


@pytest.mark.parametrize("pin_published", [False, True])
@pytest.mark.parametrize("has_snapshot", [False, True])
@pytest.mark.parametrize("combine", [False, True])
def test_uncacheable_snapshot_release_balances_actual_allocations(monkeypatch, pin_published, has_snapshot, combine):
    pc, _, _ = _pc()
    monkeypatch.setattr(picache, "get_server_args", lambda: SimpleNamespace(pic_segment_min_tokens=-1 if combine else 4))
    private = torch.arange(20, 23)
    public = torch.arange(30, 33) if has_snapshot else None
    req = SimpleNamespace(
        origin_input_ids=[1, 2, 3], pic_segments=[(0, 3)], pic_segment_cacheable=[True],
        pic_miss_segments=[(0, 3)], pic_segment_entries={},
        pic_settled_miss_segments=set(),
        pic_miss_segment_slots={(0, 3): (private, public, 2 if has_snapshot else None)},
        kv=SimpleNamespace(req_pool_idx=None, mamba_pool_idx=None),
        is_pic_combine=combine,
    )
    _allocate_state(pc, req, pin_published=pin_published)
    pc.add_inflight(11, 7)  # Other active requests must be untouched.
    pc.cache_unfinished_req(req)
    assert pc._entries == {}
    assert req.pic_inflight_tokens == 3 and req.pic_inflight_mamba == 0
    pc._settle_radix_adopt(req)
    assert pc._inflight_full_tokens == 11 and pc._inflight_mamba_slots == 7


@pytest.mark.parametrize("radix_adopts", [False, True])
def test_full_hit_ownership_includes_recomputed_seams(radix_adopts):
    pc, _, _ = _pc()
    full_private = torch.arange(20, 24)
    req = SimpleNamespace(
        pic_segments=[(0, 4)], pic_segment_cacheable=[True],
        pic_miss_segment_slots={}, pic_settled_miss_segments=set(),
        pic_owned_hit_slots={(0, 4): full_private},
        pic_hit_seam_positions={(0, 4): [0, 1]},
        pic_entry_locks={}, pic_inflight_tokens=4, pic_inflight_mamba=0,
    )
    pc.add_inflight(4, 0)
    if radix_adopts:
        pc._settle_radix_adopt(req)
        assert not hasattr(pc.token_to_kv_pool_allocator, "last_free")
    else:
        _release_private_row(pc, req, full_private)
        assert pc.token_to_kv_pool_allocator.last_free.tolist() == full_private.tolist()
    assert req.pic_owned_hit_slots == {}
    assert req.pic_inflight_tokens == pc._inflight_full_tokens == 0


def test_release_row_excludes_recorded_borrowed_slots():
    pc, _, _ = _pc()
    kv = SimpleNamespace(req_pool_idx=0)
    pc.req_to_token_pool.req_to_token = torch.tensor([[10, 11, 20, 21]])
    req = SimpleNamespace(pic_borrowed_hit_slots={(0, 2): torch.tensor([10, 11])})
    pc._active_kv_reqs = {id(kv): req}
    pc.free_kv_row(kv, [(0, 4)])
    assert pc.token_to_kv_pool_allocator.last_free.tolist() == [20, 21]


@pytest.mark.parametrize("certified", [False, True])
def test_taken_home_compile_publishes_only_certified_original_span(certified):
    pc, _, _ = _pc()
    private = torch.tensor([90,91,92])
    public = torch.tensor([100,101,102])
    other_public = torch.tensor([120,121])
    req = SimpleNamespace(
        origin_input_ids=[1,2,3,4,5,6],
        pic_segments=[(0,3),(3,5),(5,6)],
        pic_segment_cacheable=[True,True,False],
        pic_miss_segments=[(0,3),(3,5),(5,6)],
        pic_segment_entries={},pic_settled_miss_segments=set(),
        pic_miss_segment_slots={(0,3):(private,public,10),
            (3,5):(torch.tensor([93,94]),other_public,11),
            (5,6):(torch.tensor([95]),None,None)},
        is_pic_combine=True, kv=SimpleNamespace(req_pool_idx=None,mamba_pool_idx=None),
        _pic_home_fused_spans={(0,3):1234},
        _pic_independent_compile_spans={(0,3),(3,5)} if certified else {(3,5)},
    )
    _allocate_state(pc,req,pin_published=True)
    pc.cache_unfinished_req(req)
    key=pc.segment_key(req,(0,3))
    assert (key in pc._entries) == certified
    assert pc.segment_key(req,(3,5)) not in pc._entries
    if certified:
        entry=pc._entries[key]
        torch.testing.assert_close(entry.full_kv_slots, public)
        assert entry.mamba_state_slot == 10
        assert entry.seg_token_hash == 1234
        assert entry.lock_ref == 1
    pc._settle_radix_adopt(req)
    assert pc._inflight_full_tokens == pc._inflight_mamba_slots == 0
    if certified:
        assert pc._entries[key].lock_ref == 0


def test_home_cache_only_compile_publishes_original_recipe_with_pc_prefix():
    pc,_,_=_pc()
    pc.algorithm=get_algorithm("hypic",HYPICSetting(recompute_tokens=0,dummy_tokens=4))
    pc.dummy_token_ids=(77,)*4
    req=SimpleNamespace(origin_input_ids=[1,2,3,4,5,6,7],
        pic_segments=[(0,6),(6,7)],pic_segment_roles=['system','query'],
        pic_segment_cacheable=[True,False],
        pic_prebase_segments=[(0,2),(2,6),(6,7)],
        pic_prebase_roles=['system','chunk','query'],
        pic_prebase_cacheable=[True,True,False],
        uni_radix_prefix_len=6,pic_miss_segments=[(6,7)],
        pic_segment_entries={},pic_settled_miss_segments=set(),
        pic_miss_segment_slots={(6,7):(torch.tensor([90]),None,None),
            (2,6):(torch.empty(0,dtype=torch.int64),torch.arange(100,104),10)},
        is_pic_combine=True,kv=SimpleNamespace(req_pool_idx=None,mamba_pool_idx=None),
        _pic_home_fused_spans={(2,6):1234},_pic_independent_compile_spans={(2,6)})
    _allocate_state(pc,req,pin_published=True)
    pc.cache_unfinished_req(req)
    key=pc.segment_key(req,(2,6),original=True)
    isolated=SimpleNamespace(origin_input_ids=[3,4,5,6],pic_segments=[(0,4)],
        pic_segment_roles=['chunk'],pic_segment_cacheable=[True])
    assert key==pc.segment_key(isolated,(0,4))
    assert pc._entries[key].seg_token_hash==1234
    torch.testing.assert_close(pc._entries[key].full_kv_slots,torch.arange(100,104))
    assert req.uni_radix_prefix_len==6 and req.pic_miss_segments==[(6,7)]
    assert req.pic_inflight_tokens==1 and req.pic_inflight_mamba==0
    pc._settle_radix_adopt(req)
    assert pc._inflight_full_tokens==pc._inflight_mamba_slots==0
