"""Self-check for the _fire_write host branch + host_xfer in-flight lock (P1.5).

Guards the §1 nebula-multitier coupling crash: a host-demoted PIC segment
(device freed -> entry.full_kv_slots is None, host copy present) is still routed
as a hit. The old _fire_write hit `len(entry.full_kv_slots)` -> len(None) crash.
The fix serves such a segment from the DRAM host pool (src_mem_kind="DRAM") and
pins it with a host_xfer sentinel so host eviction can't reclaim it mid-transfer.

Three checks:
  (a) host-tier entry -> DRAM-src send from host_value, NO len(None), src="DRAM";
  (b) device-tier entry -> the exact device wrapper path, src default "VRAM"
      (inv-5, host branch never touched);
  (c) a host_xfer pending sentinel excludes the segment from every host-evict
      selector; clearing it makes the segment evictable again (inv-7).

Runs on QS at gate P1.8; locally py_compile only (imports torch + full stack).

Run: python tests/integrations/sglang/test_fire_write_host_branch.py
"""
import base64
import threading
import types

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.hicache_storage import PoolName
from nebula.integrations.sglang.transfer import scatter_xfer
from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry, acquire_segment_lock


# --- _fire_write mocks -------------------------------------------------------
class _FakeAgent:
    def add_remote_agent(self, meta):
        return "peer0"


class _FakeKVArgs:
    kv_data_ptrs = [1000, 1001]          # device per-layer (identity marker)
    kv_item_lens = [8, 8]
    host_kv_data_ptrs = [7000, 7001]     # host per-layer (P1.3)
    state_types = [StateType.MAMBA]
    state_item_lens = [[16]]
    host_state_data_ptrs = [9000]        # host mamba flat (P1.3)
    host_kv_slot_mult = 3                 # page_first: layer_num (P1.5)
    host_state_slot_mult = 4             # page_first: num_mamba_layers (P1.5)


class _RecordingManager:
    """Captures every send call so the test can assert which path fired and with
    what src_mem_kind — no NIXL agent, no real transfer."""

    def __init__(self):
        self.agent = _FakeAgent()
        self.kv_args = _FakeKVArgs()
        self.attn_tp_size = 1
        self._worker_handles = threading.local()
        self.calls = []

    def _post(self, handle):
        self._worker_handles.value.append(handle)
        return handle

    def send_kvcache(self, *a, src_mem_kind="VRAM", **k):
        self.calls.append(("send_kvcache", src_mem_kind, a, k))
        return self._post("h_kv_dev")

    def maybe_send_extra(self, *a, src_mem_kind="VRAM", **k):
        self.calls.append(("maybe_send_extra", src_mem_kind, a, k))
        return [self._post("h_st_dev")]

    def _send_kvcache_generic(self, *a, src_mem_kind="VRAM", **k):
        self.calls.append(("_send_kvcache_generic", src_mem_kind, a, k))
        return self._post("h_kv_host")

    def _send_mamba_state(self, *a, src_mem_kind="VRAM", **k):
        self.calls.append(("_send_mamba_state", src_mem_kind, a, k))
        return self._post("h_st_host")


def _make_scheduler(mgr):
    return types.SimpleNamespace(
        disagg_prefill_bootstrap_queue=types.SimpleNamespace(kv_manager=mgr)
    )


def _handle():
    return types.SimpleNamespace(
        agent_meta_b64=base64.b64encode(b"meta").decode(),
        dst_gpu_id=3,
        dst_kv_ptrs=[2000, 2001],
        dst_kv_indices=[0, 1, 2, 3],
        notif_kv="nkv",
        notif_mamba="nmamba",
        dst_state_data_ptrs=[3000],
        dst_state_indices=[5],
        dst_state_item_lens=[16],
        dst_state_dim_per_tensor=None,
    )


def _names(calls):
    return [c[0] for c in calls]


def test_fire_write_host_branch_uses_dram_src():
    mgr = _RecordingManager()
    sched = _make_scheduler(mgr)
    entry = SegmentEntry(
        seg_hash=b"segH",
        full_kv_slots=None,                                   # device freed
        mamba_state_slot=None,
        token_ids=torch.arange(4, dtype=torch.int64),
        host_value=torch.arange(4, dtype=torch.int64) + 500,  # host KV indices
        mamba_host_value=77,                                  # host mamba slot
    )
    handles = []

    # The whole point: no len(None) crash on the host branch.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, 'cpu',
                      lambda _: pytest.fail('host indices re-entered Tensor.cpu'))
        patch.setattr(torch.Tensor, 'to',
                      lambda *a, **k: pytest.fail('host indices used a redundant tensor cast'))
        scatter_xfer._fire_write(sched, _handle(), entry, room=9, seg_index=0, handles=handles, from_host=True)

    names = _names(mgr.calls)
    # host branch -> low-level primitives with DRAM src, NOT the device wrappers.
    assert names == ["_send_kvcache_generic", "_send_mamba_state"], names
    kv_call = mgr.calls[0]
    assert kv_call[1] == "DRAM", kv_call
    assert kv_call[3]["dst_gpu_id"] == 3
    assert kv_call[3]["src_data_ptrs"] == mgr.kv_args.host_kv_data_ptrs
    # src indices come from host_value (len 4), never from full_kv_slots (None).
    assert list(kv_call[3]["prefill_data_indices"]) == [500, 501, 502, 503]
    assert kv_call[3]["prefill_data_indices"].dtype == np.int32
    # page_first slot stride multiplier forwarded (NOT the default 1 == item_len).
    assert kv_call[3]["src_slot_stride_mult"] == mgr.kv_args.host_kv_slot_mult
    st_call = mgr.calls[1]
    assert st_call[1] == "DRAM", st_call
    # positional: peer, [host mamba idx], host_state_data_ptrs, item_lens, ...
    assert st_call[2][1] == [77]
    assert st_call[2][2] == mgr.kv_args.host_state_data_ptrs
    assert st_call[2][7] == "nmamba|r1_0"  # comp_notif == maybe_send_extra's f"{}_{i}"
    assert st_call[2][6] == 3
    assert st_call[3]["src_slot_stride_mult"] == mgr.kv_args.host_state_slot_mult
    assert handles == ["h_kv_host", "h_st_host"]


def test_peer_guard_reads_only_registered_tails_and_reuses_completed_scratch():
    mgr, req = _RecordingManager(), _handle()
    sched = _make_scheduler(mgr)
    mgr.kv_args = types.SimpleNamespace(gpu_id=1, kv_data_lens=[1024, 1024])
    mgr._pic_guard_scratch = ([types.SimpleNamespace(data_ptr=lambda: 40960)], object())
    mgr._pic_guard_ready = types.SimpleNamespace(query=lambda: True)
    mgr._pic_guard_slots = [0]
    sent, released = [], []
    agent = mgr.agent
    agent.make_connection = lambda peer: None
    agent.get_xfer_descs = lambda rows, kind: rows
    agent.check_remote_metadata = lambda peer, rows: all(
        any(base <= p and p + n <= base + 1280 for base in [4096, 8192])
        for p, n, gpu in rows
    )
    agent.initialize_xfer = lambda *args: args
    agent.transfer = sent.append
    agent.release_xfer_handle = released.append
    for guards in ([], [4864, 9216], [5120, 9472]):
        req.probe_guards = guards
        scatter_xfer._read_peer_guards(sched, mgr, "peer0", req)
    assert not sent
    primed = []
    sched._pic_hit_progress = types.SimpleNamespace(
        handle=1, manager=mgr, prime_peer=lambda *args: primed.append(args))
    req.probe_guards = [5120, 9216]
    scatter_xfer.bootstrap_peer(sched, req, 0)
    scatter_xfer.bootstrap_peer(sched, req, 0)
    assert primed == [(req.agent_meta_b64, 3, [5120, 9216])]
    assert sent == [("READ", [(40960, 256, 1), (41216, 256, 1)],
                     [(5120, 256, 3), (9216, 256, 3)], "peer0", b"")]
    agent.check_xfer_state = lambda h: "PROC"
    assert scatter_xfer._poll_writes(sched) == {}
    assert not mgr._pic_guard_slots and not released
    agent.check_xfer_state = lambda h: "DONE"
    assert scatter_xfer._poll_writes(sched) == {}
    assert released == sent and mgr._pic_guard_slots == [0]
    req.agent_meta_b64 = base64.b64encode(b"late").decode()
    scatter_xfer.bootstrap_peer(sched, req, 0)
    assert len(sent) == 2 and not mgr._pic_guard_slots


@pytest.mark.parametrize("failure", ["ERR", "exception"])
@pytest.mark.parametrize("replacement", [None, "manager", "peer"])
def test_probe_failure_forgets_only_matching_registration(failure, replacement):
    mgr = _RecordingManager()
    mgr._pic_guard_slots = []
    sched = _make_scheduler(mgr)
    peer = object()
    sched._pic_peer_reads = [(mgr, "handle", 0, "meta", peer)]
    sched._pic_remote_agent_mgr = object() if replacement == "manager" else mgr
    current = object() if replacement == "peer" else peer
    sched._pic_remote_agent_cache = {"meta": current}

    def state(handle):
        if failure == "exception":
            raise RuntimeError("peer lost")
        return failure

    mgr.agent.check_xfer_state = state
    mgr.agent.release_xfer_handle = lambda handle: None
    assert scatter_xfer._poll_writes(sched) == {}
    assert not sched._pic_peer_reads
    assert bool(getattr(sched, "_pic_peer_read_errors", [])) == (failure == "exception")
    assert mgr._pic_guard_slots == ([] if failure == "exception" else [0])
    assert sched._pic_remote_agent_cache == ({"meta": current} if replacement else {})


def test_bootstrap_error_retries_on_write_and_send_failure_forgets_peer(monkeypatch):
    mgr, handle = _RecordingManager(), _handle()
    sched = _make_scheduler(mgr)

    def failed(*args):
        raise RuntimeError("peer lost")

    mgr.agent.make_connection = failed
    scatter_xfer.bootstrap_peer(sched, handle, 0)
    assert not sched._pic_remote_agent_cache

    calls = []
    monkeypatch.setattr(scatter_xfer, "_fire_write_host", lambda *args: calls.append(args[2]))
    scatter_xfer._fire_write(sched, handle, None, 1, 0, [], from_host=True)
    assert calls == ["peer0"]
    scatter_xfer.bootstrap_peer(sched, handle, 0)
    assert sched._pic_remote_agent_cache[handle.agent_meta_b64] == "peer0"

    monkeypatch.setattr(scatter_xfer, "_fire_write_host", failed)
    with pytest.raises(RuntimeError, match="peer lost"):
        scatter_xfer._fire_write(sched, handle, None, 2, 0, [], from_host=True)
    assert not sched._pic_remote_agent_cache
    assert not hasattr(mgr._worker_handles, "value")


def test_fire_write_device_branch_stays_vram():
    # inv-5: a device-tier entry takes the EXACT device wrapper path, src "VRAM".
    mgr = _RecordingManager()
    sched = _make_scheduler(mgr)
    entry = SegmentEntry(
        seg_hash=b"segD",
        full_kv_slots=torch.arange(4, dtype=torch.int64),
        mamba_state_slot=42,
        token_ids=torch.arange(4, dtype=torch.int64),
    )
    handles = []

    scatter_xfer._fire_write(sched, _handle(), entry, room=1, seg_index=0, handles=handles, from_host=False)

    names = _names(mgr.calls)
    assert names == ["send_kvcache", "maybe_send_extra"], names
    assert mgr.calls[0][1] == "VRAM", mgr.calls[0]  # default, host path untouched
    assert mgr.calls[1][1] == "VRAM", mgr.calls[1]
    assert mgr.calls[0][2][4] == 3
    assert mgr.calls[1][2][4] == 3
    assert handles == ["h_kv_dev", "h_st_dev"]


# --- host_xfer eviction exclusion (inv-7) ------------------------------------
class _FakeMambaHostPool:
    def __init__(self):
        self.freed = []

    def free(self, idx):
        self.freed.append(idx)


class _FakeCtrl:
    def __init__(self):
        self.kv_freed = []
        self.mamba_pool = _FakeMambaHostPool()
        self.mem_pool_host = types.SimpleNamespace(
            entry_map={PoolName.MAMBA: types.SimpleNamespace(host_pool=self.mamba_pool)}
        )

    def evict_host(self, host_indices, backup_only=True):
        self.kv_freed.append(host_indices)


def _make_picache():
    pic = object.__new__(PICache)
    pic._early_loads = {}
    pic._hicache_controller = _FakeCtrl()
    pic._entries = {}
    pic._resident_full_tokens = pic._resident_mamba_slots = 0
    pic._locked_full_tokens = pic._locked_mamba_slots = 0
    pic._host_lru = []
    pic._pic_pending = {}
    pic._pic_sentinel = -1000
    return pic


def _host_entry(pic, seg_hash, ntokens=4, last_access=10.0):
    e = SegmentEntry(
        seg_hash=seg_hash,
        full_kv_slots=None,
        mamba_state_slot=-1,
        token_ids=torch.arange(ntokens, dtype=torch.int64),
        last_access_time=last_access,
        host_value=torch.arange(ntokens, dtype=torch.int64),
        mamba_host_value=1,
    )
    pic._store_entry(e)
    pic._host_lru.append(e)
    return e


@pytest.mark.parametrize("load_ack_first", [False, True])
def test_scatter_uses_completed_copy_during_load(load_ack_first):
    pic = _make_picache()
    entry = _host_entry(pic, b"loading")
    pic.token_to_kv_pool_allocator = types.SimpleNamespace(device="cpu")
    pic.mamba_allocator = types.SimpleNamespace(alloc=lambda _: torch.tensor([120]))
    pic._hicache_controller.load = lambda **_: torch.arange(4) + 500
    assert pic._pic_host_load_back(entry)
    (load_ack,) = pic._pic_pending

    mgr = _RecordingManager()
    sched = _make_scheduler(mgr)
    sched.tree_cache = pic
    handle = _handle()
    handle.segment_cache_key = entry.seg_hash.hex()
    scatter_xfer._start_write(sched, handle, entry, 9, 0, entry.seg_hash)
    kv, state = mgr.calls
    assert kv[1] == state[1] == "DRAM"
    assert kv[3]["prefill_data_indices"].tolist() == [0, 1, 2, 3]
    assert state[2][1] == [entry.mamba_host_value]
    (write,) = sched._pic_write_inflight
    host_pin = write["host_xfer_sentinel"]
    assert host_pin in pic._pic_pending and entry.lock_ref == 1

    if load_ack_first:
        pic.on_hicache_ack(load_ack)
        assert host_pin in pic._pic_pending and entry.lock_ref == 1
    scatter_xfer._reap_inflight(sched, sched._pic_write_inflight, write)
    assert host_pin not in pic._pic_pending and entry.lock_ref == 0
    if not load_ack_first:
        assert load_ack in pic._pic_pending
        pic.on_hicache_ack(load_ack)

    mgr.calls.clear()
    scatter_xfer._start_write(sched, handle, entry, 10, 0, entry.seg_hash)
    kv, state = mgr.calls
    assert kv[1] == state[1] == "VRAM"
    assert kv[2][1].tolist() == [500, 501, 502, 503]
    assert state[2][1] == [[120]]
    (write,) = sched._pic_write_inflight
    assert write["host_xfer_sentinel"] is None
    scatter_xfer._reap_inflight(sched, sched._pic_write_inflight, write)
    assert entry.lock_ref == 0 and not pic._pic_pending


def test_host_xfer_sentinel_blocks_then_releases_host_evict():
    pic = _make_picache()
    e = _host_entry(pic, b"hx")

    sentinel = pic.pic_mark_host_xfer(e)  # transfer in flight

    # every host-evict selector must skip the pinned segment.
    assert pic.peek_oldest_evictable_host(EvictParams(num_tokens=1)) is None
    assert pic._host_evict_one() is None
    res = pic.evict_host(EvictParams(num_tokens=100, mamba_num=5))
    assert res.num_tokens_evicted == 0 and res.mamba_num_evicted == 0
    assert e.host_value is not None, "host slots freed under in-flight host_xfer"
    assert any(x is e for x in pic._host_lru), "pinned entry dropped from host-LRU"

    pic.pic_clear_host_xfer(sentinel)  # transfer acked

    # now evictable again.
    assert pic.peek_oldest_evictable_host(EvictParams(num_tokens=1)) == 10.0
    res2 = pic.evict_host(EvictParams(num_tokens=4, mamba_num=1))
    assert res2.num_tokens_evicted == 4 and res2.mamba_num_evicted == 1
    assert e.host_value is None and b"hx" not in pic._entries


def test_host_xfer_pin_does_not_block_other_victims():
    # a pinned segment must not stall eviction of OTHER host-only victims.
    pic = _make_picache()
    pinned = _host_entry(pic, b"pin", last_access=5.0)   # oldest
    _host_entry(pic, b"oth", last_access=20.0)
    pic.pic_mark_host_xfer(pinned)

    res = pic.evict_host(EvictParams(num_tokens=4, mamba_num=1))

    assert res.num_tokens_evicted == 4, "younger unpinned victim not evicted"
    assert b"oth" not in pic._entries and b"pin" in pic._entries
    assert pinned.host_value is not None
    assert any(x is pinned for x in pic._host_lru)


def test_lock_ref_blocks_host_evict_of_hit_hold():
    # concern P1.7: the scatter-hit shortcut's `entry.lock_ref += 1` hit-hold must
    # protect a HOST-ONLY entry through the enqueue->retire window, mirroring how
    # device evict() skips lock_ref>0. A locked host entry is skipped; a younger
    # UNLOCKED one is chosen instead.
    pic = _make_picache()
    locked = _host_entry(pic, b"lck", last_access=5.0)   # oldest, but pinned
    _host_entry(pic, b"fre", last_access=20.0)    # younger, evictable
    acquire_segment_lock(pic, locked)

    # every host-evict selector must skip the locked (oldest) entry.
    assert pic.peek_oldest_evictable_host(EvictParams(num_tokens=1)) == 20.0
    res = pic.evict_host(EvictParams(num_tokens=4, mamba_num=1))
    assert res.num_tokens_evicted == 4, "younger unlocked victim not evicted"
    assert b"fre" not in pic._entries and b"lck" in pic._entries
    assert locked.host_value is not None, "locked host entry reclaimed under lock_ref"
    assert any(x is locked for x in pic._host_lru)

    # ALL entries locked -> no victim, no crash (graceful, same as all-in-flight).
    locked2 = pic._entries[b"lck"]
    assert pic._host_evict_one() is None
    assert pic.peek_oldest_evictable_host(EvictParams(num_tokens=1)) is None
    assert locked2.host_value is not None


# --- page_first stride math: NOT blind to the item_len-vs-stride bug ----------
# These call the REAL send primitives / addressing helpers and assert the SRC byte
# offset for a NONZERO slot uses the page_first stride (item_len*mult), so a revert
# to the item_len stride (mult dropped -> 1) fails the assertions.
import numpy as np  # noqa: E402

from sglang.srt.disaggregation.nixl.conn import NixlKVManager  # noqa: E402
from nebula.integrations.sglang.transfer.transport import (  # noqa: E402
    _flat_kv_addr_ptrs,
    _host_kv_slot_mult,
)


class _CapAgent:
    def __init__(self):
        self.descs = []  # (reqs, mem_type) per get_xfer_descs call, src first
        self.transfers = []

    def add_remote_agent(self, meta):
        return "peer0"

    def get_xfer_descs(self, reqs, mem_type):
        self.descs.append((np.asarray(reqs), mem_type))
        return ("descs", mem_type)

    def initialize_xfer(self, *a, **k):
        self.transfers.append(a)
        return "H"


def _send_fake_self(agent):
    fs = types.SimpleNamespace(
        agent=agent,
        is_mla_backend=False,
        prep_handles={},
        pp_size=1,
        is_hybrid_mla_backend=False,
        kv_args=types.SimpleNamespace(
            kv_data_ptrs=[-1],  # NOT the host list -> prepped path skipped
            gpu_id=0,
            prefill_start_layer=0,
            kv_layer_ids=[0, 0],
        ),
    )
    fs._post_xfer = lambda handle, msg: handle
    # reuse the REAL PP-split so we exercise stock layer bookkeeping.
    fs.get_mha_kv_ptrs_with_pp = types.MethodType(
        NixlKVManager.get_mha_kv_ptrs_with_pp, fs
    )
    return fs


def test_send_kvcache_generic_strided_src_offset():
    agent = _CapAgent()
    fs = _send_fake_self(agent)
    IL, MULT = 8, 3  # item_len, page_first mult (layer_num)
    SK, SV = 100000, 200000  # host per-layer bases (1 K layer, 1 V layer)
    NixlKVManager._send_kvcache_generic(
        fs,
        peer_name="peer0",
        src_data_ptrs=[SK, SV],
        dst_data_ptrs=[900000, 950000],
        item_lens=[IL],
        prefill_data_indices=np.array([0, 5], dtype=np.int32),
        dst_data_indices=np.array([2, 3], dtype=np.int32),
        dst_gpu_id=0,
        notif="n",
        src_mem_kind="DRAM",
        src_slot_stride_mult=MULT,
    )
    src_reqs, mem = agent.descs[0]  # src descriptors, DRAM
    assert mem == "DRAM"
    addrs = src_reqs[:, 0].tolist()  # [k idx0, k idx5, v idx0, v idx5]
    # slot 5 of the K layer: base + slot*item_len*mult, NOT base + slot*item_len.
    assert addrs[1] == SK + 5 * IL * MULT, addrs
    assert addrs[1] != SK + 5 * IL, "regressed to item_len stride"
    assert addrs[0] == SK  # slot 0 correct either way (why the bug hid)
    # per-slot transfer SIZE stays one item_len (not item_len*mult).
    assert src_reqs[1, 1] == IL, src_reqs[1, 1]
    # dst (remote device pool) addressing unchanged: stride == item_len.
    dst_reqs, dmem = agent.descs[1]
    assert dmem == "VRAM"
    assert dst_reqs[dst_reqs[:, 0] == 900000 + 3 * IL].size, "dst stride changed"


def test_send_mamba_state_strided_src_offset():
    agent = _CapAgent()
    fs = types.SimpleNamespace(agent=agent, pp_size=1, kv_args=types.SimpleNamespace(gpu_id=0))
    fs._post_xfer = lambda handle, msg: handle
    IL, MULT, BASE = 16, 4, 500000
    NixlKVManager._send_mamba_state(
        fs,
        "peer0",
        [7],  # host mamba slot
        [BASE],
        [IL],
        [700000],  # dst base
        [3],  # dst slot
        0,
        "n",
        src_mem_kind="DRAM",
        src_slot_stride_mult=MULT,
    )
    src_reqs, mem = agent.descs[0]
    assert mem == "DRAM"
    assert src_reqs[0][0] == BASE + IL * MULT * 7, src_reqs
    assert src_reqs[0][0] != BASE + IL * 7, "regressed to item_len stride"
    dst_reqs, _ = agent.descs[1]
    assert dst_reqs[0][0] == 700000 + IL * 3, "dst stride changed"


@pytest.mark.parametrize("layers,pp_size", [(6, 1), (30, 1), (6, 2)])
def test_host_mamba_write_preserves_byte_pairs_and_balances_chunks(layers, pp_size):
    mgr = _RecordingManager()
    mgr.agent = _CapAgent()
    mgr.pp_size = pp_size
    mgr.kv_args.gpu_id = 0
    mgr._send_mamba_state = types.MethodType(NixlKVManager._send_mamba_state, mgr)
    mgr._post_xfer = lambda handle, _: mgr._post(handle)
    mgr.kv_args.host_state_slot_mult = layers
    sizes = [48 * 1024, 2 * 1024**2, 2 * 1024**2, 48 * 1024]
    lengths = [size for size in sizes for _ in range(layers)]
    # The two large fields share read-only addresses in the six-layer fixture.
    fields = [0, 1, 1 if layers == 6 else 2, 3]
    src = [2**40 + field * 2**32 + layer * size
           for field, size in zip(fields, sizes) for layer in range(layers)]
    dst = [2**44 + i * 2**28 for i in range(len(src))]
    mgr.kv_args.host_state_data_ptrs = src
    mgr.kv_args.state_item_lens = [lengths]
    handle = _handle()
    handle.dst_state_data_ptrs = dst
    handle.dst_state_item_lens = lengths
    entry = _host_entry(_make_picache(), b"fields")
    handles = []
    scatter_xfer._fire_write(_make_scheduler(mgr), handle, entry, 9, 0, handles, from_host=True)

    (source, smem), (target, dmem) = mgr.agent.descs
    assert (smem, dmem) == ("DRAM", "VRAM")
    original = [(s + n * layers * entry.mamba_host_value, d + n * handle.dst_state_indices[0], n)
                for s, d, n in zip(src, dst, lengths)]
    assert source[:, 1].tolist() == target[:, 1].tolist()
    pairs = list(zip(source[:, 0], target[:, 0], source[:, 1]))
    expected = [original[f * layers + layer] for layer in range(layers) for f in range(len(sizes))]
    assert pairs == (expected if pp_size == 1 else original)
    assert handles == ["h_kv_host", "H"]
    assert mgr.agent.transfers == [("WRITE", ("descs", "DRAM"), ("descs", "VRAM"),
                                    "peer0", b"nmamba|r1_0")]
    if pp_size == 1:
        assert source[:, 1].reshape(8, -1).sum(axis=1).max() < max(np.reshape(lengths, (8, -1)).sum(axis=1))


@pytest.mark.parametrize("dst,lengths", [
    ([1000, 2000, 1964, 4000], [8, 8, 16, 16]),  # slots 1 and 2 overlap after applying slot 5
    ([1000, 2000, 3000], [8, 8, 16, 16]),         # native peer length validation owns the error
    ([1000, 2000, 3000, 4000, 5000], [8, 8, 16, 16]),  # PP1 permits a trailing peer entry
    ([1000, 2000, 0, 4000], [8, 8, 16, 16]),       # native null pointer elision
    ([1000, 2000, 3000, 4000], [8, 8, 0, 16]),    # native zero-length elision
    ([], []),
])
def test_host_mamba_preserves_order_for_unmatched_or_overlapping_destinations(dst, lengths):
    src = [100 + i * 100 for i in range(len(lengths))]
    assert scatter_xfer._host_mamba_transfer_ptrs(src, dst, lengths, 2, [5]) == (src, dst, lengths)


class _FakePageFirstDirectKV:
    """page_first_direct MHA host pool (page_size==1), real tensors for data_ptr."""

    layout = "page_first_direct"
    page_size = 1

    def __init__(self, layer_num=3, token_stride_size=8):
        self.layer_num = layer_num
        self.token_stride_size = token_stride_size
        self.k_buffer = torch.zeros(4, layer_num, 1, 2, 2, dtype=torch.uint8)
        self.v_buffer = torch.zeros(4, layer_num, 1, 2, 2, dtype=torch.uint8)


def test_flat_kv_addr_ptrs_page_first_direct_layer_bases():
    pool = _FakePageFirstDirectKV(layer_num=3, token_stride_size=8)
    ptrs = _flat_kv_addr_ptrs(pool)
    kb, vb = pool.k_buffer.data_ptr(), pool.v_buffer.data_ptr()
    # LAYER bases (K then V), stepping page_size*token_stride_size — NOT the page
    # bases the old else-branch (k_buffer[i]) produced.
    assert ptrs == [kb, kb + 8, kb + 16, vb, vb + 8, vb + 16], ptrs
    assert _host_kv_slot_mult(pool) == 3  # layer_num


def test_host_kv_slot_mult_asserts_page_size_one():
    pool = _FakePageFirstDirectKV()
    pool.page_size = 2  # PIC forbids this; must fail LOUD not corrupt.
    try:
        _host_kv_slot_mult(pool)
    except AssertionError:
        pass
    else:
        raise AssertionError("page_size!=1 should be rejected for page_first_direct")

    class _LayerFirst:
        layout = "layer_first"

    assert _host_kv_slot_mult(_LayerFirst()) == 1  # device stride, inv-5


if __name__ == "__main__":
    test_fire_write_host_branch_uses_dram_src()
    test_fire_write_device_branch_stays_vram()
    test_host_xfer_sentinel_blocks_then_releases_host_evict()
    test_host_xfer_pin_does_not_block_other_victims()
    test_lock_ref_blocks_host_evict_of_hit_hold()
    test_send_kvcache_generic_strided_src_offset()
    test_send_mamba_state_strided_src_offset()
    test_flat_kv_addr_ptrs_page_first_direct_layer_bases()
    test_host_kv_slot_mult_asserts_page_size_one()
    print("OK: _fire_write host branch DRAM-src + device branch VRAM (inv-4/5)")
    print("OK: host_xfer sentinel blocks/releases host eviction (inv-7)")
    print("OK: page_first src stride = item_len*mult for KV + mamba (P1.5)")
    print("OK: page_first_direct layer bases + page_size==1 guard")
