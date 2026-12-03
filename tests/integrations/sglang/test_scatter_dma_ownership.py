"""A logical failure never releases a destination that another shard can write."""

from types import SimpleNamespace

import torch
import pytest

from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
from nebula.integrations.sglang.transfer import scatter_xfer as sx


@pytest.mark.parametrize("private_hits", [{}, {(0, 8): object()}])
@pytest.mark.parametrize("loading", [(), {(0, 8)}])
def test_pd_early_send_waits_for_pic_private_kv(private_hits, loading):
    sent = []

    class Native:
        def maybe_send_cached_prefix_chunk(self, req):
            sent.append(req)

    class Scheduler(NebulaSchedulerMixin, Native):
        enable_overlap = False
        tree_cache = SimpleNamespace(algorithm=SimpleNamespace(settings=object()))

    req = SimpleNamespace(pic_owned_hit_slots=private_hits, _pic_loading_hit_spans=loading)
    Scheduler().maybe_send_cached_prefix_chunk(req)
    assert sent == ([] if private_hits or loading else [req])


@pytest.mark.parametrize("case", ["mixed", "busy", "load", "staging", "pending", "unprotected", "uncertified", "seam", "tp"])
def test_epic_recompute_sends_only_completed_borrowed_prefix(monkeypatch, case):
    from nebula.algorithms.epic import EPICAlgorithm
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    monkeypatch.setenv("SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX", "1")
    monkeypatch.setattr("nebula.integrations.sglang.serving.scheduler.get_parallel",
                        lambda: SimpleNamespace(tp_size=2 if case == "tp" else 1, pp_size=1, attn_cp_size=1,
                                                dcp_enabled=False))
    pool = object.__new__(MHATokenToKVPool)
    pool.layer_transfer_counter = None
    sends = []

    class Scheduler(NebulaSchedulerMixin):
        enable_overlap = True
        enable_staging = case == "staging"
        tree_cache = SimpleNamespace(algorithm=EPICAlgorithm())
        forward_stream = SimpleNamespace(query=lambda: case != "busy")
        token_to_kv_pool_allocator = SimpleNamespace(get_kvcache=lambda: pool, page_size=1)

        def send_kv_chunk(self, req, *, last_chunk, end_idx):
            sends.append((req.start_send_idx, end_idx, last_chunk))
            req.start_send_idx = end_idx

    req = SimpleNamespace(pic_owned_hit_slots={(4, 24): object()},
                          pic_borrowed_hit_slots={} if case == "uncertified" else {(0, 4): object()},
                          pic_hit_seam_positions={(4, 24): list(range(4, 20))}, uni_used_radix=True,
                          uni_radix_prefix_len=4, kv=SimpleNamespace(cache_protected_len=3 if case == "unprotected" else 4),
                          pending_bootstrap=case == "pending", host_hit_length=int(case == "load"),
                          prefix_len=8, start_send_idx=1)
    if case == "seam":
        req.pic_hit_seam_positions[(0, 4)] = [1]
    scheduler = Scheduler()
    scheduler.maybe_send_cached_prefix_chunk(req)
    scheduler.maybe_send_cached_prefix_chunk(req)
    assert sends == ([(1, 4, False)] if case == "mixed" else [])


@pytest.mark.parametrize("mode", ["copy", "cursor", "hole", "rope", "selection", "recompute", "nonoverlap", "unsupported_pool", "quantized", "layout"])
@pytest.mark.parametrize("unified", [False, True])
def test_pd_identity_prefix_copy_precedes_send_on_forward_stream(monkeypatch, mode, unified):
    from contextlib import contextmanager
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.unified_memory_pool import UnifiedMHATokenToKVPool

    monkeypatch.delenv("SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX", raising=False)
    events = []
    @contextmanager
    def stream():
        events.append("enter")
        yield
        events.append("exit")

    class Native:
        def maybe_send_cached_prefix_chunk(self, req):
            if req.start_send_idx >= req.prefix_len:
                return
            assert req.pic_owned_hit_slots
            events.append("send")
            req.start_send_idx = req.prefix_len

    class Scheduler(NebulaSchedulerMixin, Native):
        pass

    scheduler = Scheduler()
    settings = SimpleNamespace(position_correction=mode == "rope",
                               recompute_positions=mode == "recompute",
                               correction_kind="token" if mode == "selection" else "range")
    scheduler.tree_cache = SimpleNamespace(algorithm=SimpleNamespace(settings=settings))
    scheduler.enable_overlap = mode != "nonoverlap"
    scheduler.enable_staging = False
    pool = object.__new__(UnifiedMHATokenToKVPool if unified else MHATokenToKVPool)
    from sglang.srt.mem_cache.memory_pool import UnquantizedKVCacheMethod
    pool.quant_method = object() if mode == "quantized" else UnquantizedKVCacheMethod()
    pool.kv_cache_layout = "hnd" if mode == "layout" else "nhd"
    pool.k_buffer = pool.v_buffer = []
    monkeypatch.setattr("sglang.srt.mem_cache.memory_pool.move_kv_cache_native",
                        lambda k, v, dst, src: events.append((dst.tolist(), src.tolist())))
    pool.move_kv_cache = lambda dst, src: events.append((dst.tolist(), src.tolist()))
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        get_kvcache=lambda: SimpleNamespace(full_kv_pool=object() if mode == "unsupported_pool" else pool),
        translate_kv_indices_for_transfer=lambda indices: indices + (100 if unified else 0),
        page_size=1,
    )
    scheduler.schedule_stream = object()
    scheduler.forward_stream = SimpleNamespace(wait_stream=lambda _: events.append("wait"))
    scheduler.forward_stream_ctx = stream()
    req = SimpleNamespace(
        pic_owned_hit_slots={(0, 2): torch.tensor([3, 4])}, prefix_len=2,
        pic_hit_segments=[(0, 2, b"hit")],
        pic_segment_entries={b"hit": SimpleNamespace(full_kv_slots=torch.tensor([1, 2]))},
        pic_miss_segments=[(1, 3)] if mode == "hole" else [(2, 3)],
        host_hit_length=0, pending_bootstrap=False, start_send_idx=int(mode == "cursor"),
    )
    scheduler.maybe_send_cached_prefix_chunk(req)
    scheduler.forward_stream_ctx = stream()
    scheduler.maybe_send_cached_prefix_chunk(req)
    copied = ([103, 104], [101, 102]) if unified else ([3, 4], [1, 2])
    if mode == "cursor":
        copied = (copied[0][1:], copied[1][1:])
    copied_early = mode in ("copy", "cursor") or (unified and mode in ("quantized", "layout"))
    assert events == (["enter", "wait", copied, "send", "exit"] if copied_early else [])
    assert req.pic_owned_hit_slots[(0, 2)].tolist() == [3, 4]


def _destination():
    freed = []
    info = {"kv_slots": torch.tensor([1, 2]), "mamba_slot": None, "n_tokens": 2}
    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(pic_scatter_timeout_s=30),
        tree_cache=SimpleNamespace(_entries={}, remove_inflight=lambda *_: None),
        token_to_kv_pool_allocator=SimpleNamespace(free=lambda slots: freed.append(slots)),
        disagg_prefill_bootstrap_queue=SimpleNamespace(
            kv_manager=SimpleNamespace(agent=SimpleNamespace(get_new_notifs=lambda: {}))
        ),
        _pic_scatter_pending={(7, 2): info},
    )
    return scheduler, info, freed


def _fallback(scheduler):
    req = SimpleNamespace(
        pic_combine=[{"room": 7, "seg_index": 2}],
        _pic_combine_seg_hashes={2: b"segment"},
    )
    entry = {"req": req, "hashes": [b"segment"], "deadline": 600}
    sx._fallback_terminal_segment(scheduler, entry, (7, 2), "peer shard failed")
    assert req.pic_combine == []
    assert req._pic_recompute_segments == {2}
    assert entry["hashes"] == []


def test_expired_deadline_does_not_release_live_dma(monkeypatch):
    scheduler, info, freed = _destination()
    scheduler._pic_scatter_pending.clear()
    scheduler._pic_scatter_quarantine = {(7, 2): info}
    info["fence_time"] = 600
    monkeypatch.setattr(sx.time, "monotonic", lambda: 601)

    sx._expire_scatter_state(scheduler)

    assert freed == []
    assert scheduler._pic_scatter_quarantine[(7, 2)] is info
    scheduler._pic_scatter_seen_notifs = {b"7|2|kv"}
    sx.drain_transfers(scheduler)
    assert len(freed) == 1
    assert scheduler._pic_scatter_quarantine == {}


def test_sibling_failure_fallback_waits_for_local_dma():
    scheduler, info, freed = _destination()

    _fallback(scheduler)

    assert freed == []
    assert scheduler._pic_scatter_quarantine[(7, 2)] is info
    scheduler._pic_scatter_seen_notifs = {b"7|2|kv"}
    sx.drain_transfers(scheduler)
    assert len(freed) == 1
    assert scheduler._pic_scatter_quarantine == {}


def test_terminal_cleanup_failure_still_drops_logical_leg_and_quarantines(monkeypatch):
    scheduler, info, freed = _destination()
    info["dma_terminal"] = True

    def fail_free(slots):
        raise RuntimeError("allocator temporarily unavailable")

    monkeypatch.setattr(scheduler.token_to_kv_pool_allocator, "free", fail_free)
    _fallback(scheduler)
    assert freed == []
    assert scheduler._pic_scatter_pending == {}
    assert scheduler._pic_scatter_quarantine[(7, 2)] is info
    assert not info.get("kv_freed")

    monkeypatch.setattr(scheduler.token_to_kv_pool_allocator, "free", freed.append)
    sx.drain_transfers(scheduler)
    sx.drain_transfers(scheduler)
    assert len(freed) == 1
    assert scheduler._pic_scatter_quarantine == {}


def test_terminal_ack_reclaims_quarantined_partial_write():
    scheduler, info, freed = _destination()
    scheduler._pic_scatter_pending.clear()
    scheduler._pic_scatter_quarantine = {(7, 2): info}
    # No completion notification exists for a failed, partially submitted WRITE.
    sx.handle_scatter_terminal(scheduler, 7, 2, "state submission failed")
    sx.drain_transfers(scheduler)
    sx.drain_transfers(scheduler)

    assert len(freed) == 1
    assert scheduler._pic_scatter_quarantine == {}
    assert scheduler._pic_scatter_terminal_errors == {}


@pytest.mark.parametrize("has_destination", [False, True])
def test_tp_fallback_keeps_terminal_ack_for_collective_reclaim(monkeypatch, has_destination):
    scheduler, info, freed = _destination()
    info["dma_terminal"] = True
    if not has_destination:
        scheduler._pic_scatter_pending.clear()
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: True)
    _fallback(scheduler)
    assert freed == []
    assert scheduler._pic_scatter_quarantine[(7, 2)]["dma_terminal"]
    sx._reclaim_quarantine(scheduler, lambda key, info: True)
    assert len(freed) == int(has_destination)
    assert scheduler._pic_scatter_quarantine == {}


def test_other_rank_terminal_cannot_release_live_shard(monkeypatch):
    from nebula.integrations.sglang.serving import scheduler as sched_module
    from sglang.srt.managers.io_struct import PicScatterHandleReq

    scheduler, info, freed = _destination()
    monkeypatch.setattr(sched_module, "get_parallel", lambda: SimpleNamespace(attn_tp_rank=1))
    request = PicScatterHandleReq(
        room=7, seg_index=2, combine_instance_id=99,
        terminal_error="rank zero failed", home_tp_rank=0,
    )

    NebulaSchedulerMixin.handle_pic_scatter_handle(scheduler, request)
    sx.drain_transfers(scheduler)

    assert freed == []
    assert scheduler._pic_scatter_pending[(7, 2)] is info


def test_unranked_failure_cannot_release_live_shard():
    from sglang.srt.managers.io_struct import PicScatterHandleReq

    scheduler, info, freed = _destination()
    request = PicScatterHandleReq(
        room=7, seg_index=2, combine_instance_id=99, terminal_error="dispatch failed",
    )

    NebulaSchedulerMixin.handle_pic_scatter_handle(scheduler, request)
    sx.drain_transfers(scheduler)

    assert freed == []
    assert scheduler._pic_scatter_pending[(7, 2)] is info


def test_source_terminal_names_shard_and_releases_only_matching_destination(monkeypatch):
    from nebula.integrations.sglang.serving import scheduler as sched_module
    from sglang.srt.managers.io_struct import PicScatterHandleReq

    source = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30))
    monkeypatch.setattr(sx, "get_parallel", lambda: SimpleNamespace(attn_tp_rank=1))
    sx._queue_terminal_failure(source, 7, 2, 99, "state submission failed")
    frame = source._pic_out_queue[0].handles[0]
    assert frame["home_tp_rank"] == 1

    scheduler, _info, freed = _destination()
    monkeypatch.setattr(sched_module, "get_parallel", lambda: SimpleNamespace(attn_tp_rank=1))
    NebulaSchedulerMixin.handle_pic_scatter_handle(scheduler, PicScatterHandleReq(**frame))
    sx.drain_transfers(scheduler)
    sx.drain_transfers(scheduler)

    assert len(freed) == 1
    assert scheduler._pic_scatter_pending == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native KV copy requires CUDA")
def test_static_pd_copy_works_without_speculative_copy_config(monkeypatch):
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    monkeypatch.delenv("SGLANG_NATIVE_MOVE_KV_CACHE", raising=False)
    monkeypatch.delenv("SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX", raising=False)
    pool = MHATokenToKVPool(size=15, page_size=1, dtype=torch.bfloat16,
                          head_num=2, head_dim=16, layer_num=2, device="cuda",
                          enable_memory_saver=False, enable_alt_stream=False,
                          kv_cache_layout="nhd")
    assert pool._kv_copy_config is None
    for buffers in (pool.k_buffer, pool.v_buffer):
        for index, buffer in enumerate(buffers):
            buffer.zero_()
            buffer[1:3].fill_(index + 1)
    sent = []
    class Native:
        def maybe_send_cached_prefix_chunk(self, req):
            if req.start_send_idx >= req.prefix_len:
                return
            torch.cuda.current_stream().synchronize()
            for buffers in (pool.k_buffer, pool.v_buffer):
                for buffer in buffers:
                    assert torch.equal(buffer[1:3], buffer[3:5])
            sent.append(req)
            req.start_send_idx = req.prefix_len
    class Scheduler(NebulaSchedulerMixin, Native):
        pass
    scheduler = Scheduler()
    scheduler.enable_overlap = True
    scheduler.enable_staging = False
    scheduler.tree_cache = SimpleNamespace(algorithm=HYPICAlgorithm(HYPICSetting(compose="transition")))
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        get_kvcache=lambda: SimpleNamespace(full_kv_pool=pool),
        translate_kv_indices_for_transfer=lambda indices: indices,
        page_size=1,
    )
    scheduler.schedule_stream = torch.cuda.current_stream()
    scheduler.forward_stream = torch.cuda.Stream()
    source = torch.tensor([1, 2], device="cuda")
    private = torch.tensor([3, 4], device="cuda")
    from nebula.integrations.sglang.cache.allocation import copy_kv_slots
    direct_allocator = SimpleNamespace(get_kvcache=lambda: pool,
                                       translate_kv_indices_for_transfer=lambda indices: indices)
    copy_kv_slots(direct_allocator, private, source)
    for buffers in (pool.k_buffer, pool.v_buffer):
        for buffer in buffers:
            assert torch.equal(buffer[1:3], buffer[3:5])
            buffer[3:5].zero_()
    req = SimpleNamespace(pic_owned_hit_slots={(0, 2): private}, prefix_len=2,
                          pic_hit_segments=[(0, 2, b"hit")],
                          pic_segment_entries={b"hit": SimpleNamespace(full_kv_slots=source)},
                          pic_miss_segments=[(2, 3)], host_hit_length=0,
                          pending_bootstrap=False, start_send_idx=0)
    for _ in range(2):
        scheduler.forward_stream_ctx = torch.cuda.stream(scheduler.forward_stream)
        scheduler.maybe_send_cached_prefix_chunk(req)
    assert sent == [req]
    assert pool._kv_copy_config is None
    assert req.pic_owned_hit_slots
