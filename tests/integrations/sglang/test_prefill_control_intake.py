"""CPU boundaries for pre-forward transport progress (no model execution)."""
import ast
import os
import sys
import logging
import time
from collections import deque
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace as NS

import pytest

from test_prefill_ready_result import _method


ROOT = Path(__file__).resolve().parents[3]


class Generate:
    pass


class Handle:
    terminal_error = None


def test_control_intake_runs_before_native_forward_once(monkeypatch):
    from collections import defaultdict
    import nebula.integrations.sglang.plugin as plugin
    import sglang.srt.managers.scheduler as native
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    target = "sglang.srt.managers.scheduler.Scheduler.run_batch"
    assert "run_batch" in native.Scheduler.__dict__  # The real class owns it, not the mixin.
    events, result = [], object()
    def original(self, batch, *args, **kwargs):
        events.append(("forward", batch, args, kwargs))
        return result
    monkeypatch.setattr(native.Scheduler, "run_batch", original)
    monkeypatch.setattr(HookRegistry, "_hooks", defaultdict(list))
    monkeypatch.setattr(HookRegistry, "_patched", set())
    register = HookRegistry.register
    def only_run_batch(path, hook, kind=HookType.AFTER, **kwargs):
        if path == target:
            register(path, hook, kind, **kwargs)
    monkeypatch.setattr(HookRegistry, "register", only_run_batch)
    monkeypatch.setattr(plugin, "_register_attention_backends", lambda: None)
    monkeypatch.setattr(plugin, "register_ring_models", lambda: None)
    monkeypatch.setattr("sglang.srt.mem_cache.registry.register_radix_cache_backend", lambda *a: None)
    monkeypatch.setattr("sglang.srt.utils.is_cuda", lambda: False)
    plugin.register()
    HookRegistry.apply_hooks()
    assert target in HookRegistry._patched
    assert native.Scheduler.__dict__["run_batch"] is not original
    scheduler = native.Scheduler.__new__(native.Scheduler)
    scheduler._pic_prefill_control_intake = lambda batch: events.append(("intake", batch))
    scheduler._pic_prepare_pd_transfer_indices = lambda batch: events.append(("indices", batch))
    batch, proxy = object(), object()
    for args, kwargs in (((), {}), ((proxy,), {}), ((), {"pp_proxy_tensors": proxy})):
        events.clear()
        assert scheduler.run_batch(batch, *args, **kwargs) is result
        assert events == [("intake", batch), ("indices", batch), ("forward", batch, args, kwargs)]


@pytest.mark.parametrize("case", [
    "ordinary", "combine", "mamba", "scatter", "partial", "retracted",
    "dynamic_kv", "dynamic_state", "extra_state", "sparse", "checksum",
    "no_host_ordinary", "no_host_combine", "no_host_mamba_combine",
])
def test_final_pd_indices_only_snapshot_stable_rows(monkeypatch, case):
    import torch
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from nebula.integrations.sglang.cache.uni_cache import UniCache
    from nebula.integrations.sglang.serving import scheduler

    monkeypatch.setattr(scheduler, "get_parallel", lambda: NS(pp_size=1, attn_cp_size=1, dcp_size=1, tp_size=2))
    monkeypatch.setattr("sglang.srt.utils.common.async_d2h", torch.clone)
    req = NS(kv=NS(req_pool_idx=1), is_pic_combine=case in ("combine", "no_host_combine", "no_host_mamba_combine"),
             pic_scatter_single_seg=case == "scatter", pending_bootstrap=False,
             is_retracted=False, retracted_stain=case == "retracted", finished=lambda: False,
             to_finish=None, discard_output_reason=None, inflight_middle_chunks=0,
             extend_batch_idx=1, extend_end=2 if case == "partial" else 3, origin_input_ids=[1, 2, 3],
             _pic_pd_transfer_indices="stale")
    pool = NS(req_to_token=torch.tensor([[0, 0, 0], [29, 8, 73]]),
              req_index_to_mamba_index_mapping=torch.tensor([7, 19]),
              mamba_translate_is_fusable=True, mamba_v2p_table=object() if case == "dynamic_state" else None)
    state_types = [StateType.MAMBA] if case in ("mamba", "dynamic_state", "no_host_mamba_combine") else []
    if case == "extra_state":
        state_types.append(StateType.SWA)
    translation = (lambda self, x: x + 1) if case == "dynamic_kv" else BaseTokenToKVPoolAllocator.translate_kv_indices_for_transfer
    alloc = type("Allocator", (), {"translate_kv_indices_for_transfer": translation})()
    owner = NS(disaggregation_mode=DisaggregationMode.PREFILL, device="cuda",
               tree_cache=object.__new__(UniCache), enable_overlap=True, is_generation=True,
               kv_checksum_computer=object() if case == "checksum" else None,
               req_to_token_pool=pool, token_to_kv_pool_allocator=alloc,
               disagg_prefill_bootstrap_queue=NS(kv_manager=NS(kv_args=NS(state_types=state_types))))
    owner.tree_cache.pic = NS(_hicache_controller=None if case.startswith("no_host_") else object())
    batch = NS(reqs=[req], forward_mode=ForwardMode.EXTEND, spec_algorithm=NS(is_none=lambda: True),
               is_dllm=lambda: False, model_config=NS(is_encoder_decoder=False),
               hisparse_coordinator=object() if case == "sparse" else None)
    scheduler.NebulaSchedulerMixin._pic_prepare_pd_transfer_indices(owner, batch)
    if case not in ("ordinary", "combine", "mamba", "no_host_combine", "no_host_mamba_combine"):
        assert not hasattr(req, "_pic_pd_transfer_indices")
        return
    kv, state = req._pic_pd_transfer_indices
    pool.req_to_token.fill_(0)
    assert kv.tolist() == [29, 8, 73]
    assert state.item() == 19 if state_types else state is None


@pytest.fixture
def receiver():
    native = Path(os.environ["SGLANG_SOURCE_ROOT"])
    path = native / "python/sglang/srt/managers/scheduler_components/request_receiver.py"
    class Again(Exception):
        pass
    def pull(socket, _):
        if not socket:
            raise Again
        return socket.popleft()
    ns = dict(zmq=NS(Again=Again, ZMQError=Exception, NOBLOCK=1), sock_recv=pull,
              get_parallel=lambda: NS(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0),
              envs=NS(SGLANG_RUST_SERVER=NS(get=lambda: False)),
              PicScatterHandleReq=Handle, TokenizedGenerateReqInput=Generate,
              TokenizedEmbeddingReqInput=Generate, BatchTokenizedGenerateReqInput=Generate,
              BatchTokenizedEmbeddingReqInput=Generate)
    methods = ("progress_raw_request", "_progress_raw_request", "_pull_raw_reqs",
               "recv_limit_reached", "recv_requests")
    cls = type("Receiver", (), {name: _method(path, "SchedulerRequestReceiver", name, ns)
                                 for name in methods})
    rx = cls()
    rx.raw_staging, rx._ingress_active = [], False
    rx.recv_from_tokenizer, rx.recv_from_rpc = deque(), deque()
    rx.max_recv_per_poll = -1
    return rx, ns


def test_receiver_replays_ordinary_fifo_and_progress_is_single_frame(receiver):
    rx, _ = receiver
    first, second, handle = Generate(), Generate(), Handle()
    rx.recv_from_tokenizer.extend([first, second, handle, Handle()])
    posted = []
    for _ in range(3):
        rx.progress_raw_request(lambda h: posted.append(h) or True)
    assert posted == [handle]
    assert rx._pull_raw_reqs()[:2] == [first, second]


@pytest.mark.parametrize("terminal", [False, True])
def test_receiver_admin_and_terminal_are_barriers(receiver, terminal):
    rx, _ = receiver
    barrier = Handle() if terminal else object()
    if terminal:
        barrier.terminal_error = "cancelled"
    rx.recv_from_tokenizer.extend([barrier, Handle()])
    for _ in range(2):
        assert not rx.progress_raw_request(lambda h: pytest.fail("crossed barrier"))
    assert len(rx.recv_from_tokenizer) == 1


def test_receiver_only_again_means_no_input_and_no_recursive_consumer(receiver):
    rx, ns = receiver
    ns["sock_recv"] = lambda *_: (_ for _ in ()).throw(RuntimeError("socket failed"))
    with pytest.raises(RuntimeError, match="socket failed"):
        rx.progress_raw_request(lambda _: True)
    assert not rx._ingress_active
    rx._ingress_active = True
    assert rx.recv_requests() == []
    assert not rx.progress_raw_request(lambda _: pytest.fail("recursive read"))


@pytest.mark.parametrize("rust", [False, True])
def test_receiver_replay_honors_original_poll_limit(receiver, rust):
    rx, ns = receiver
    first, second = Generate(), Generate()
    rx.raw_staging = [first, second]
    rx.max_recv_per_poll = 1
    if rust:
        ns["envs"].SGLANG_RUST_SERVER.get = lambda: True
        rx.recv_from_tokenizer = NS(drain=lambda limit: pytest.fail("poll limit exceeded"))
    assert rx._pull_raw_reqs() == [first]
    assert rx.raw_staging == [second]


@pytest.fixture
def intake(monkeypatch):
    mode = object()
    events = []
    def install(name, **values):
        module = ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
    install("sglang.srt.disaggregation.utils", DisaggregationMode=NS(PREFILL=mode))
    install("sglang.srt.model_executor.forward_batch_info", ForwardMode=NS(EXTEND=mode))
    install("sglang.srt.managers.io_struct", TokenizedGenerateReqInput=Generate,
            TokenizedEmbeddingReqInput=Generate, BatchTokenizedGenerateReqInput=Generate,
            BatchTokenizedEmbeddingReqInput=Generate, PicScatterHandleReq=Handle)
    install("nebula.integrations.sglang.cache.prefix_keys", RADIX_PREFIX_SEG0_HASH=b"radix")
    install("nebula.integrations.sglang.transfer.scatter_xfer",
            try_push_pending=lambda s, **kw: events.append(("push", kw)),
            drain_transfers=lambda s: events.append("drain"))
    install("torch", cuda=NS(is_current_stream_capturing=lambda: False))
    parallel = NS(tp_size=1, dp_size=1, pp_size=1, attn_cp_size=1)
    ns = {"get_parallel": lambda: parallel}
    helper = _method(ROOT / "python/nebula/integrations/sglang/serving/scheduler.py",
                     "NebulaSchedulerMixin", "_pic_prefill_control_intake", ns)
    entry = NS(lock_ref=2)
    req = NS(is_pic_combine=True, pic_scatter_single_seg=False,
             pic_segment_entries={b"pic": entry}, pic_entry_locks={b"pic": (entry, 1)})
    req.lock = NS(node=req)
    receiver = NS(input_blocker=None, recv_skipper=None, scripted_scheduler_hook=None,
                  mm_receiver=None, raw_staging=[],
                  progress_raw_request=lambda dispatch: events.append("recv"))
    scheduler = NS(server_args=NS(pic_algorithm="epic"), device="cuda",
                   disaggregation_mode=mode, request_receiver=receiver,
                   _deferred_input_requests=[], _pic_combine_parked=[],
                   enable_hierarchical_cache=False, enable_lmcache=False,
                   enable_unified_cache_external_linker=False,
                   tree_cache=NS(pic=NS(_hicache_controller=None), _fixed_partition=False,
                                 _entries={b"pic": entry}),
                   handle_pic_scatter_handle=lambda h: events.append("handle"))
    batch = NS(reqs=[req], forward_mode=mode)
    return helper, scheduler, batch, entry, parallel, events


def test_intake_does_not_require_pending_sources_and_keeps_current_holds(intake):
    helper, scheduler, batch, entry, _, events = intake
    helper(scheduler, batch)
    assert events == ["recv", ("push", {"ready_only": True}), "drain"]
    assert entry.lock_ref == 2
    assert batch.reqs[0].pic_entry_locks[b"pic"] == (entry, 1)


@pytest.mark.parametrize("case", ["sc", "parked", "unheld", "replacement", "admin",
                                  "blocker", "tp", "fixed", "capture", "unknown", "mode"])
def test_unsafe_prepared_batch_keeps_original_path(intake, case):
    helper, scheduler, batch, entry, parallel, events = intake
    req = batch.reqs[0]
    if case == "sc": req.pic_scatter_single_seg = True
    elif case == "parked": scheduler._pic_combine_parked = [{"req": req}]
    elif case == "unheld": req.pic_entry_locks.clear()
    elif case == "replacement": scheduler.tree_cache._entries[b"pic"] = object()
    elif case == "admin": scheduler._deferred_input_requests = [object()]
    elif case == "blocker": scheduler.request_receiver.input_blocker = object()
    elif case == "tp": parallel.tp_size = 2
    elif case == "fixed": scheduler.tree_cache._fixed_partition = True
    elif case == "capture": sys.modules["torch"].cuda.is_current_stream_capturing = lambda: True
    elif case == "unknown": req.lock = None
    elif case == "mode": batch.forward_mode = object()
    helper(scheduler, batch)
    assert events == [] and entry.lock_ref == 2


def test_synthetic_prefix_uses_native_radix_admission_receipt(intake):
    helper, scheduler, batch, _, _, events = intake
    req = batch.reqs[0]
    req.pic_segment_entries = {b"radix": NS(lock_ref=0)}
    req.pic_entry_locks = {}
    req.uni_used_radix, req.last_node = True, 41
    req._pic_radix_lock = object()
    helper(scheduler, batch)
    assert events[-1] == "drain"
    events.clear()
    req._pic_radix_lock = None
    helper(scheduler, batch)
    assert events == []


def _function(path, name, namespace):
    node = next(n for n in ast.parse(path.read_text()).body if getattr(n, "name", None) == name)
    module = ast.Module(body=[*ast.parse("from __future__ import annotations").body, node], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def test_notification_duplicate_and_source_reap_preserve_active_request_slots(monkeypatch):
    sx = ROOT / "python/nebula/integrations/sglang/transfer/scatter_xfer.py"
    pic = ROOT / "python/nebula/integrations/sglang/cache/picache.py"
    mode = object()
    module = ModuleType("sglang.srt.disaggregation.utils")
    module.DisaggregationMode = NS(PREFILL=mode)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    original_slots, incoming_slots = object(), object()
    entry = NS(lock_ref=2, transient=True, full_kv_slots=original_slots)
    cache = NS(_entries={b"key": entry}, remove_inflight=lambda *_: None,
               _drop_entry=lambda _: pytest.fail("active slots freed"))
    freed = []
    agent = NS(get_new_notifs=lambda: {"peer": [b"7|0|kv|r0"]},
               check_xfer_state=lambda _: "DONE")
    namespace = dict(logger=logging.getLogger(__name__),
                     torch=NS(tensor=lambda value, **kw: value, int64=None),
                     _get_manager=lambda _: NS(agent=agent), _attn_tp_gt1=lambda _: False,
                     _expire_scatter_state=lambda _: None,
                     _completed_on_all_ranks=lambda _, values: values,
                     _reclaim_quarantine=lambda *_: 0, _try_release_combines=lambda *a, **kw: None,
                     log_pic_perf=lambda *a, **kw: None)
    _function(pic, "acquire_segment_lock", namespace)
    _function(pic, "release_segment_lock", namespace)
    for name in ("_poll_writes", "_reap_inflight", "_finish_pending_cleanup"):
        _function(sx, name, namespace)
    cache._pic_drain_hit_touches = MethodType(
        _method(pic, "PICache", "_pic_drain_hit_touches", namespace), cache)
    cache.inject_received_segment = MethodType(
        _method(pic, "PICache", "inject_received_segment", namespace), cache)
    drain = _function(sx, "drain_transfers", namespace)
    pending = {"seg_hash": b"key", "token_ids": [1, 2], "kv_slots": incoming_slots,
               "mamba_slot": None, "n_tokens": 2, "combine_hold_hashes": []}
    scheduler = NS(tree_cache=cache, disaggregation_mode=mode,
                   token_to_kv_pool_allocator=NS(free=freed.append),
                   _pic_scatter_pending={(7, 0): pending},
                   _pic_write_inflight=[dict(room=8, seg_index=1, seg_hash=b"key", handles=["dma"])])
    drain(scheduler)
    assert freed == [incoming_slots]
    assert cache._entries[b"key"] is entry and entry.full_kv_slots is original_slots
    # Request + new combine hold remain; only the old DMA hold was reaped.
    assert entry.lock_ref == 2 and pending["combine_hold_hashes"] == [b"key"]
    assert scheduler._pic_scatter_pending == {} and scheduler._pic_write_inflight == []


def test_source_ready_only_defers_first_d2h_then_uses_original_pin_handoff():
    sx = ROOT / "python/nebula/integrations/sglang/transfer/scatter_xfer.py"
    pic = ROOT / "python/nebula/integrations/sglang/cache/picache.py"
    entry = NS(lock_ref=1, full_kv_slots=NS(), mamba_state_slot=None, transient=False)
    item = dict(room=7, seg_index=0, seg_hash=b"key", deadline=time.monotonic() + 30,
                hold_released=False, combine_instance_id=9)
    handle = NS(segment_cache_key=b"key".hex(), combine_instance_id=9, skip_transfer=False)
    cache = NS(_entries={b"key": entry}, _pic_pending={})
    scheduler = NS(tree_cache=cache, _pic_push_pending=[item], _pic_scatter_handles={(7, 0): handle})
    posted = []
    namespace = dict(logger=logging.getLogger(__name__), time=time, np=NS(integer=int),
                     torch=NS(device=lambda value: value), _attn_tp_gt1=lambda _: False,
                     _entry_tier=lambda _: "device")
    _function(pic, "acquire_segment_lock", namespace)
    _function(pic, "release_segment_lock", namespace)
    _function(sx, "_start_write", namespace)
    push = _function(sx, "try_push_pending", namespace)
    def fire(scheduler, handle, entry, room, seg, handles, *, from_host):
        assert entry.lock_ref == 2
        handles.append("dma")
        posted.append((room, seg))
    namespace["_fire_write"] = fire
    push(scheduler, ready_only=True)
    assert posted == [] and scheduler._pic_push_pending == [item] and entry.lock_ref == 1
    entry.full_kv_slots._pic_xfer_indices = object()
    push(scheduler, ready_only=True)
    assert posted == [(7, 0)] and scheduler._pic_push_pending == []
    assert entry.lock_ref == 1 and scheduler._pic_write_inflight[0]["handles"] == ["dma"]
