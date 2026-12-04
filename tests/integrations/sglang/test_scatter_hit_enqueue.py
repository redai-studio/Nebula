import types
import pytest
import nebula.integrations.sglang.serving.segments as seg
from nebula.integrations.sglang.cache.picache import PICache
from nebula.integrations.sglang.cache.prefix_keys import segment_cache_key


class _Entry:
    def __init__(self, seg_hash=None):
        self.seg_hash = seg_hash
        self.full_kv_slots = None
        self.lock_ref = 0
        self.last_access_time = 0.0
        self.hit_count = 0


class _TreeCache:
    _pic_inc_hit_count = PICache._pic_inc_hit_count
    _account_locked_entry = PICache._account_locked_entry
    segment_key = staticmethod(segment_cache_key)

    def __init__(self):
        self._entries = {}
        self._pic_residency_deltas = {}
        self._hicache_controller = None
        self.buffer_pipeline = self.storage_prefetch_retries = None

    def _emit_residency(self, seg_token_hash, op, is_replica=False):
        from nebula.integrations.sglang.cache.picache import PICache

        return PICache._emit_residency(
            self,
            seg_token_hash,
            op,
            is_replica,
        )


def _make_scheduler():
    from sglang.srt.managers.scheduler import Scheduler
    s = Scheduler.__new__(Scheduler)               # bypass __init__
    s.waiting_queue = []
    s.disaggregation_mode = None
    s.enable_priority_scheduling = False            # v0.5.14 _add_request_to_queue gate
    s.tree_cache = _TreeCache()
    s._entries = s.tree_cache._entries
    s._pic_out_queue = []
    s.server_args = types.SimpleNamespace(pic_scatter_timeout_s=30.0)
    s.scheduler_outputs = []
    s.ipc_channels = types.SimpleNamespace(
        send_to_tokenizer=types.SimpleNamespace(
            send_output=lambda *args: s.scheduler_outputs.append(args)
        )
    )
    return s


def _make_req(token_ids):
    class Request(types.SimpleNamespace):
        __hash__ = object.__hash__

    r = Request()
    r.pic_scatter_single_seg = True
    r.origin_input_ids = token_ids
    r.pic_segments = [(0, len(token_ids))]
    r.pic_segment_cacheable = [True]
    r.rid = "r1"
    r.priority = None                               # v0.5.14 priority gate expects the attr
    r.is_retracted = False
    r.to_finish = r.finished_reason = None
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    r.kv = ReqKvInfo()
    r.last_node = r.last_host_node = r.best_match_node = None
    r.full_untruncated_fill_ids = []
    r.prefix_len = 0
    r.token_indices_to_pool = r.beam_group = None
    r.pic_segment_entries = {}
    r.pic_hit_segments = []
    r.output_ids = []
    r.inflight_middle_chunks = 0
    r.traced_aborts = []
    r.time_stats = types.SimpleNamespace(
        set_wait_queue_entry_time=lambda: None,
        trace_ctx=types.SimpleNamespace(
            abort=lambda **kwargs: r.traced_aborts.append(kwargs)
        ),
    )
    return r


def test_hit_stashes_and_pins_not_enqueued():
    s = _make_scheduler()
    tok = [10, 11, 12]
    h = seg.segment_hash(tok)
    entry = _Entry(h)
    s.tree_cache._entries[h] = entry
    req = _make_req(tok)
    req.pic_scatter_meta = {"must_hit": True}

    s._add_request_to_queue(req)

    assert req not in s.waiting_queue               # NOT enqueued for prefill
    assert getattr(s, "_pic_hit_retire", []) == [(req, h)]
    assert entry.lock_ref == 1                       # hit-hold taken
    assert s.tree_cache._pic_residency_deltas == {}
    assert s.scheduler_outputs == []


def test_miss_enqueues_as_before():
    s = _make_scheduler()
    req = _make_req([99, 98])                        # hash absent
    req.pic_scatter_meta = {"must_hit": False}
    s._add_request_to_queue(req)
    assert req in s.waiting_queue
    assert getattr(s, "_pic_hit_retire", []) == []
    assert s.tree_cache._pic_residency_deltas == {}
    assert s.scheduler_outputs == []


@pytest.mark.parametrize("local_hit,peer_hit", [(True, False), (False, True),
                                               (True, True), (False, False)])
def test_tp_scatter_ingress_agrees_before_taking_hit_hold(monkeypatch, local_hit, peer_hit):
    import torch.distributed as dist
    from sglang.srt.disaggregation.utils import DisaggregationMode
    import nebula.integrations.sglang.transfer.scatter_xfer as sx

    s = _make_scheduler()
    s.disaggregation_mode = DisaggregationMode.PREFILL
    s.attn_tp_cpu_group = "tp"
    req = _make_req([5, 6])
    req.pic_scatter_meta = {"seg_index": 7}
    key = s.tree_cache.segment_key(req, (0, 2))
    entry = _Entry(key)
    if local_hit:
        s.tree_cache._entries[key] = entry
    votes = []

    def vote(count, *, op, group):
        assert op == dist.ReduceOp.SUM and group == "tp" and entry.lock_ref == 0
        votes.append(count.item())
        count.add_(int(peer_hit))

    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: True)
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(dist, "all_reduce", vote)
    s._add_request_to_queue(req)
    assert votes == [int(local_hit)]
    all_hit = local_hit and peer_hit
    assert s.waiting_queue == ([] if all_hit else [req])
    assert getattr(s, "_pic_hit_retire", []) == ([(req, key)] if all_hit else [])
    assert entry.lock_ref == int(all_hit)
    assert getattr(req, "_pic_recompute_segments", set()) == ({0} if local_hit != peer_hit else set())


def test_pic_drain_retires_hits(monkeypatch):
    import nebula.integrations.sglang.transfer.scatter_xfer as sx
    s = _make_scheduler()
    # _pic_drain also calls try_push_pending/drain_transfers — stub them
    monkeypatch.setattr(sx, "try_push_pending", lambda s: None)
    monkeypatch.setattr(sx, "drain_transfers", lambda s: None)
    retired = []
    monkeypatch.setattr(sx, "pic_scatter_retire",
                        lambda sch, r, h, *, recomputed: retired.append((r, h, recomputed)))
    req = _make_req([5, 6])
    h = seg.segment_hash([5, 6])
    s._pic_hit_retire = [(req, h)]

    s._pic_drain()

    assert retired == [(req, h, False)]
    assert s._pic_hit_retire == []


def test_pic_drain_emits_one_mixed_control_batch(monkeypatch):
    import nebula.integrations.sglang.transfer.scatter_xfer as sx
    from sglang.srt.managers.io_struct import (
        PicControlBatchOut,
        PicLoadEventOut,
        PicResidencyDeltaOut,
        PicScatterEnvelopeOut,
    )

    s = _make_scheduler()
    monkeypatch.setattr(sx, "try_push_pending", lambda s: None)
    monkeypatch.setattr(sx, "drain_transfers", lambda s: None)
    envelope = PicScatterEnvelopeOut(target_instance_id=7, handles=[{"room": 1}])
    completion = PicLoadEventOut(pic_load_meta={"reservation_id": 11})
    residency = PicResidencyDeltaOut(seg_token_hash=13, op="store")
    s._pic_out_queue = [envelope, completion]
    s.tree_cache._pic_residency_deltas[13] = residency

    s._pic_drain()
    s._pic_drain()

    assert s.scheduler_outputs == [
        (PicControlBatchOut(items=[envelope, completion, residency]),)
    ]


def _stub_drain(monkeypatch):
    import nebula.integrations.sglang.transfer.scatter_xfer as sx

    for name in ("try_push_pending", "drain_transfers"):
        monkeypatch.setattr(sx, name, lambda s: None)
    retired = []
    monkeypatch.setattr(sx, "pic_scatter_retire",
                        lambda s, r, h, *, recomputed: retired.append((r, h, recomputed)))
    return retired


@pytest.mark.parametrize("rank", [0, 1])
def test_tp_drain_shares_envelope_and_room_vote(monkeypatch, rank):
    import torch.distributed as dist
    import nebula.integrations.sglang.serving.scheduler as sm
    import nebula.integrations.sglang.transfer.scatter_xfer as sx
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers.io_struct import PicScatterEnvelopeOut

    _stub_drain(monkeypatch)
    scheduler = _make_scheduler()
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.attn_tp_cpu_group = "tp"
    scheduler._pic_combine_parked = [
        {"req": types.SimpleNamespace(bootstrap_room=room)} for room in (5, 6)
    ]
    handle = {"room": 9, "seg_index": 1, "dst_kv_indices": [4]}
    scheduler._pic_scatter_pending = {(9, 1): {}}
    mine = PicScatterEnvelopeOut(target_instance_id=7, handles=[handle])
    peer = PicScatterEnvelopeOut(target_instance_id=8, handles=[])
    scheduler._pic_out_queue = [mine]
    common, private = (5, b"shared"), (5, b"private")
    no_state, wrong_length = (5, b"shard-state"), (5, b"shard-length")
    reserved = {key: types.SimpleNamespace(kv=[4], state=[7])
                for key in (common, private, no_state, wrong_length)}
    finished = []
    scheduler.tree_cache.pic = types.SimpleNamespace(
        _hicache_controller=object(),
        reserve_home_hits=lambda _: reserved,
        finish_tp_home_hits=lambda owned, keys, group: finished.append((owned, keys, group)),
    )
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: True)
    parallel = types.SimpleNamespace(attn_tp_rank=rank, tp_size=2, pp_size=1,
                                     dp_size=1, attn_cp_size=1, dcp_size=1)
    monkeypatch.setattr(sm, "get_parallel", lambda: parallel)
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)

    def gather(out, value, **_):
        out[rank] = value
        out[1 - rank] = ([peer], {5, 7},
                         {(common, 1, True), (no_state, 1, False), (wrong_length, 2, True)},
                         False)

    monkeypatch.setattr(dist, "all_gather_object", gather)
    released = []
    def release(_, rooms):
        released.append(rooms)
        return rooms

    monkeypatch.setattr(sx, "_release_combines_lockstep", release)
    scheduler._pic_drain()
    if rank == 0:
        assert scheduler.scheduler_outputs[0][0].items == [mine, peer]
    else:
        assert not scheduler.scheduler_outputs
    assert released == [[5]]
    assert finished == [(reserved, [common], "tp")]
    assert scheduler._pic_scatter_pending[9, 1]["_pic_sent_to_rpc"]


@pytest.mark.parametrize("peer_active", [False, True])
def test_tp_empty_control_poll_preserves_local_output(monkeypatch, peer_active):
    import torch.distributed as dist
    import nebula.integrations.sglang.serving.scheduler as sm
    import nebula.integrations.sglang.transfer.scatter_xfer as sx
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers.io_struct import PicLoadEventOut, PicScatterEnvelopeOut

    _stub_drain(monkeypatch)
    scheduler = _make_scheduler()
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.attn_tp_cpu_group = "tp"
    completion = PicLoadEventOut(pic_load_meta={"reservation_id": 11})
    peer = PicScatterEnvelopeOut(target_instance_id=8, handles=[])
    scheduler._pic_out_queue = [completion]
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: True)
    monkeypatch.setattr(sm, "get_parallel", lambda: types.SimpleNamespace(attn_tp_rank=0))
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **_: tensor.fill_(int(peer_active)))

    def gather(out, value, **kwargs):
        assert peer_active
        out[:] = [value, ([peer], {5})]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    released = []
    monkeypatch.setattr(sx, "_release_combines_lockstep", lambda _, rooms: released.append(rooms))
    scheduler._pic_drain()
    assert scheduler.scheduler_outputs[0][0].items == [completion] + ([peer] if peer_active else [])
    assert released == [[]]


def test_queued_scatter_hit_retires_once_without_matching(monkeypatch):
    from sglang.srt.disaggregation.utils import DisaggregationMode

    retired = _stub_drain(monkeypatch)
    s = _make_scheduler()
    s.disaggregation_mode = DisaggregationMode.PREFILL
    req = _make_req([5, 6])
    h = seg.segment_hash([5, 6])
    entry = _Entry(h)
    # Raw host entries must stay host-only, with no prefix match/load-back.
    entry.full_kv_slots = None
    entry.host_value = object()
    s.tree_cache._entries[h] = entry
    s.waiting_queue = [req]
    s._pic_drain()
    s._pic_drain()
    assert s.waiting_queue == []
    assert retired == [(req, h, False)]
    assert entry.lock_ref == 1  # retire double records; real retire releases this hold
    assert entry.hit_count == 1 and entry.last_access_time > 0
    assert entry.full_kv_slots is None


def test_queued_scatter_prepared_terminal_and_retracted_stay_native(monkeypatch):
    from sglang.srt.disaggregation.utils import DisaggregationMode

    retired = _stub_drain(monkeypatch)
    for attr, value in (
        ("pic_scatter_single_seg", False), ("is_retracted", True),
        ("to_finish", object()), ("finished_reason", object()),
        ("req_pool_idx", 0), ("mamba_pool_idx", 0),
        ("last_node", object()), ("last_host_node", object()),
        ("best_match_node", object()), ("full_untruncated_fill_ids", [5, 6]),
        ("prefix_len", 1), ("pic_segment_entries", {b"h": object()}),
        ("pic_hit_segments", [(0, 2, b"h")]), ("output_ids", [7]),
        ("inflight_middle_chunks", 1),
    ):
        s = _make_scheduler()
        s.disaggregation_mode = DisaggregationMode.PREFILL
        req = _make_req([5, 6])
        setattr(req.kv if attr in ("req_pool_idx", "mamba_pool_idx") else req, attr, value)
        entry = _Entry(seg.segment_hash([5, 6]))
        s.tree_cache._entries[entry.seg_hash] = entry
        s.waiting_queue = [req]
        s._pic_drain()
        assert s.waiting_queue == [req], attr
        assert entry.lock_ref == 0, attr
    assert retired == []


def _make_admission_scheduler(monkeypatch):
    import sglang.srt.managers.scheduler as sm
    from sglang.srt.disaggregation.utils import DisaggregationMode

    s = _make_scheduler()
    s.disaggregation_mode = DisaggregationMode.PREFILL
    s.server_args.pp_size = 1
    s.server_args.prefill_max_requests = None
    s.grammar_manager = types.SimpleNamespace(has_waiting_grammars=lambda: False)
    for attr in ("enable_hierarchical_cache", "enable_priority_preemption",
                 "is_hybrid_swa", "enable_dynamic_chunking", "enable_lora",
                 "enable_hicache_storage", "is_mixed_chunk"):
        setattr(s, attr, False)
    s.enable_overlap = True
    s.running_batch = types.SimpleNamespace(reqs=[], batch_is_full=False, is_empty=lambda: True)
    s.chunked_req = None
    s.result_queue = []
    s._should_delay_dflash_prefill_for_batching = lambda n: False
    s.get_num_allocatable_reqs = lambda *args, **kwargs: 100
    s.policy = types.SimpleNamespace(
        calc_priority=lambda *args, **kwargs: None,
        shortest_prefill_chunk_limit=lambda *args: None,
    )
    s.min_free_slots_delayer = s.dynamic_chunk_sizer = None
    s.tp_worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(
        attn_backend=types.SimpleNamespace(), prefill_aware_swa=False,
    ))
    s.enable_lmcache = s.enable_unified_cache_external_linker = False
    s.hisparse_coordinator = None
    s.processed_tokens_counter = 0
    monkeypatch.setattr(sm, "get_schedule", lambda: types.SimpleNamespace(prefill_max_requests=None))
    s._pic_combine_priority = False
    s.chunked_prefill_size = s.page_size = s.max_prefill_tokens = 1
    s.max_prefill_bs = s.max_running_requests = 100
    s.priority_scheduling_preemption_threshold = 0
    s.truncation_align_size = s.dllm_config = None
    s.new_token_ratio_tracker = types.SimpleNamespace(current=1)
    s.req_to_token_pool = types.SimpleNamespace(available_size=lambda: 100)
    s.token_to_kv_pool_allocator = s.model_config = s.spec_algorithm = None
    s.load_inquirer = types.SimpleNamespace(_get_num_pending_tokens=lambda **kw: 0)
    s.rejected = set()
    s.matched = []

    class Adder:
        def __init__(self, *args, **kwargs):
            self.can_run_list = []
            self.preempt_list = []
            self.new_chunked_req = None
            self.rem_chunk_tokens = 0

        def add_one_req(self, req, **kwargs):
            if req.rid in s.rejected:
                return sm.AddReqResult.OTHER
            self.can_run_list.append(req)
            return sm.AddReqResult.CONTINUE

        def add_chunked_req(self, req):
            self.can_run_list.append(req)
            return None  # final chunk accepted this tick

    s.get_prefill_adder_class = lambda: Adder
    monkeypatch.setattr(sm, "set_time_batch", lambda *args: None)
    monkeypatch.setattr(sm, "PrefillStats", types.SimpleNamespace(from_adder=lambda *a, **k: None))
    monkeypatch.setattr(sm, "ScheduleBatch", types.SimpleNamespace(
        init_new=lambda reqs, *a, **k: types.SimpleNamespace(
            reqs=reqs, prepare_for_extend=lambda: None)))

    def request(rid, tokens):
        req = _make_req(tokens)
        req.rid = rid
        def prepare(*args):
            s.matched.append(rid)
            req.full_untruncated_fill_ids = list(tokens)
        req.init_next_round_input = prepare
        return req

    return s, request


def _prefill(scheduler):
    batch, scheduler.running_batch = scheduler._get_new_batch_prefill_raw(None, scheduler.running_batch)
    return batch


def test_scatter_admission_coalesces_only_accepted_and_active_producers(monkeypatch):
    s, request = _make_admission_scheduler(monkeypatch)
    leader, follower, other = (request("leader", [1, 2]), request("follower", [1, 2]),
                               request("other", [3, 4]))
    s.waiting_queue = [leader, follower, other]
    batch = _prefill(s)
    assert batch.reqs == [leader, other]
    assert s.waiting_queue == [follower]
    assert s.matched == ["leader", "other"]
    s.result_queue = [(batch, object())]
    assert _prefill(s) is None
    assert s.waiting_queue == [follower] and s.matched == ["leader", "other"]
    # Completion/abort removes the native active state. No cache publication
    # means the follower now computes; there is no persistent phantom leader.
    s.result_queue.clear()
    assert _prefill(s).reqs == [follower]


def test_scatter_rejected_producer_and_final_chunk_leave_no_phantom_blocker(monkeypatch):
    s, request = _make_admission_scheduler(monkeypatch)
    leader, follower = request("leader", [1, 2]), request("follower", [1, 2])
    s.rejected.add("leader")
    s.waiting_queue = [leader, follower]
    assert _prefill(s) is None
    s.waiting_queue.remove(leader)  # native abort/removal before another tick
    assert _prefill(s).reqs == [follower]
    s, request = _make_admission_scheduler(monkeypatch)
    chunk, follower = request("chunk", [1, 2]), request("follower", [1, 2])
    s.chunked_req = chunk
    s.waiting_queue = [follower]
    assert _prefill(s).reqs == [chunk]
    assert s.waiting_queue == [follower] and s.matched == ["chunk"]


def test_scatter_prepared_producer_still_coalesces_fresh_follower(monkeypatch):
    s, request = _make_admission_scheduler(monkeypatch)
    leader, follower = request("leader", [1, 2]), request("follower", [1, 2])
    leader.full_untruncated_fill_ids = [1, 2]  # previously considered, now admitted
    s.waiting_queue = [leader, follower]
    assert _prefill(s).reqs == [leader]
    assert s.waiting_queue == [follower] and s.matched == ["leader"]


def test_scatter_new_coalescing_keeps_tp_pp_and_generic_paths_unchanged(monkeypatch):
    import nebula.integrations.sglang.transfer.scatter_xfer as sx

    retired = _stub_drain(monkeypatch)
    for mode in ("tp", "pp", "cp", "generic"):
        s, request = _make_admission_scheduler(monkeypatch)
        monkeypatch.setattr(sx, "_attn_tp_gt1", lambda s: mode == "tp")
        # Skip existing TP transport collectives; check admission for TP and both
        # admission/tick for PP and generic loops.
        if mode == "pp":
            s.server_args.pp_size = 2
        elif mode == "cp":
            s.server_args.attn_cp_size = 2
        elif mode == "generic":
            s.disaggregation_mode = None
        leader, follower = request("leader", [1, 2]), request("follower", [1, 2])
        s.waiting_queue = [leader, follower]
        if mode != "tp":
            s.tree_cache._entries[seg.segment_hash([1, 2])] = _Entry(seg.segment_hash([1, 2]))
            s._pic_drain()
            assert s.waiting_queue == [leader, follower]
        assert _prefill(s).reqs == [leader, follower]
    assert retired == []
