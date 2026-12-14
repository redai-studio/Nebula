"""CPU ownership and pool-layout contracts at the Python/native boundary."""
import importlib.util
from pathlib import Path
import sys
import os
import re
import textwrap
import ctypes as C
from types import ModuleType, SimpleNamespace as NS

import pytest


@pytest.fixture
def runtime_module():
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location('hit_progress_adapter', root /
        'python/nebula/integrations/sglang/transfer/hit_progress.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('memory_kind,registration_kind,device', [('VRAM', 1, 3), ('DRAM', 0, 0)])
def test_host_geometry_preserves_layer_stride_and_full_buffer_registration(runtime_module, monkeypatch,
                                                                          memory_kind, registration_kind, device):
    state_type = object()
    conn = ModuleType('sglang.srt.disaggregation.base.conn')
    conn.StateType = NS(MAMBA=state_type)
    monkeypatch.setitem(sys.modules, conn.__name__, conn)
    runtime = object.__new__(runtime_module.HitProgress)
    registrations = []
    runtime._register = lambda *values: registrations.append(values)
    args = NS(gpu_id=3, kv_data_ptrs=[100], kv_item_lens=[32], kv_data_lens=[512],
        kv_data_mem_kinds=[memory_kind],
        state_types=[state_type], state_item_lens=[[64]], state_data_ptrs=[[200]],
        state_data_lens=[[1024]], host_kv_data_ptrs=[300], host_kv_slot_mult=4,
        host_kv_reg_ptrs=[280], host_kv_reg_lens=[4096],
        host_state_data_ptrs=[400], host_state_slot_mult=5,
        host_state_reg_ptrs=[360], host_state_reg_lens=[8192])
    runtime._register_pools(args)
    assert registrations == [
        (0, registration_kind, [100], [32], [32], [device], [100], [512]),
        (1, 1, [200], [64], [64], [3], [200], [1024]),
        (2, 0, [300], [128], [32], [0], [280], [4096]),
        (3, 0, [400], [320], [64], [0], [360], [8192]),
    ]


@pytest.mark.parametrize('status,retained', [(0, True), (1, False)])
def test_retire_keeps_python_buffer_owners_until_native_allows_reclaim(runtime_module, status, retained):
    runtime = object.__new__(runtime_module.HitProgress)
    entry = NS(seg_hash=b'k' * 16)
    owner = object()
    runtime.records = {id(entry): dict(generation=7, retained=[owner])}
    runtime.handle = 1
    runtime.lib = NS(nb_hit_retire=lambda *_: status)
    assert runtime.retire(entry) is not retained
    assert (id(entry) in runtime.records) is retained


def test_retire_failure_cannot_discard_buffer_owners(runtime_module):
    runtime = object.__new__(runtime_module.HitProgress)
    entry = NS(seg_hash=b'k' * 16)
    runtime.records = {id(entry): dict(generation=7, retained=[object()])}
    runtime.handle = 1
    runtime.lib = NS(nb_hit_retire=lambda *_: -1, nb_hit_error=lambda *_: b'bad generation')
    with pytest.raises(RuntimeError, match='bad generation'):
        runtime.retire(entry)
    assert id(entry) in runtime.records


def _bare_runtime(runtime_module):
    runtime = object.__new__(runtime_module.HitProgress)
    runtime.handle = 1
    runtime.records = {}
    runtime._drain_buffers = {}
    runtime._pin_values = (C.c_uint64 * 0)()
    runtime._pin_count = C.c_uint32()
    return runtime


@pytest.mark.parametrize("direct", [True, False])
def test_publication_waits_for_last_index_writer(runtime_module, monkeypatch, direct):
    import numpy as np
    calls = []
    event = NS(cuda_event=77)
    later = NS(cuda_event=88, record=lambda stream: calls.append("record"))
    indices = NS(dtype="int64", is_contiguous=lambda: direct, data_ptr=lambda: 500)
    copy = NS(data_ptr=lambda: 600, copy_=lambda *a, **k: calls.append("copy"))
    monkeypatch.setitem(sys.modules, "torch", NS(
        cuda=NS(Event=lambda: later, current_stream=lambda: object()),
        int64="int64", empty=lambda *a, **k: copy))
    slots = NS(device=NS(type="cuda"), data_ptr=lambda: 100, numel=lambda: 2,
               _pic_xfer_indices_cpu=indices)
    entry = NS(seg_hash=b"k"*16, full_kv_slots=slots, mamba_state_slot=None,
               token_ids=NS(numpy=lambda: np.array([1, 2], dtype=np.int32)))
    runtime = _bare_runtime(runtime_module)
    runtime.lib = NS(nb_hit_publish=lambda *args: calls.append((args[5], args[-1])) or 1)
    assert runtime.publish(entry, ready_event=event)
    assert calls == ([(500, 77)] if direct else ["copy", "record", (600, 88)])
    assert runtime.records[id(entry)]["event"] is (event if direct else later)


def test_pin_snapshot_filters_generations_and_reads_fresh_state(runtime_module):
    runtime = _bare_runtime(runtime_module)
    runtime.records = {11: dict(generation=3), 22: dict(generation=4)}
    batches = [[(11, 3, 1), (22, 99, 2)], [(22, 4, 1)]]
    buffers = []

    def snapshot(handle, values, capacity, count):
        rows = batches.pop(0)
        buffers.append(C.addressof(values))
        C.cast(count, C.POINTER(C.c_uint32))[0] = len(rows)
        for i, row in enumerate(rows):
            values[i * 3:i * 3 + 3] = row
        return 0

    runtime.lib = NS(nb_hit_pin_snapshot=snapshot)
    assert runtime.pin_snapshot() == frozenset({11})
    assert runtime.pin_snapshot() == frozenset({22})
    assert buffers[0] == buffers[1]


def test_identical_pin_snapshot_still_polls_native_and_checks_retirement(runtime_module):
    runtime = _bare_runtime(runtime_module)
    entry = NS(seg_hash=b'k' * 16)
    identity = id(entry)
    runtime.records[identity] = dict(generation=3)
    generations = iter([3, 3, 3, 4, 3, 3])

    def snapshot(handle, values, capacity, count):
        C.cast(count, C.POINTER(C.c_uint32))[0] = 1
        values[:3] = identity, next(generations), 1
        return 0

    runtime.lib = NS(nb_hit_pin_snapshot=snapshot, nb_hit_retire=lambda *_: 1)
    first = runtime.pin_snapshot()
    assert first == {identity} and runtime.pin_snapshot() is first
    unrelated = NS(seg_hash=b'x' * 16)
    runtime.records[id(unrelated)] = dict(generation=7)
    assert runtime.retire(unrelated)
    assert runtime.pin_snapshot() is first
    assert not runtime.pin_snapshot()
    assert runtime.pin_snapshot() == first
    assert runtime.retire(entry)
    assert not runtime.pin_snapshot()


def test_pin_snapshot_retries_explicit_capacity_failure(runtime_module):
    runtime = _bare_runtime(runtime_module)
    runtime.records = {11: dict(generation=3)}
    calls = []

    def snapshot(handle, values, capacity, count):
        calls.append(capacity)
        if len(calls) == 1:
            C.cast(count, C.POINTER(C.c_uint32))[0] = capacity + 1
            return -1
        C.cast(count, C.POINTER(C.c_uint32))[0] = 1
        values[:3] = (11, 3, 1)
        return 0

    runtime.lib = NS(nb_hit_pin_snapshot=snapshot)
    assert runtime.pin_snapshot() == frozenset({11})
    assert len(calls) == 2 and calls[1] > calls[0]


def test_pin_snapshot_failure_does_not_report_false_zero_pins(runtime_module):
    runtime = _bare_runtime(runtime_module)
    runtime.lib = NS(nb_hit_pin_snapshot=lambda *_: -1,
                     nb_hit_error=lambda *_: b'snapshot failed')
    with pytest.raises(RuntimeError, match='snapshot failed'):
        runtime.pin_snapshot()


def test_drain_reuses_native_output_storage_without_aliasing_returned_tuples(runtime_module):
    runtime = _bare_runtime(runtime_module)
    batches = [[(1, 2, 3)] * 256, [(4, 5, 6)], [(7, 8, 9)]]
    buffers = []

    def drain(handle, values, maximum):
        buffers.append(C.addressof(values))
        rows = batches.pop(0)
        for i, row in enumerate(rows):
            values[i * 3:i * 3 + 3] = row
        return len(rows)

    runtime.lib = NS(nb_hit_drain_touches=drain)
    first = runtime._drain('drain_touches', 3)
    assert len(first) == 257 and first[0] == (1, 2, 3) and first[-1] == (4, 5, 6)
    assert runtime._drain('drain_touches', 3) == [(7, 8, 9)]
    assert first[0] == (1, 2, 3) and first[-1] == (4, 5, 6)
    assert len(set(buffers)) == 1


def test_shutdown_drains_native_dma_before_freeing_registered_host_pools():
    path = Path(os.environ['SGLANG_SOURCE_ROOT']) / 'python/sglang/srt/managers/scheduler.py'
    source = path.read_text().split('    def release_host_resources(self)', 1)[1]
    source = re.split(r'\n    def ', source, maxsplit=1)[0]
    ns = dict(destroy_global_experts_capturer=lambda: None,
        destroy_global_indexer_capturer=lambda: None,
        rank_consensus_checker=NS(shutdown=lambda: None))
    exec(textwrap.dedent('    def release_host_resources(self)' + source), ns)
    events = []
    scheduler = NS(_pic_hit_progress=NS(close=lambda: events.append('drain')),
        hisparse_coordinator=None, decode_offload_manager=None,
        tree_cache=NS(release_host_resources=lambda: events.append('free')))
    ns['release_host_resources'](scheduler)
    assert events == ['drain', 'free']


def test_receive_publication_requires_both_notification_and_host_indices(runtime_module, monkeypatch):
    import torch

    runtime = _bare_runtime(runtime_module)
    events = []
    runtime.lib = NS(nb_hit_publish=lambda *args: events.append(args[-1]) or 1)
    monkeypatch.setattr(torch.cuda, 'Event', lambda: NS(cuda_event=8, record=lambda stream: None))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: 1)
    for received, indices in ((False, True), (True, False), (True, True)):
        slots = torch.tensor([2, 3])
        if indices:
            slots._pic_xfer_indices = slots.int().numpy()
        entry = NS(seg_hash=b'k'*16, full_kv_slots=slots, token_ids=torch.tensor([8, 9]),
                   is_replica=True, mamba_state_slot=None)
        assert runtime.publish(entry, received=received)
    assert events == [8, 8, 0]
