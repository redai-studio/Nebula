"""Scheduler-owned cache views for the GIL-independent hit progress worker."""
from __future__ import annotations

import atexit
import ctypes as C
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess


def _library():
    source = Path(__file__).with_name('native')
    files = [source / name for name in ('progress.cpp', 'progress.h',
        'nixl_transport.cpp', 'nixl_transport.h', 'vendor/nixl_capi.h')]
    digest = hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()[:20]
    cache = Path(os.environ.get('SGLANG_JIT_CACHE_DIR', '/tmp/nebula-native')) / 'hit-progress' / digest
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / 'progress.so'
    with (cache / 'build.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not output.exists():
            temporary = output.with_suffix('.building.so')
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O3',
                '-shared', '-fPIC', '-pthread', str(source / 'progress.cpp'),
                str(source / 'nixl_transport.cpp'), '-ldl', '-o', str(temporary)], check=True)
            temporary.replace(output)
    lib = C.CDLL(str(output))  # ctypes releases the GIL; the worker calls no Python.
    pointer, u64, u32 = C.c_void_p, C.c_uint64, C.c_uint32
    signatures = {
        'create': ([C.c_char_p] * 3, pointer),
        'destroy': ([pointer], None), 'error': ([pointer], C.c_char_p),
        'register_memory': ([pointer, C.c_int, pointer, pointer, pointer, u32], C.c_int),
        'geometry': ([pointer, C.c_int, pointer, pointer, pointer, pointer, u32], C.c_int),
        'start': ([pointer], C.c_int),
        'peer_scratch': ([pointer, u64, u32, u32, u32], C.c_int),
        'prime_peer': ([pointer, C.c_char_p, u32, pointer, u32], C.c_int),
        'set_timeout': ([pointer, u64], C.c_int),
        'publish': ([pointer, pointer, u64, pointer, u32, pointer, u32,
                     C.c_int64, C.c_int, u64], u64),
        'post_kv': ([pointer, pointer, pointer, u32, pointer, u32], u64),
        'poll_kv': ([pointer, u64], C.c_int),
        'pin_count': ([pointer, pointer, u64], u64),
        'pin_snapshot': ([pointer, pointer, u32, pointer], C.c_int),
        'retire': ([pointer, pointer, u64], C.c_int),
        'clock': ([pointer], u64), 'initialize_clock': ([pointer, C.c_double], C.c_int),
        'has_events': ([pointer], C.c_int),
        'drain_touches': ([pointer, pointer, u32], u32),
        'ack_touches': ([pointer, u64], C.c_int),
        'drain_released': ([pointer, pointer, u32], u32),
        'drain_local': ([pointer, pointer, u32], u32),
        'take_local': ([pointer, u64], u64), 'clear': ([pointer], C.c_int),
        'stats': ([pointer, pointer], C.c_int),
    }
    for name, (args, result) in signatures.items():
        fn = getattr(lib, 'nb_hit_' + name)
        fn.argtypes, fn.restype = args, result
    return lib


def _sdk_library():
    spec = importlib.util.find_spec('nixl')
    package = Path(next(iter(spec.submodule_search_locations)))
    candidates = [*package.glob('libnixl_capi.so'),
                  *package.parent.glob('nixl*.libs/libnixl_capi.so'),
                  *package.parent.glob('.nixl*.libs/libnixl_capi.so')]
    if not candidates:
        raise RuntimeError('NIXL installation does not include libnixl_capi.so')
    return str(candidates[0])


def _u64(values):
    return (C.c_uint64 * len(values))(*map(int, values))


class _SchedulerWrite:
    """Cache terminal status across TP votes. The SDK owns the actual DMA handles."""
    def __init__(self, progress):
        self.progress = progress
        self.state = None

    def poll(self):
        if self.state is None:
            p = self.progress
            state = p.lib.nb_hit_poll_kv(p.handle, self.ticket)
            if state not in (1, -1):
                if state:
                    raise RuntimeError("Unknown scheduler WRITE terminal state")
                return "PROC"
            self.state = "DONE" if state == 1 else "ERR"
        return self.state


class HitProgress:
    """Only this adapter touches Python entries; the native worker owns DMA."""
    def __init__(self, scheduler, endpoint):
        from sglang.srt.mem_cache.unified_cache.components import base
        from nebula.integrations.sglang.transfer.scatter_xfer import _get_manager

        self.scheduler = scheduler  # Keep registered pools alive through native teardown.
        self.cache = getattr(scheduler.tree_cache, 'pic', scheduler.tree_cache)
        self.manager = _get_manager(scheduler)
        self.lib = _library()
        self.records = {}
        self._drain_buffers = {}
        self._pin_values = (C.c_uint64 * 0)()
        self._pin_count = C.c_uint32()
        settings = self.cache.algorithm.settings
        recipe = dict(ready=True, dummy_ids=list(self.cache.dummy_token_ids),
            has_state=self.cache.mamba_pool is not None,
            position_correction=settings.position_correction,
            recurrent_transition=settings.needs_transition_state)
        self.handle = self.lib.nb_hit_create(_sdk_library().encode(), endpoint.encode(),
                                            json.dumps(recipe).encode())
        if not self.handle:
            raise RuntimeError('Could not create native PIC hit transport')
        try:
            self._register_pools(self.manager.kv_args)
            self._reserve_peer_scratch()
            self._check(self.lib.nb_hit_set_timeout(self.handle,
                int(scheduler.server_args.pic_scatter_timeout_s * 1e9)))
            self._check(self.lib.nb_hit_initialize_clock(self.handle,
                float(base._LAST_ACCESS_TIME_COUNTER_FLOAT)))
            self._check(self.lib.nb_hit_start(self.handle))
        except BaseException:
            self.lib.nb_hit_destroy(self.handle)
            self.handle = None
            raise
        base._ACCESS_CLOCK = self.clock
        atexit.register(self.close)

    def _check(self, status):
        if status < 0:
            raise RuntimeError(self.lib.nb_hit_error(self.handle).decode())
        return status

    def _register(self, kind, memory_type, bases, strides, spans, devices, reg_bases, lengths):
        if not bases:
            return
        self._check(self.lib.nb_hit_register_memory(self.handle, memory_type,
            _u64(reg_bases), _u64(lengths), _u64([devices[0]] * len(reg_bases)), len(reg_bases)))
        self._check(self.lib.nb_hit_geometry(self.handle, kind, _u64(bases),
            _u64(strides), _u64(spans), _u64(devices), len(bases)))

    def _register_pools(self, args):
        from sglang.srt.disaggregation.base.conn import StateType
        gpu = int(args.gpu_id)
        kinds = getattr(args, 'kv_data_mem_kinds', None) or ['VRAM'] * len(args.kv_data_ptrs)
        if len(kinds) != len(args.kv_data_ptrs) or len(set(kinds)) > 1:
            raise ValueError('Source KV memory kinds must match the native homogeneous layout')
        memory_type = {'DRAM': 0, 'VRAM': 1}[kinds[0]] if kinds else 1
        self._register(0, memory_type, args.kv_data_ptrs, args.kv_item_lens, args.kv_item_lens,
            [gpu if memory_type else 0] * len(args.kv_data_ptrs), args.kv_data_ptrs, args.kv_data_lens)
        states = [i for i, kind in enumerate(args.state_types) if kind == StateType.MAMBA]
        if len(states) > 1:
            raise ValueError('Multiple Mamba state components are not a valid transfer layout')
        state_lens = []
        if states:
            i = states[0]
            state_lens = list(args.state_item_lens[i])
            ptrs = args.state_data_ptrs[i]
            self._register(1, 1, ptrs, state_lens, state_lens, [gpu] * len(ptrs),
                           ptrs, args.state_data_lens[i])
        for kind, prefix, spans in [(2, 'kv', args.kv_item_lens), (3, 'state', state_lens)]:
            bases = getattr(args, f'host_{prefix}_data_ptrs', ()) or ()
            mult = getattr(args, f'host_{prefix}_slot_mult', 1)
            self._register(kind, 0, bases, [n * mult for n in spans], spans,
                [0] * len(bases), getattr(args, f'host_{prefix}_reg_ptrs', ()) or (),
                getattr(args, f'host_{prefix}_reg_lens', ()) or ())

    def _reserve_peer_scratch(self):
        from nebula.integrations.sglang.serving.messages import PEER_GUARD_BYTES

        # This row belongs exclusively to the SDK worker until teardown.
        # Keep its manager alive until nb_hit_destroy drains outstanding DMA.
        self._peer_scratch = None
        slots = getattr(self.manager, "_pic_guard_slots", None)
        if slots:
            row = self.manager._pic_guard_scratch[0][slots[-1]]
            count = len(self.manager.kv_args.kv_data_lens)
            if row.nbytes == count * PEER_GUARD_BYTES and self.lib.nb_hit_peer_scratch(
                self.handle, row.data_ptr(), self.manager.kv_args.gpu_id, count, PEER_GUARD_BYTES
            ) == 0:
                slots.pop()
                self._peer_scratch = row

    def prime_peer(self, metadata, gpu, guards):
        if self._peer_scratch is None:
            guards = ()
        self._check(self.lib.nb_hit_prime_peer(
            self.handle, metadata.encode(), gpu, _u64(guards), len(guards)))

    def clock(self):
        return int(self.lib.nb_hit_clock(self.handle))

    def stats(self):
        names = ('accepted_prepare', 'committed_hit', 'remote_write_jobs', 'local_claims',
                 'terminal_success', 'terminal_failure', 'active_leases')
        values = (C.c_uint64 * len(names))()
        if self.handle is not None:
            self._check(self.lib.nb_hit_stats(self.handle, values))
        return dict(zip(names, map(int, values)))

    def publish(self, entry, *, ready_event=None, received=False):
        import numpy as np
        import torch

        if self.handle is None:
            return False
        device = entry.full_kv_slots is not None
        slots = entry.full_kv_slots if device else entry.host_value
        state = entry.mamba_state_slot if device else entry.mamba_host_value
        if slots is None:
            return False
        fingerprint = (id(slots), slots.data_ptr(), state, device)
        previous = self.records.get(id(entry))
        if previous is not None and previous['fingerprint'] == fingerprint:
            return True
        if previous is not None and self.pin_count(entry):
            return False  # Old physical layout stays alive until its last DMA.
        indices = getattr(slots, '_pic_xfer_indices', None)
        # For a completed WRITE with host indices the worker reads neither
        # the GPU slot-list clone nor an asynchronous D2H. Reloads still fence.
        received = received and indices is not None and entry.is_replica and state is None
        retained = []
        if indices is not None:
            indices = np.ascontiguousarray(indices, dtype=np.int64)
            retained.append(indices)
            index_ptr = indices.ctypes.data
        elif slots.device.type == 'cpu':
            indices = slots.to(dtype=torch.int64).contiguous()
            retained.append(indices)
            index_ptr = indices.data_ptr()
        else:
            indices = getattr(slots, '_pic_xfer_indices_cpu', None)
            if indices is None or indices.dtype != torch.int64 or not indices.is_contiguous():
                indices = torch.empty(slots.numel(), dtype=torch.int64, device='cpu', pin_memory=True)
                indices.copy_(slots, non_blocking=True)
                ready_event = None  # This new D2H is later than the original forward.
            retained.append(indices)
            index_ptr = indices.data_ptr()
        if ready_event is None and device and not received:
            ready_event = torch.cuda.Event()
            ready_event.record(torch.cuda.current_stream())
        tokens = np.ascontiguousarray(entry.token_ids.numpy(), dtype=np.int32)
        key = C.create_string_buffer(entry.seg_hash)
        generation = self.lib.nb_hit_publish(self.handle, key, id(entry),
            tokens.ctypes.data, tokens.size, index_ptr, slots.numel(),
            -1 if state is None else int(state), 0 if device else 1,
            0 if ready_event is None else ready_event.cuda_event)
        if not generation:
            error = self.lib.nb_hit_error(self.handle)
            if error:
                raise RuntimeError(error.decode())
            return False
        self.records[id(entry)] = dict(entry=entry, generation=generation,
            fingerprint=fingerprint, retained=retained, event=ready_event)
        self._pin_view = None
        return True

    def post_kv(self, entry, slots, handle, handles):
        from nebula.integrations.sglang.serving.hit_ingress import encode_handle

        raw = encode_handle(handle)
        write = _SchedulerWrite(self)
        handles.append(write)
        write.ticket = self.lib.nb_hit_post_kv(
            self.handle, entry.seg_hash, slots.ctypes.data, slots.size, raw, len(raw))
        if write.ticket:
            return True
        handles.pop()
        return False

    def pin_count(self, entry):
        record = self.records.get(id(entry))
        return 0 if record is None else int(self.lib.nb_hit_pin_count(self.handle,
            C.create_string_buffer(entry.seg_hash), record['generation']))

    def pin_snapshot(self):
        if self.handle is None:
            return frozenset()
        capacity = max(1, len(self.records))
        if len(self._pin_values) < 3 * capacity:
            self._pin_values = (C.c_uint64 * (3 * capacity))()
        while True:
            capacity = len(self._pin_values) // 3
            self._pin_count.value = 0
            status = self.lib.nb_hit_pin_snapshot(self.handle, self._pin_values,
                capacity, C.byref(self._pin_count))
            if status < 0 and self._pin_count.value > capacity:
                self._pin_values = (C.c_uint64 * (3 * self._pin_count.value))()
                continue
            self._check(status)
            break
        if not self._pin_count.value:
            return frozenset()
        # Read native holds on every call. Reuse only the Python conversion of
        # identical (identity, generation, holds) triples under the same owners.
        data = memoryview(self._pin_values).cast('B')[:24 * self._pin_count.value].tobytes()
        view = getattr(self, '_pin_view', None)
        if view is not None and data == view[0]:
            return view[1]
        pins = frozenset(identity for identity, generation, holds in struct.iter_unpack('=QQQ', data)
            if holds and (record := self.records.get(identity)) is not None
            and record['generation'] == generation)
        self._pin_view = data, pins
        return pins

    def retire(self, entry):
        record = self.records.get(id(entry))
        if record is None:
            return True
        status = self.lib.nb_hit_retire(self.handle,
            C.create_string_buffer(entry.seg_hash), record['generation'])
        self._check(status)
        if status:
            self.records.pop(id(entry))
            # Removing an unrelated owner cannot change a decoded pin set.
            if (view := getattr(self, "_pin_view", None)) and id(entry) in view[1]:
                self._pin_view = None
        return bool(status)

    def _drain(self, name, width):
        # Bound each owner turn; the next turn drains new concurrent events.
        result = []
        if self.handle is None:
            return result
        key = name, width
        values = self._drain_buffers.get(key)
        if values is None:
            values = self._drain_buffers[key] = (C.c_uint64 * (width * 256))()
        while True:
            n = getattr(self.lib, 'nb_hit_' + name)(self.handle, values, 256)
            result.extend(tuple(values[i * width:(i + 1) * width]) for i in range(n))
            if n < 256:
                return result

    def has_events(self):
        return self.handle is not None and self.lib.nb_hit_has_events(self.handle)

    def drain_touches(self):
        return [(self.records[identity]['entry'], sequence)
            for identity, _generation, sequence in self._drain('drain_touches', 3)
            if identity in self.records]

    def ack_touches(self, last_sequence):
        self._check(self.lib.nb_hit_ack_touches(self.handle, last_sequence))

    def released_entries(self):
        return [self.records[identity]['entry']
            for (identity,) in self._drain('drain_released', 1) if identity in self.records]

    def clear(self):
        # Hold the source even after local completion until all TP ranks retire it.
        if getattr(self.scheduler, "_pic_write_inflight", None):
            raise RuntimeError("Cannot clear the cache while scatter writes are in flight")
        if self.handle is not None:
            self._check(self.lib.nb_hit_clear(self.handle))
        self.records.clear()
        self._pin_view = None

    def drain_local(self):
        from nebula.integrations.sglang.cache.picache import acquire_segment_lock

        scheduler = self.scheduler
        for lease, room, segment in self._drain('drain_local', 3):
            identity = self.lib.nb_hit_take_local(self.handle, lease)
            if not identity:  # Cancelled before the owner adopted this claim.
                continue
            entry = self.records[identity]['entry']
            key = (room, segment)
            claim = scheduler.__dict__.get('_pic_local_hold_claims', {}).pop(key, None)
            if claim is not None and not claim['held']:
                acquire_segment_lock(scheduler.tree_cache, entry)
                claim['hold_hashes'].append(entry.seg_hash)
            scheduler.__dict__.setdefault('_pic_scatter_seg_recomputed', {})[key] = False
            scheduler.tree_cache.__dict__.setdefault('_pic_combine_hit_hashes', set()).add(entry.seg_hash)

    def close(self):
        if self.handle is not None:
            from sglang.srt.mem_cache.unified_cache.components import base
            if base._ACCESS_CLOCK == self.clock:
                base._LAST_ACCESS_TIME_COUNTER_FLOAT = base.float64(self.clock())
                base._ACCESS_CLOCK = None
            self.lib.nb_hit_destroy(self.handle)
            self.handle = None
            self.records.clear()


def configure_hit_progress(scheduler):
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.runtime_context import get_parallel
    from nebula.integrations.sglang.serving.hit_ingress import hit_endpoint

    if scheduler.disaggregation_mode != DisaggregationMode.PREFILL:
        return
    parallel = get_parallel()
    if parallel.pp_size != 1 or parallel.attn_cp_size != 1 or parallel.num_dp_ranks != 1:
        return
    endpoint = hit_endpoint(scheduler._pic_instance_id, parallel.dp_rank, parallel.attn_tp_rank)
    progress = HitProgress(scheduler, endpoint)
    cache = getattr(scheduler.tree_cache, 'pic', scheduler.tree_cache)
    cache._pic_hit_progress = progress
    scheduler._pic_hit_progress = progress
