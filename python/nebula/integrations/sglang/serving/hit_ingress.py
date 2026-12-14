"""Independent per-rank hit ingress; misses retain the scheduler transport."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import struct
import time
from types import SimpleNamespace

logger = logging.getLogger(__name__)
_MAX_FRAME = 64 * 1024 * 1024


def hit_endpoint(instance_id, dp_rank, tp_rank):
    identity = hashlib.sha256(instance_id.encode()).hexdigest()[:20]
    dp_rank = 0 if dp_rank is None else dp_rank
    return f'/tmp/nebula-hit-{identity}-{dp_rank}-{tp_rank}.sock'


def configure_hit_ingress(manager, port_args):
    """Keep unsupported topologies on their existing scheduler route."""
    from nebula.integrations.sglang.server_args import is_pic_enabled
    from sglang.srt.runtime_context import get_parallel

    manager._pic_hit_ingress = None
    if not is_pic_enabled(manager.server_args) or not port_args.instance_id:
        return
    parallel = get_parallel()
    if parallel.num_dp_ranks != 1 or parallel.pp_size != 1 or parallel.attn_cp_size != 1:
        return
    manager._pic_hit_ingress = PicHitIngress(manager, [
        hit_endpoint(port_args.instance_id, 0, rank)
        for rank in range(parallel.attn_tp_size)])


def _string(value):
    encoded = (value or '').encode()
    return struct.pack('<I', len(encoded)) + encoded


def encode_handle(handle):
    """Keep peer handle field meanings and rank ownership unchanged."""
    rank = getattr(handle, 'home_tp_rank', None)
    target = getattr(handle, 'combine_instance_id', None)
    header = struct.pack('<QIiiQB', handle.room, handle.seg_index,
        -1 if rank is None else rank, getattr(handle, 'dst_gpu_id', 0),
        (1 << 64) - 1 if target is None else target,
        bool(getattr(handle, 'skip_transfer', False)))
    parts = [header]
    for name in ('terminal_error', 'segment_cache_key', 'agent_meta_b64', 'notif_kv', 'notif_mamba'):
        value = (getattr(handle, name, None) or '').encode()
        parts.append(struct.pack('<I', len(value)))
        parts.append(value)
    for name in ('dst_kv_ptrs', 'dst_kv_item_len', 'dst_state_data_ptrs',
                 'dst_state_item_lens', 'dst_state_dim_per_tensor',
                 'dst_kv_indices', 'dst_state_indices'):
        values = getattr(handle, name, None) or ()
        parts.append(struct.pack(f'<I{len(values)}Q', len(values), *values))
    return b''.join(parts)


def decode_handle(body):
    """Decode the native fallback into the unchanged peer request fields."""
    if len(body) < 29:
        raise ValueError('truncated PIC handle')
    room, segment, rank, gpu, target, skip = struct.unpack_from('<QIiiQB', body)
    result = dict(room=room, seg_index=segment, home_tp_rank=None if rank == -1 else rank,
                  dst_gpu_id=gpu, combine_instance_id=None if target == (1 << 64) - 1 else target,
                  skip_transfer=bool(skip))
    offset = 29
    for name in ('terminal_error', 'segment_cache_key', 'agent_meta_b64', 'notif_kv', 'notif_mamba'):
        if offset + 4 > len(body):
            raise ValueError('truncated PIC handle string')
        size, = struct.unpack_from('<I', body, offset)
        offset += 4
        if offset + size > len(body):
            raise ValueError('truncated PIC handle string')
        value = body[offset:offset + size].decode()
        result[name] = value or (None if name in ('terminal_error', 'segment_cache_key') else '')
        offset += size
    for name in ('dst_kv_ptrs', 'dst_kv_item_len', 'dst_state_data_ptrs',
                 'dst_state_item_lens', 'dst_state_dim_per_tensor', 'dst_kv_indices', 'dst_state_indices'):
        if offset + 4 > len(body):
            raise ValueError('truncated PIC handle vector')
        count, = struct.unpack_from('<I', body, offset)
        offset += 4
        if offset + count * 8 > len(body):
            raise ValueError('truncated PIC handle vector')
        result[name] = list(struct.unpack_from(f'<{count}Q', body, offset))
        if name == 'dst_state_dim_per_tensor' and not count:
            result[name] = None
        offset += count * 8
    if offset != len(body):
        raise ValueError('unexpected trailing PIC handle data')
    return result


def request_key(request, recipe, server_args):
    """Use the scheduler's attachment and key functions with its published recipe."""
    from nebula.integrations.sglang.cache.prefix_keys import segment_cache_key
    from nebula.integrations.sglang.serving.request import attach_request
    from nebula.integrations.sglang.server_args import resolve_algorithm

    view = SimpleNamespace(origin_input_ids=request.input_ids)
    attach_request(view, request, server_args)
    algorithm = resolve_algorithm(server_args)
    prefix = algorithm.cold_recompute_prefix_tokens(len(request.input_ids)) if recipe['has_state'] else 0
    return segment_cache_key(view, (0, len(request.input_ids)),
        dummy_ids=recipe['dummy_ids'], recurrent_prefix=prefix,
        position_correction=recipe['position_correction'],
        recurrent_transition=recipe['recurrent_transition'] if recipe['has_state'] else None)


class _RankConnection:
    def __init__(self, path, event, lost, timeout):
        self.path = path
        self.event = event
        self.lost = lost
        self.timeout = timeout
        self.closed = False
        self.writer = None
        self.reader_task = None
        self.pending = {}
        self.sequence = 0
        self.connect_lock = asyncio.Lock()
        self.recipe = None

    async def connect(self):
        async with self.connect_lock:
            if self.writer is not None:
                return
            self.closed = False
            reader, self.writer = await asyncio.open_unix_connection(self.path)
            self.reader_task = asyncio.create_task(self._read(reader))
            try:
                self.recipe = json.loads(await self.call(1))
            except BaseException:
                await self.close()
                raise

    async def call(self, opcode, payload=b''):
        if self.writer is None:
            raise ConnectionError('hit ingress is disconnected')
        self.sequence += 1
        sequence = self.sequence
        future = asyncio.get_running_loop().create_future()
        self.pending[sequence] = (opcode | 0x80, future)
        try:
            # One synchronous write per frame on this event loop. A stalled
            # drain must not serialize unrelated leases behind the first writer.
            self.writer.write(struct.pack('<IBQ', 9 + len(payload), opcode, sequence) + payload)
            await self.writer.drain()
            try:
                return await asyncio.wait_for(future, self.timeout)
            except asyncio.TimeoutError as error:
                if self.writer is not None:
                    self.writer.close()
                raise ConnectionError("hit ingress reply timed out") from error
        finally:
            self.pending.pop(sequence, None)

    async def _read(self, reader):
        try:
            while True:
                size, = struct.unpack('<I', await reader.readexactly(4))
                if not 9 <= size <= _MAX_FRAME:
                    raise ValueError('invalid hit ingress frame length')
                body = await reader.readexactly(size)
                opcode, sequence = struct.unpack_from('<BQ', body)
                if opcode == 0x40 and sequence == 0:
                    self.event(body[9:])
                    continue
                expected, future = self.pending[sequence]
                if opcode != expected:
                    raise ValueError('unexpected hit ingress reply opcode')
                if not future.done():
                    future.set_result(body[9:])
        except (Exception, asyncio.CancelledError) as error:
            for _, future in list(self.pending.values()):
                if not future.done():
                    future.set_exception(ConnectionError(f'hit ingress connection lost: {error}'))
        finally:
            if self.writer is not None:
                self.writer.close()
                self.writer = None
            if not self.closed:
                self.lost()

    async def close(self):
        self.closed = True
        writer = self.writer
        if self.reader_task is not None:
            self.reader_task.cancel()
            await asyncio.gather(self.reader_task, return_exceptions=True)
            self.reader_task = None
        if writer is not None:
            writer.close()
            await writer.wait_closed()
        self.writer = None


async def _peer_calls(*calls, return_exceptions=False):
    """Keep rank fan-out concurrent without scheduling a task for one peer."""
    if not calls:
        return []
    if len(calls) > 1:
        return await asyncio.gather(*calls, return_exceptions=return_exceptions)
    try:
        return [await calls[0]]
    except Exception as error:  # Caller cancellation must still propagate.
        if not return_exceptions:
            raise
        return [error]


class PicHitIngress:
    def __init__(self, manager, paths, *, key_fn=None):
        self.manager = manager
        self.timeout = float(getattr(getattr(manager, 'server_args', None), 'pic_scatter_timeout_s', 30))
        self.connections = [_RankConnection(path, lambda body, rank=rank: self._event(rank, body),
                            lambda rank=rank: self._lost(rank), self.timeout)
                            for rank, path in enumerate(paths)]
        self.key_fn = key_fn or (lambda req, recipe: request_key(req, recipe, manager.server_args))
        self.leases = {}
        self.requests = {}
        self.forward_tasks = set()
        self.abort_epoch = 0
        self.recovery_tasks = {}
        self.terminal_acks = set()
        self.handle_acks = set()
        self.handle_ranks = set()
        self.pending_declines = {}
        self.pending_handles = {}
        self.closing = False

    async def _ready(self):
        await _peer_calls(*(connection.connect() for connection in self.connections))
        for identity in list(self.pending_declines):
            await self._send_decline(identity)
        recipes = [connection.recipe for connection in self.connections]
        return bool(recipes) and all(recipe == recipes[0] and recipe.get('ready') is True for recipe in recipes)

    async def send_handle(self, handle):
        """Only a never-sent H may fall back directly to the scheduler."""
        if getattr(handle, 'terminal_error', None) is not None:
            return False
        rank = getattr(handle, 'home_tp_rank', None)
        ranks = list(range(len(self.connections))) if rank is None else [rank]
        identities = [(item, handle.room, handle.seg_index) for item in ranks]
        try:
            if not await self._ready():
                if any(identity in self.pending_handles for identity in identities):
                    raise ConnectionError('native H owner is not ready')
                return False
        except (OSError, ConnectionError):
            if any(identity in self.pending_handles for identity in identities):
                for item in ranks:
                    self._lost(item)
                raise ConnectionError('native H ownership is unresolved; direct fallback is unsafe')
            return False
        body = encode_handle(handle)
        for identity in identities:
            self.pending_handles[identity] = body
        self.handle_ranks.update(ranks)
        replies = await _peer_calls(*(self.connections[item].call(5, body) for item in ranks),
                                    return_exceptions=True)
        failed = set()
        for identity, reply in zip(identities, replies):
            if isinstance(reply, BaseException):
                failed.add(identity[0])
                self._lost(identity[0])
            else:
                self.pending_handles.pop(identity, None)
        recoveries = [self.recovery_tasks[item] for item in failed if item in self.recovery_tasks]
        if recoveries:
            await asyncio.gather(*(asyncio.shield(task) for task in recoveries))
        if any(identity in self.pending_handles for identity in identities):
            raise ConnectionError('native H acceptance timed out; native ownership retained')
        return True

    async def try_submit(self, request):
        meta = getattr(request, 'pic_scatter_meta', None) or {}
        if not getattr(request, 'pic_scatter_single_seg', False):
            return False
        abort_epoch = self.abort_epoch
        try:
            if not await self._ready():
                await self._decline(meta)
                return False
            if any(getattr(request, name, None) is not None for name in (
                    'mm_inputs', 'lora_id', 'input_embeds', 'positional_embed_overrides',
                    'session_id', 'session_params')):
                await self._decline(meta)
                return False
            key = self.key_fn(request, self.connections[0].recipe)
            if len(key) != 16:
                raise ValueError('PIC segment key must contain 16 bytes')
            deadline = time.monotonic_ns() + int(self.manager.server_args.pic_scatter_timeout_s * 1e9)
            tokens = request.input_ids
            payload = key + struct.pack('<QIQI', meta['scatter_room'], meta['seg_index'], deadline, len(tokens))
            payload += struct.pack(f'<{len(tokens)}I', *tokens) + _string(request.rid) + bytes([bool(meta.get('is_local'))])
            replies = await _peer_calls(*(connection.call(2, payload) for connection in self.connections), return_exceptions=True)
        except (OSError, ConnectionError):
            await self._decline(meta)
            return False
        leases = [(rank, struct.unpack('<Q', reply)[0]) for rank, reply in enumerate(replies)
                  if isinstance(reply, bytes) and len(reply) == 8]
        if len(leases) != len(self.connections) or any(lease == 0 for _, lease in leases):
            await _peer_calls(*(self.connections[rank].call(4, struct.pack('<Q', lease))
                                for rank, lease in leases if lease), return_exceptions=True)
            await self._decline(meta)
            return False
        work = dict(request=request, leases=set(leases), done=set(), terminal=set(), emitted=False)
        self.requests[request.rid] = work
        for rank, lease in leases:
            self.leases[rank, lease] = work
        state = self.manager.rid_to_state.get(request.rid)
        if state is not None:
            state.dispatched = True
        # From the first COMMIT onward the native service owns this request.
        # A failed response must never resubmit an ambiguously accepted DMA.
        results = await _peer_calls(*(self.connections[rank].call(3, struct.pack('<Q', lease))
                                     for rank, lease in leases), return_exceptions=True)
        for (rank, _), result in zip(leases, results):
            if result != b'\x01':
                self._lost(rank)
        if getattr(state, 'abort_sent', False) or self.abort_epoch != abort_epoch:
            cancellation = self.abort(request.rid)
            if cancellation is not None:
                await cancellation
        return True

    def _lost(self, rank):
        if self.closing or rank in self.recovery_tasks:
            return
        if (rank not in self.handle_ranks and not any(identity[0] == rank
                for identity in (*self.leases, *self.terminal_acks, *self.handle_acks,
                                 *self.pending_declines, *self.pending_handles))):
            return
        task = asyncio.create_task(self._recover(rank))
        self.recovery_tasks[rank] = task
        task.add_done_callback(lambda done: self._recovery_done(rank, done))
        task.add_done_callback(self._forward_done)

    def _recovery_done(self, rank, task):
        self.recovery_tasks.pop(rank, None)
        if not task.cancelled() and task.exception() is None and task.result() is True:
            if self.connections[rank].writer is None:
                self._lost(rank)

    async def _recover(self, rank):
        connection = self.connections[rank]
        deadline = time.monotonic() + self.timeout
        delay = 0.05
        while not self.closing:
            identities = {identity for identity in (*self.leases, *self.terminal_acks) if identity[0] == rank}
            try:
                await connection.connect()
                # Transfer ownership back before resending ambiguous H or commits.
                for identity in list(self.pending_declines):
                    if identity[0] == rank:
                        await self._send_decline(identity)
                for identity, body in list(self.pending_handles.items()):
                    if identity[0] == rank:
                        await connection.call(5, body)
                        self.pending_handles.pop(identity, None)
                for identity in list(self.handle_acks):
                    if identity[0] == rank:
                        _, room, segment = identity
                        await connection.call(10, struct.pack('<QI', room, segment))
                        self.handle_acks.discard(identity)
                for identity in identities:
                    _, lease = identity
                    reply = await connection.call(8, struct.pack('<Q', lease))
                    work = self.leases.get(identity)
                    if reply != b'\x01':
                        if work is not None:
                            self._fail_work(work, f'native rank {rank} no longer owns lease {lease}')
                        self.terminal_acks.discard(identity)
                        continue
                    if identity in self.terminal_acks:
                        await connection.call(9, struct.pack('<Q', lease))
                        self.terminal_acks.discard(identity)
                    elif identity in self.leases:
                        work = self.leases[identity]
                        if work.get('cancelled', False):
                            await connection.call(7, struct.pack('<Q', lease))
                        elif await connection.call(3, struct.pack('<Q', lease)) != b'\x01':
                            raise ConnectionError('native rejected resumed hit commit')
                return True
            except (OSError, ConnectionError, ValueError):
                if time.monotonic() >= deadline:
                    for identity in identities:
                        work = self.leases.get(identity)
                        if work is not None:
                            self._fail_work(work, f'native rank {rank} recovery timed out; DMA remains native-owned')
                        self.terminal_acks.discard(identity)
                    logger.error("PIC hit rank %s connection recovery timed out", rank)
                    return False
                await asyncio.sleep(delay)
                delay = min(delay * 2, 1)

    def _fail_work(self, work, error):
        request = work['request']
        logger.error('PIC hit terminal recovery failure rid=%s: %s', request.rid, error)
        self.manager.rid_to_state.pop(request.rid, None)
        self.requests.pop(request.rid, None)
        for identity in work['leases']:
            self.leases.pop(identity, None)
        if not work['emitted'] and getattr(request, 'pic_load_meta', None):
            from nebula.integrations.sglang.serving.messages import PicLoadEventOut
            work['emitted'] = True
            self._emit(PicLoadEventOut(pic_load_meta={**request.pic_load_meta, 'native_error': error}))
        # No synthetic DMA-terminal envelope: native retains and drains its pins.

    async def _ack_terminal(self, identity):
        if identity not in self.terminal_acks:
            return
        rank, lease = identity
        try:
            await self.connections[rank].call(9, struct.pack('<Q', lease))
            self.terminal_acks.discard(identity)
        except (OSError, ConnectionError):
            self._lost(rank)

    def abort(self, rid='', abort_all=False):
        """Explicit engine aborts cancel native leases; RPC cancellation does not."""
        if abort_all:
            self.abort_epoch += 1
        works = list(self.requests.values()) if abort_all else [self.requests[rid]] if rid in self.requests else []
        if not works:
            return None
        for work in works:
            work['cancelled'] = True

        async def cancel():
            identities = [identity for work in works for identity in work['leases']]
            results = await asyncio.gather(*(self.connections[rank].call(7, struct.pack('<Q', lease))
                for rank, lease in identities), return_exceptions=True)
            for (rank, _), result in zip(identities, results):
                if isinstance(result, BaseException):
                    self._lost(rank)

        task = asyncio.create_task(cancel())
        self.forward_tasks.add(task)
        task.add_done_callback(self._forward_done)
        return task

    async def _send_decline(self, identity):
        # Readiness and recovery can race the original miss. Only an ACK
        # removes the entry. Cancellation or connection loss permits a retry.
        while identity in self.pending_declines:
            sending = self.pending_declines[identity]
            if sending is not None:
                await sending.wait()
                continue
            rank, room, segment = identity
            sending = self.pending_declines[identity] = asyncio.Event()
            try:
                await self.connections[rank].call(6, struct.pack('<QI', room, segment))
            finally:
                self.pending_declines[identity] = None
                sending.set()
            del self.pending_declines[identity]

    async def _decline(self, meta):
        if 'scatter_room' not in meta or 'seg_index' not in meta:
            return
        room, segment = meta['scatter_room'], meta['seg_index']
        identities = [(rank, room, segment) for rank in range(len(self.connections))]
        for identity in identities:
            self.pending_declines.setdefault(identity, None)
        async def send(identity):
            try:
                await self._send_decline(identity)
            except (OSError, ConnectionError):
                self._lost(identity[0])
        await _peer_calls(*(send(identity) for identity in identities))

    async def _forward_handle(self, values, rank):
        from sglang.srt.managers.io_struct import PicScatterHandleReq
        try:
            await self.manager._async_dispatch_to_scheduler(PicScatterHandleReq(**values))
        except Exception:
            if self.connections[rank].writer is not None:
                self.connections[rank].writer.close()
            self._lost(rank)
            raise
        identity = (rank, values['room'], values['seg_index'])
        self.handle_acks.add(identity)
        await self._ack_handle(identity)

    async def _ack_handle(self, identity):
        rank, room, segment = identity
        try:
            await self.connections[rank].call(10, struct.pack('<QI', room, segment))
            self.handle_acks.discard(identity)
        except (OSError, ConnectionError):
            self._lost(rank)

    def _forward_done(self, task):
        self.forward_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error('PIC hit fallback handle handoff failed: %s', task.exception())

    def _event(self, rank, payload):
        if len(payload) < 13:
            raise ValueError('truncated hit ingress event')
        lease, stage, length = struct.unpack_from('<QBI', payload)
        if len(payload) != 13 + length:
            raise ValueError('invalid hit ingress event length')
        if stage == 4:
            self.handle_ranks.add(rank)
            values = decode_handle(payload[13:])
            task = asyncio.create_task(self._forward_handle(values, rank))
            self.forward_tasks.add(task)
            task.add_done_callback(self._forward_done)
            return
        error = payload[13:].decode()
        work = self.leases.get((rank, lease))
        if work is None:
            return
        request = work['request']
        if stage == 1:
            work['done'].add((rank, lease))
        elif stage in (2, 3):
            identity = (rank, lease)
            if identity in work['terminal']:
                return
            self.terminal_acks.add(identity)
            task = asyncio.create_task(self._ack_terminal(identity))
            self.forward_tasks.add(task)
            task.add_done_callback(self._forward_done)
            self.leases.pop(identity, None)
            work['done'].add((rank, lease))
            work['terminal'].add((rank, lease))
            if stage == 3:
                from nebula.integrations.sglang.serving.messages import PicScatterEnvelopeOut
                meta = request.pic_scatter_meta
                self._emit(PicScatterEnvelopeOut(target_instance_id=meta['combine_instance_id'], handles=[dict(
                    room=meta['scatter_room'], seg_index=meta['seg_index'],
                    combine_instance_id=meta['combine_instance_id'],
                    home_tp_rank=rank, terminal_error=error)]))
        else:
            raise ValueError('unknown hit ingress event stage')
        if work['done'] == work['leases'] and not work['emitted']:
            work['emitted'] = True
            if getattr(request, 'pic_load_meta', None):
                from nebula.integrations.sglang.serving.messages import PicLoadEventOut
                self._emit(PicLoadEventOut(pic_load_meta=request.pic_load_meta))
        if work['terminal'] == work['leases']:
            self.manager.rid_to_state.pop(request.rid, None)
            self.requests.pop(request.rid, None)
            for identity in work['leases']:
                self.leases.pop(identity, None)

    def _emit(self, value):
        callback = getattr(self.manager, '_pic_out_cb', None)
        if callback is not None:
            callback(value)

    async def close(self):
        self.closing = True
        for task in list(self.recovery_tasks.values()):
            task.cancel()
        await asyncio.gather(*list(self.recovery_tasks.values()), return_exceptions=True)
        if self.forward_tasks:
            await asyncio.gather(*list(self.forward_tasks), return_exceptions=True)
        await asyncio.gather(*(connection.close() for connection in self.connections))
