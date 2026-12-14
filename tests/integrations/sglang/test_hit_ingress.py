"""Socket-level checks without a Scheduler or GPU dependency."""
import asyncio
import ast
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

_SOURCE = Path(__file__).resolve().parents[3] / 'python/nebula/integrations/sglang/serving/hit_ingress.py'


def load_module():
    spec = importlib.util.spec_from_file_location('hit_ingress', _SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HitIngressTest(unittest.IsolatedAsyncioTestCase):
    async def test_default_dp_rank_uses_same_endpoint_as_tokenizer(self):
        self.assertEqual(self.module.hit_endpoint('instance', None, 0),
                         self.module.hit_endpoint('instance', 0, 0))

    async def asyncSetUp(self):
        self.module = load_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.servers = []
        self.records = []
        self.writers = []

    async def asyncTearDown(self):
        for writer in self.writers:
            writer.close()
            await writer.wait_closed()
        for server in self.servers:
            server.close()
            await server.wait_closed()
        self.tmp.cleanup()

    async def test_stalled_drain_preserves_whole_frames_and_reply_identity(self):
        conn = self.module._RankConnection('', None, None, 1)
        ready = asyncio.Event()
        frames = []
        conn.writer = SimpleNamespace(write=frames.append, drain=ready.wait)
        first = asyncio.create_task(conn.call(2, b'prepare'))
        second = asyncio.create_task(conn.call(3, b'commit'))
        await asyncio.sleep(0)
        try:
            self.assertEqual(frames, [struct.pack('<IBQ', 16, 2, 1) + b'prepare',
                                      struct.pack('<IBQ', 15, 3, 2) + b'commit'])
            self.assertFalse(first.done() or second.done())
        finally:
            for seq, (_, response) in reversed(list(conn.pending.items())):
                response.set_result(seq)
            ready.set()
        self.assertEqual(await asyncio.gather(first, second), [1, 2])
        self.assertFalse(conn.pending)

    async def rank(self, index, lease):
        path = f'{self.tmp.name}/{index}.sock'
        async def serve(reader, writer):
            self.writers.append(writer)
            try:
                while True:
                    size, = struct.unpack('<I', await reader.readexactly(4))
                    frame = await reader.readexactly(size)
                    opcode, seq = struct.unpack_from('<BQ', frame)
                    self.records.append((index, opcode, frame[9:]))
                    if opcode == 1:
                        body = json.dumps(dict(ready=True, dummy_ids=[], has_state=False,
                            position_correction=True, recurrent_transition=False)).encode()
                    elif opcode == 2:
                        body = struct.pack('<Q', lease)
                    elif opcode == 3:
                        body = b'\x01'
                    else:
                        body = b''
                    reply = struct.pack('<BQ', opcode | 0x80, seq) + body
                    writer.write(struct.pack('<I', len(reply)) + reply)
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
        server = await asyncio.start_unix_server(serve, path=path)
        self.servers.append(server)
        return path

    def request(self):
        return SimpleNamespace(rid='r', input_ids=[1, 2], pic_scatter_single_seg=True,
            pic_scatter_meta=dict(scatter_room=9, seg_index=1, combine_instance_id=8),
            pic_load_meta=None)

    async def test_single_peer_ipc_skips_fanout_and_preserves_cancellation(self):
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30), rid_to_state={})
        client = self.module.PicHitIngress(manager, [await self.rank(0, 7)], key_fn=lambda *_: b'k' * 16)
        try:
            with patch.object(asyncio, 'gather', side_effect=AssertionError('unexpected fan-out')):
                self.assertTrue(await client.send_handle(SimpleNamespace(room=9, seg_index=1)))
                self.assertTrue(await client.try_submit(self.request()))
                with patch.object(client.connections[0], 'call', side_effect=[ConnectionError(), b'']) as call:
                    self.assertFalse(await client.try_submit(self.request()))
                    self.assertEqual([args[0][0] for args in call.await_args_list], [2, 6])
                async def pending(*args):
                    await asyncio.Future()
                with patch.object(client.connections[0], 'call', pending):
                    task = asyncio.create_task(client.try_submit(self.request()))
                    await asyncio.sleep(0)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
        finally:
            await client.close()

    async def test_concurrent_readiness_shares_decline_until_ack(self):
        client = self.module.PicHitIngress(None, [await self.rank(0, 0)])
        try:
            await client._ready()
            entered, release = asyncio.Event(), asyncio.Event()
            async def delayed(op, payload):
                entered.set()
                await release.wait()
                return b''
            with patch.object(client.connections[0], 'call', side_effect=delayed) as call:
                owner = asyncio.create_task(client._decline(self.request().pic_scatter_meta))
                await entered.wait()
                waiter = asyncio.create_task(client._ready())
                cancelled = asyncio.create_task(client._ready())
                await asyncio.sleep(0)
                cancelled.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await cancelled
                self.assertFalse(waiter.done())
                self.assertTrue(client.pending_declines)
                release.set()
                await owner
                self.assertTrue(await waiter)
                call.assert_awaited_once_with(6, struct.pack('<QI', 9, 1))
                self.assertFalse(client.pending_declines)
        finally:
            await client.close()

    async def test_cancelled_decline_can_be_replayed(self):
        client = self.module.PicHitIngress(None, [await self.rank(0, 0)])
        try:
            await client._ready()
            entered = asyncio.Event()
            async def pending(op, payload):
                entered.set()
                await asyncio.Future()
            with patch.object(client.connections[0], 'call', pending):
                owner = asyncio.create_task(client._decline(self.request().pic_scatter_meta))
                await entered.wait()
                owner.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await owner
            self.assertTrue(client.pending_declines)
            self.assertTrue(await client._ready())
            self.assertFalse(client.pending_declines)
            self.assertEqual(self.records[-1], (0, 6, struct.pack('<QI', 9, 1)))
        finally:
            await client.close()

    async def test_partial_tp_hit_rolls_back_before_original_path(self):
        paths = [await self.rank(0, 7), await self.rank(1, 0)]
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30), rid_to_state={})
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        try:
            self.assertFalse(await client.try_submit(self.request()))
            self.assertEqual([op for rank, op, _ in self.records if rank == 0], [1, 2, 4, 6])
            self.assertFalse(any(op == 3 for _, op, _ in self.records))
        finally:
            await client.close()

    async def test_all_tp_pins_commit_without_scheduler(self):
        paths = [await self.rank(0, 7), await self.rank(1, 8)]
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30),
            rid_to_state={'r': SimpleNamespace(dispatched=False)})
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        try:
            self.assertTrue(await client.try_submit(self.request()))
            first_commit = next(i for i, item in enumerate(self.records) if item[1] == 3)
            self.assertEqual(sum(op == 2 for _, op, _ in self.records[:first_commit]), 2)
            self.assertTrue(manager.rid_to_state['r'].dispatched)
        finally:
            await client.close()

    async def test_handle_is_stashed_before_source_and_rank_filtered(self):
        paths = [await self.rank(0, 7), await self.rank(1, 8)]
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30), rid_to_state={})
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        handle = SimpleNamespace(room=9, seg_index=1, home_tp_rank=1, dst_gpu_id=1)
        try:
            await client.send_handle(handle)
            handles = [(rank, body) for rank, op, body in self.records if op == 5]
            self.assertEqual([rank for rank, _ in handles], [1])
            self.assertEqual(struct.unpack_from('<QIii', handles[0][1]), (9, 1, 1, 1))
        finally:
            await client.close()

    async def test_miss_declines_all_rank_handle_ownership(self):
        paths = [await self.rank(0, 7), await self.rank(1, 0)]
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30), rid_to_state={})
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        try:
            self.assertFalse(await client.try_submit(self.request()))
            self.assertEqual({rank for rank, op, _ in self.records if op == 6}, {0, 1})
        finally:
            await client.close()

    async def test_local_hit_enters_same_prepare_commit_protocol(self):
        paths = [await self.rank(0, 7)]
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30), rid_to_state={})
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        request = self.request()
        request.pic_scatter_meta['is_local'] = True
        try:
            self.assertTrue(await client.try_submit(request))
            body = next(body for _, op, body in self.records if op == 2)
            self.assertEqual(body[-1], 1)
        finally:
            await client.close()

    async def test_fallback_handle_returns_to_original_scheduler_transport(self):
        paths = [await self.rank(0, 7)]
        delivered = []
        async def dispatch(handle):
            delivered.append(handle)
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30),
            rid_to_state={}, _async_dispatch_to_scheduler=dispatch)
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        original = SimpleNamespace(room=9, seg_index=1, home_tp_rank=0, dst_gpu_id=3,
            dst_kv_ptrs=[4, 5], segment_cache_key='ab', notif_kv='KV')
        body = self.module.encode_handle(original)
        try:
            with patch.dict('sys.modules', {'sglang.srt.managers.io_struct': SimpleNamespace(PicScatterHandleReq=SimpleNamespace)}):
                client._event(0, struct.pack('<QBI', 0, 4, len(body)) + body)
                await asyncio.sleep(0)
            self.assertEqual(len(delivered), 1)
            self.assertEqual(delivered[0].dst_kv_ptrs, [4, 5])
            self.assertEqual(delivered[0].home_tp_rank, 0)
            self.assertEqual(delivered[0].notif_kv, 'KV')
        finally:
            await client.close()

    async def test_terminal_events_emit_done_once_and_release_request_state(self):
        paths = [await self.rank(0, 7), await self.rank(1, 8)]
        outputs = []
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30),
            rid_to_state={'r': SimpleNamespace(dispatched=False)}, _pic_out_cb=outputs.append)
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        request = self.request()
        request.pic_load_meta = {'reservation_id': 4}
        try:
            self.assertTrue(await client.try_submit(request))
            with patch.dict('sys.modules', {'nebula.integrations.sglang.serving.messages':
                    SimpleNamespace(PicLoadEventOut=SimpleNamespace, PicScatterEnvelopeOut=SimpleNamespace)}):
                for rank, lease in ((0, 7), (1, 8), (1, 8)):
                    client._event(rank, struct.pack('<QBI', lease, 1, 0))
                self.assertEqual([value.pic_load_meta for value in outputs], [request.pic_load_meta])
                self.assertIn('r', manager.rid_to_state)
                client._event(0, struct.pack('<QBI', 7, 2, 0))
                self.assertIn('r', manager.rid_to_state)
                client._event(1, struct.pack('<QBI', 8, 2, 0))
                self.assertNotIn('r', manager.rid_to_state)
                self.assertEqual(client.leases, {})
                self.assertEqual(len(outputs), 1)
        finally:
            await client.close()

    async def test_unknown_lease_and_truncated_handle_cannot_release_state(self):
        manager = SimpleNamespace(rid_to_state={'r': object()})
        client = self.module.PicHitIngress(manager, [])
        client._event(0, struct.pack('<QBI', 999, 2, 0))
        self.assertIn('r', manager.rid_to_state)
        with self.assertRaises(ValueError):
            self.module.decode_handle(b'bad')

    async def test_tokenizer_handoff_uses_hit_owner_and_preserves_miss(self):
        path = _SOURCE.with_name('tokenizer_manager.py')
        spec = importlib.util.spec_from_file_location('pic_tokenizer', path)
        tokenizer = importlib.util.module_from_spec(spec)
        with patch.dict('sys.modules', {
            'nebula.integrations.sglang.serving.segments': SimpleNamespace(resolve_segment_roles=None, split_and_tokenize=None),
            'nebula.integrations.sglang.serving.messages': SimpleNamespace(PicControlBatchOut=object,
                PicLoadEventOut=object, PicResidencyDeltaOut=object, PicScatterEnvelopeOut=object)}):
            spec.loader.exec_module(tokenizer)
        sent = []
        async def original(request):
            sent.append(request)
        async def hit(request):
            return request.rid == 'hit'
        manager = SimpleNamespace(_send_one_request=original,
            _pic_hit_ingress=SimpleNamespace(try_submit=hit))
        admission = tokenizer.PicIPCHandoff(True)
        await admission.send(manager, SimpleNamespace(rid='hit'))
        self.assertTrue(admission.admitted)
        self.assertEqual(sent, [])
        miss = SimpleNamespace(rid='miss')
        await tokenizer.PicIPCHandoff(True).send(manager, miss)
        self.assertEqual(sent, [miss])

    async def test_tokenizer_key_matches_scheduler_recipe_and_original_roles(self):
        root = _SOURCE.parents[1]
        def source_module(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        algorithm = SimpleNamespace(settings=SimpleNamespace(position_correction=True, needs_transition_state=True),
            cold_recompute_prefix_tokens=lambda length: 3)
        args = SimpleNamespace(pic_enable=True)
        fake_args = SimpleNamespace(is_pic_enabled=lambda args: args.pic_enable,
            resolve_algorithm=lambda args: algorithm)
        modules = {'torch': SimpleNamespace(Tensor=type('Tensor', (), {})),
            'numpy': SimpleNamespace(), 'nebula.integrations.sglang.server_args': fake_args}
        with patch.dict('sys.modules', modules):
            segments = source_module('pic_segments', root / 'serving/segments.py')
            modules['nebula.integrations.sglang.serving.segments'] = segments
            with patch.dict('sys.modules', modules):
                keys = source_module('pic_keys', root / 'cache/prefix_keys.py')
                requests = source_module('pic_requests', root / 'serving/request.py')
            modules.update({'nebula.integrations.sglang.cache.prefix_keys': keys,
                'nebula.integrations.sglang.serving.request': requests})
            with patch.dict('sys.modules', modules):
                tree = ast.parse((root / 'cache/picache.py').read_text())
                cache_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'PICache')
                method = next(node for node in cache_class.body if isinstance(node, ast.FunctionDef) and node.name == 'segment_key')
                namespace = {'segment_cache_key': keys.segment_cache_key}
                exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<existing PICache.segment_key>', 'exec'), namespace)
                for role in ('chunk', 'system'):
                    for has_state in (False, True):
                        for explicit in (False, True):
                            request = self.request()
                            request.pic_segments = [(0, 2)] if explicit else None
                            request.pic_segment_cacheable = [True] if explicit else None
                            request.pic_segment_roles = None
                            request.pic_scatter_meta['segment_role'] = role
                            view = SimpleNamespace(origin_input_ids=request.input_ids)
                            requests.attach_request(view, request, args)
                            cache = SimpleNamespace(algorithm=algorithm, mamba_pool=object() if has_state else None,
                                dummy_token_ids=(9, 10))
                            expected = namespace['segment_key'](cache, view, (0, 2))
                            recipe = dict(dummy_ids=[9, 10], has_state=has_state,
                                position_correction=True, recurrent_transition=True)
                            self.assertEqual(self.module.request_key(request, recipe, args), expected)

    async def test_feature_override_keeps_original_path_and_releases_early_handles(self):
        paths = [await self.rank(0, 7)]
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30), rid_to_state={})
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        request = self.request()
        request.positional_embed_overrides = object()
        try:
            self.assertFalse(await client.try_submit(request))
            self.assertEqual([op for _, op, _ in self.records], [1, 6])
        finally:
            await client.close()

    async def test_cancelled_rpc_waits_for_hit_admission_ownership(self):
        path = _SOURCE.with_name('tokenizer_manager.py')
        spec = importlib.util.spec_from_file_location('cancel_tokenizer', path)
        tokenizer = importlib.util.module_from_spec(spec)
        with patch.dict('sys.modules', {
            'nebula.integrations.sglang.serving.segments': SimpleNamespace(resolve_segment_roles=None, split_and_tokenize=None),
            'nebula.integrations.sglang.serving.messages': SimpleNamespace(PicControlBatchOut=object,
                PicLoadEventOut=object, PicResidencyDeltaOut=object, PicScatterEnvelopeOut=object)}):
            spec.loader.exec_module(tokenizer)
        started, release = asyncio.Event(), asyncio.Event()
        original = []
        async def hit(request):
            started.set()
            await release.wait()
            return True
        async def send(request):
            original.append(request)
        manager = SimpleNamespace(_send_one_request=send, _pic_hit_ingress=SimpleNamespace(try_submit=hit))
        admission = tokenizer.PicIPCHandoff(True)
        task = asyncio.create_task(admission.send(manager, self.request()))
        await started.wait()
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        task.cancel()
        release.set()
        await task
        self.assertTrue(admission.admitted)
        self.assertEqual(original, [])

    async def test_explicit_abort_cancels_every_owned_rank_lease(self):
        paths = [await self.rank(0, 7), await self.rank(1, 8)]
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30), rid_to_state={})
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        try:
            self.assertTrue(await client.try_submit(self.request()))
            await client.abort('r')
            self.assertEqual({(rank, struct.unpack('<Q', body)[0])
                for rank, op, body in self.records if op == 7}, {(0, 7), (1, 8)})
            self.assertIn('r', client.requests)
        finally:
            await client.close()

    async def test_abort_during_prepare_is_preserved_after_native_commit(self):
        paths = [await self.rank(0, 7)]
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30),
            rid_to_state={'r': SimpleNamespace(dispatched=False, abort_sent=True)})
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        try:
            self.assertTrue(await client.try_submit(self.request()))
            self.assertEqual([op for _, op, _ in self.records], [1, 2, 3, 7])
        finally:
            await client.close()

    async def test_commit_disconnect_replays_terminal_and_acknowledges_journal(self):
        path = f'{self.tmp.name}/recovery.sock'
        disconnected = False
        async def serve(reader, writer):
            nonlocal disconnected
            self.writers.append(writer)
            try:
                while True:
                    size, = struct.unpack('<I', await reader.readexactly(4))
                    frame = await reader.readexactly(size)
                    opcode, seq = struct.unpack_from('<BQ', frame)
                    self.records.append((0, opcode, frame[9:]))
                    if opcode == 1:
                        body = json.dumps(dict(ready=True, dummy_ids=[], has_state=False,
                            position_correction=True, recurrent_transition=False)).encode()
                    elif opcode == 2:
                        body = struct.pack('<Q', 7)
                    elif opcode == 3 and not disconnected:
                        disconnected = True
                        writer.close()
                        return
                    elif opcode == 8:
                        for stage in (1, 2):
                            event = struct.pack('<BQ', 0x40, 0) + struct.pack('<QBI', 7, stage, 0)
                            writer.write(struct.pack('<I', len(event)) + event)
                        body = b'\x01'
                    elif opcode == 3:
                        body = b'\x01'
                    else:
                        body = b''
                    reply = struct.pack('<BQ', opcode | 0x80, seq) + body
                    writer.write(struct.pack('<I', len(reply)) + reply)
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
        self.servers.append(await asyncio.start_unix_server(serve, path=path))
        outputs = []
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=2),
            rid_to_state={'r': SimpleNamespace(dispatched=False)}, _pic_out_cb=outputs.append)
        client = self.module.PicHitIngress(manager, [path], key_fn=lambda req, recipe: b'k' * 16)
        request = self.request()
        request.pic_load_meta = {'reservation_id': 4}
        try:
            with patch.dict('sys.modules', {'nebula.integrations.sglang.serving.messages':
                    SimpleNamespace(PicLoadEventOut=SimpleNamespace, PicScatterEnvelopeOut=SimpleNamespace)}):
                self.assertTrue(await client.try_submit(request))
                async def finished():
                    while manager.rid_to_state or not any(op == 9 for _, op, _ in self.records):
                        await asyncio.sleep(0.01)
                await asyncio.wait_for(finished(), 2)
                self.assertEqual(len(outputs), 1)
                self.assertEqual(sum(op == 2 for _, op, _ in self.records), 1)
                self.assertTrue(any(op == 8 for _, op, _ in self.records))
        finally:
            await client.close()

    async def test_cancel_disconnect_resumes_cancel_without_recommitting(self):
        path = f'{self.tmp.name}/cancel-recovery.sock'
        disconnected = False
        async def serve(reader, writer):
            nonlocal disconnected
            self.writers.append(writer)
            try:
                while True:
                    size, = struct.unpack('<I', await reader.readexactly(4))
                    frame = await reader.readexactly(size)
                    opcode, seq = struct.unpack_from('<BQ', frame)
                    self.records.append((0, opcode, frame[9:]))
                    if opcode == 1:
                        body = json.dumps(dict(ready=True)).encode()
                    elif opcode == 2:
                        body = struct.pack('<Q', 7)
                    elif opcode in (3, 8):
                        body = b'\x01'
                    elif opcode == 7 and not disconnected:
                        disconnected = True
                        writer.close()
                        return
                    else:
                        body = b''
                    reply = struct.pack('<BQ', opcode | 0x80, seq) + body
                    writer.write(struct.pack('<I', len(reply)) + reply)
                    if opcode == 7:
                        event = struct.pack('<BQ', 0x40, 0) + struct.pack('<QBI', 7, 2, 0)
                        writer.write(struct.pack('<I', len(event)) + event)
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
        self.servers.append(await asyncio.start_unix_server(serve, path=path))
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=2),
            rid_to_state={'r': SimpleNamespace(dispatched=False)})
        client = self.module.PicHitIngress(manager, [path], key_fn=lambda req, recipe: b'k' * 16)
        try:
            self.assertTrue(await client.try_submit(self.request()))
            await client.abort('r')
            async def finished():
                while manager.rid_to_state:
                    await asyncio.sleep(0.01)
            await asyncio.wait_for(finished(), 2)
            self.assertEqual(sum(op == 3 for _, op, _ in self.records), 1)
            self.assertEqual(sum(op == 7 for _, op, _ in self.records), 2)
            self.assertTrue(any(op == 8 for _, op, _ in self.records))
        finally:
            await client.close()

    async def test_readiness_failure_declines_early_handle_and_replays_failed_rank(self):
        paths = [await self.rank(0, 7), await self.rank(1, 8)]
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=2), rid_to_state={})
        client = self.module.PicHitIngress(manager, paths, key_fn=lambda req, recipe: b'k' * 16)
        try:
            await client.send_handle(SimpleNamespace(room=9, seg_index=1, home_tp_rank=0))
            self.servers[1].close()
            reader = client.connections[1].reader_task
            client.connections[1].writer.transport.abort()
            await reader
            self.assertFalse(await client.try_submit(self.request()))
            self.assertTrue(any(rank == 0 and op == 6 for rank, op, _ in self.records))
            await self.rank(1, 8)
            await client._ready()
            self.assertTrue(any(rank == 1 and op == 6 for rank, op, _ in self.records))
        finally:
            await client.close()

    async def test_handle_ack_loss_resends_native_without_old_path(self):
        path = f'{self.tmp.name}/handle-retry.sock'
        disconnected = False
        async def serve(reader, writer):
            nonlocal disconnected
            self.writers.append(writer)
            try:
                while True:
                    size, = struct.unpack('<I', await reader.readexactly(4))
                    frame = await reader.readexactly(size)
                    opcode, seq = struct.unpack_from('<BQ', frame)
                    self.records.append((0, opcode, frame[9:]))
                    if opcode == 5 and not disconnected:
                        disconnected = True
                        writer.close()
                        return
                    body = json.dumps(dict(ready=True)).encode() if opcode == 1 else b''
                    reply = struct.pack('<BQ', opcode | 0x80, seq) + body
                    writer.write(struct.pack('<I', len(reply)) + reply)
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
        self.servers.append(await asyncio.start_unix_server(serve, path=path))
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=2), rid_to_state={})
        client = self.module.PicHitIngress(manager, [path])
        try:
            self.assertTrue(await client.send_handle(SimpleNamespace(room=9, seg_index=1, home_tp_rank=0)))
            handles = [payload for _, op, payload in self.records if op == 5]
            self.assertEqual(len(handles), 2)
            self.assertEqual(handles[0], handles[1])
        finally:
            await client.close()

    async def test_stage3_terminal_includes_combine_instance_id_and_bypasses_native_send(self):
        worker_path = Path(__file__).resolve().parents[3] / 'python/nebula/integrations/dynamo/worker.py'
        tree = ast.parse(worker_path.read_text())
        node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == '_pic_handle_request')
        ns = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(worker_path), 'exec'), ns)
        validate = ns['_pic_handle_request']

        path = await self.rank(0, 7)
        outputs = []
        manager = SimpleNamespace(server_args=SimpleNamespace(pic_scatter_timeout_s=30),
            rid_to_state={'r': SimpleNamespace(dispatched=False)}, _pic_out_cb=outputs.append)
        client = self.module.PicHitIngress(manager, [path], key_fn=lambda req, recipe: b'k' * 16)
        try:
            self.assertTrue(await client.try_submit(self.request()))
            with patch.dict('sys.modules', {'nebula.integrations.sglang.serving.messages':
                    SimpleNamespace(PicLoadEventOut=SimpleNamespace, PicScatterEnvelopeOut=SimpleNamespace)}):
                err = b'dma failed'
                client._event(0, struct.pack('<QBI', 7, 3, len(err)) + err)
            if client.forward_tasks:
                await asyncio.gather(*list(client.forward_tasks))
            self.assertEqual(len(outputs), 1)
            self.assertEqual(outputs[0].target_instance_id, 8)
            self.assertEqual(outputs[0].handles, [dict(room=9, seg_index=1,
                combine_instance_id=8, home_tp_rank=0, terminal_error='dma failed')])
            validated = validate(lambda **kw: SimpleNamespace(dst_gpu_id=0, **kw), outputs[0].handles[0])
            self.assertEqual(validated.combine_instance_id, 8)
            before_ops = len(self.records)
            self.assertFalse(await client.send_handle(validated))
            self.assertEqual(len(self.records), before_ops)
        finally:
            await client.close()


if __name__ == '__main__':
    unittest.main()
