# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nebula worker control, residency events, and peer transport integration."""

import asyncio
import base64
import dataclasses
import json
import logging
import os
import secrets
import threading
from ipaddress import ip_address
from typing import Any, Dict, Tuple

from dynamo._core import EventPublisher
from dynamo.runtime import DistributedRuntime
from nebula.integrations.sglang.serving.messages import (
    PEER_GUARD_BYTES,
    MAX_PEER_GUARDS,
    PicControlBatchOut,
    PicLoadEventOut,
    PicResidencyDeltaOut,
    PicScatterEnvelopeOut,
)
from nebula.integrations.sglang.serving.messages import pic_request_values
from nebula.integrations.sglang.serving.tokenizer_manager import dispatch_generate

logger = logging.getLogger(__name__)

_PIC_BRIDGE_ACK_TIMEOUT_S = 2.0
_PIC_BRIDGE_RETRY_DELAY_S = 0.05
_PIC_ORIGIN_GC_INTERVAL_S = 1.0


def _prefill_addresses(cards, active, model, source):
    """Use only live, same-model prefill cards from the local namespace."""
    for worker, payload in cards.items():
        try:
            card = json.loads(payload)
            if (int(worker) not in active or card["worker_type"] != "prefill"
                    or card["display_name"] != model or (card.get("source_path") or model) != source):
                continue
            endpoint = card["runtime_config"]["disaggregated_endpoint"]
            port = endpoint["bootstrap_port"]
            ip = ip_address(endpoint["bootstrap_host"].strip("[]"))
            if ip.is_unspecified or ip.is_multicast or type(port) is not int or not 0 < port < 65536:
                continue
            yield f"[{ip}]:{port}" if ip.version == 6 else f"{ip}:{port}"
        except (AttributeError, KeyError, TypeError, ValueError):
            continue


async def _connect_prefills(runtime, namespace, model, source, manager):
    from dynamo.llm import FpmEventSubscriber
    from sglang.srt.managers.io_struct import PicScatterHandleReq

    endpoint = runtime.endpoint(f"{namespace}.prefill.generate")
    peers = await endpoint.client()
    subscriber = FpmEventSubscriber(endpoint)
    try:
        subscriber.start_tracking()
        # One startup snapshot. Late joiners use the native on-demand path.
        for _ in range(40):
            await asyncio.sleep(0.25)
            addresses = set(_prefill_addresses(
                subscriber.get_model_cards(), set(peers.instance_ids()), model, source,
            ))
            if addresses:
                manager.auto_create_handle_loop()
                await manager._async_dispatch_to_scheduler(PicScatterHandleReq(
                    room=-2, seg_index=0, pd_bootstrap_addrs=sorted(addresses),
                ))
                return
    finally:
        subscriber.shutdown()


def _pic_scatter_route(namespace: str) -> str:
    return f"{namespace}.backend.pic_scatter_handle_{namespace}"


@dataclasses.dataclass
class _PicLoadWork:
    state: str
    payload: Any = None
    startup: Any = None
    home_takeover_owner: Any = None


def _pic_handle_request(request_type, payload):
    """Construct one normal or lightweight terminal PIC handle request."""
    if not isinstance(payload, dict):
        raise TypeError("each PIC scatter envelope item must be an object")
    terminal_error = payload.get("terminal_error")
    if terminal_error is None:
        if payload.get("skip_transfer") is not True:
            required_dma_fields = (
                "dst_gpu_id",
                "dst_kv_ptrs",
                "dst_kv_item_len",
                "dst_state_data_ptrs",
                "dst_state_item_lens",
                "dst_state_dim_per_tensor",
                "dst_kv_indices",
                "dst_state_indices",
                "agent_meta_b64",
                "notif_kv",
                "notif_mamba",
            )
            missing = [key for key in required_dma_fields if key not in payload]
            if missing:
                raise ValueError(f"missing PIC DMA handle fields: {', '.join(missing)}")
    elif not isinstance(terminal_error, str) or not terminal_error:
        raise ValueError("invalid PIC terminal error")
    request = request_type(**payload)

    for key in ("room", "seg_index", "combine_instance_id", "dst_gpu_id"):
        value = getattr(request, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid PIC handle {key}")
    return request


class PicWorkerMixin:
    """Use the worker's engine, config and endpoint without a second execution path."""

    _pic_prefill_endpoints = False

    def _init_pic_worker(self) -> None:
        # PIC C2/C3 wiring, assigned in _register_pic_scatter_routes (peer client
        # is built lazily once the event loop is running).
        self._pic_peer_client = None
        self._pic_pub = None
        self._own_instance_id = None
        # Strong refs to fire-and-forget PIC bridge tasks: asyncio only holds a
        # weak ref to a bare ensure_future task, so without this set the GC can
        # collect one mid-flight. The done-callback also surfaces otherwise-
        # swallowed exceptions.
        self._pic_bg_tasks: set = set()
        self._pic_origin_gc_task = None
        self._pic_load_lock = threading.Lock()
        self._pic_load_work: Dict[Tuple[int, int, int], _PicLoadWork] = {}
        self._pic_load_scopes: Dict[int, Tuple[int, int]] = {}
        self._pic_load_origins_observed: set[int] = set()

    def _cleanup_pic_worker(self) -> None:
        self._pic_start_peers = self._pic_peer_setup = None
        if getattr(self, "_pic_bootstrap_task", None) is not None:
            self._pic_bootstrap_task.cancel()
        if self._pic_origin_gc_task is not None:
            self._pic_origin_gc_task.cancel()

    def extension_tasks(self, runtime: DistributedRuntime):
        """Native worker gather owns these endpoints, including errors and shutdown."""
        args = self.config.dynamo_args
        endpoints = [
            (
                runtime.endpoint(_pic_scatter_route(args.namespace)),
                self.pic_scatter_handle,
            )
        ]
        if self._pic_prefill_endpoints:
            endpoints.append(
                (
                    runtime.endpoint(
                        f"{args.namespace}.{args.component}.pic_resident_segments"
                    ),
                    self.pic_resident_segments,
                )
            )
        tasks = []
        if self._pic_prefill_endpoints and getattr(self.config.server_args, "pic_algorithm", None):
            # Dynamo warms up the engine before serving. Match SGLang's HTTP
            # lifecycle so later collections need not rescan static model objects.
            tasks.append(self.engine.tokenizer_manager.freeze_gc())
        tasks.extend(
            endpoint.serve_endpoint(callback, graceful_shutdown=True)
            for endpoint, callback in endpoints
        )
        return tasks

    async def _pic_native_generate(self, request, *, dispatch_only):
        """Use native Generate validation with the same PIC scheduler handoff."""
        stream = await dispatch_generate(
            self.engine.tokenizer_manager, request, dispatch_only=dispatch_only,
        )
        if stream is None:
            return None

        async def results():
            async for response in stream:
                yield {"token_ids": [], "engine_data": {"sglang_response": response}}

        return results()

    @staticmethod
    def _pic_load_uint(payload, field, minimum=0):
        value = payload.get(field)
        if type(value) is not int or not minimum <= value < 2**64:
            raise ValueError(f"invalid PIC load {field}")
        return value

    def _pic_load_key(self, meta):
        if not isinstance(meta, dict):
            raise ValueError("PIC load metadata must be an object")
        router_id = self._pic_load_uint(meta, "router_connection_id")
        generation = self._pic_load_uint(meta, "generation")
        reservation_id = self._pic_load_uint(meta, "reservation_id", minimum=1)
        frontier = self._pic_load_uint(meta, "closed_frontier")
        return (router_id, generation, reservation_id), frontier

    def _pic_load_observe_scope_locked(self, router_id, generation, frontier):
        scope = self._pic_load_scopes.get(router_id)
        if scope is not None and generation < scope[0]:
            return False
        if scope is None or generation > scope[0]:
            # A newer Router ledger incarnation fences every old-generation key.
            for key in [key for key in self._pic_load_work if key[0] == router_id]:
                del self._pic_load_work[key]
            self._pic_load_scopes[router_id] = (generation, frontier)
            return True
        if frontier <= scope[1]:
            return True
        self._pic_load_scopes[router_id] = (generation, frontier)

        # ponytail: one lock plus an O(n) tombstone scan; shard only if measured.
        for key, work in list(self._pic_load_work.items()):
            if (work.state == "REGISTERING" and work.startup is None
                    and work.home_takeover_owner is not None
                    and work.home_takeover_owner.state in ("COMPLETED", "FENCED")):
                work.state = "FENCED"
            if (
                key[0] == router_id
                and key[1] == generation
                and key[2] <= frontier
                and work.state in ("COMPLETED", "FENCED")
            ):
                del self._pic_load_work[key]
        return True

    def _pic_load_register(self, meta, candidate_future=None, *, home_takeover_owner=None):
        key, frontier = self._pic_load_key(meta)
        router_id, generation, reservation_id = key
        with self._pic_load_lock:
            if home_takeover_owner is not None:
                owner_key = next((k for k, work in self._pic_load_work.items()
                                  if work is home_takeover_owner), None)
                if (owner_key is None or owner_key[:2] != key[:2] or owner_key == key
                        or home_takeover_owner.state not in ("REGISTERING", "OWNED")):
                    return key, _PicLoadWork(state="FENCED")
            if not self._pic_load_observe_scope_locked(router_id, generation, frontier):
                return key, _PicLoadWork(state="FENCED")
            if reservation_id <= self._pic_load_scopes[router_id][1]:
                return key, _PicLoadWork(state="FENCED")
            work = self._pic_load_work.get(key)
            if work is None:
                work = self._pic_load_work[key] = _PicLoadWork(
                    state="REGISTERING", startup=candidate_future,
                    home_takeover_owner=home_takeover_owner,
                )
            elif (work.state == "REGISTERING" and work.startup is None
                  and work.home_takeover_owner is not None):
                if work.home_takeover_owner.state in ("COMPLETED", "FENCED"):
                    work.state = "FENCED"
                elif candidate_future is not None:
                    # The real source claims its original reservation once and
                    # still submits early scatter independently of the combine.
                    work.startup = candidate_future
                    work.home_takeover_owner = None
            elif (
                work.state == "FENCED"
                and work.startup is not None
                and not work.startup.done()
            ):
                return key, _PicLoadWork(state="FENCED")
            return key, work

    def _pic_load_mark_owned(self, key):
        with self._pic_load_lock:
            scope = self._pic_load_scopes.get(key[0])
            work = self._pic_load_work.get(key)
            if scope is None or scope[0] != key[1] or work is None:
                return _PicLoadWork(state="FENCED")
            if work.state == "REGISTERING":
                work.state = "OWNED"
            return work

    def _pic_load_mark_fenced(self, key):
        with self._pic_load_lock:
            scope = self._pic_load_scopes.get(key[0])
            if scope is None or scope[0] != key[1]:
                return _PicLoadWork(state="FENCED")
            work = self._pic_load_work.get(key)
            if work is None:
                if key[2] <= scope[1]:
                    return _PicLoadWork(state="FENCED")
                work = self._pic_load_work[key] = _PicLoadWork(state="FENCED")
            elif work.state in ("REGISTERING", "OWNED"):
                work.state = "FENCED"
            if work.state in ("COMPLETED", "FENCED") and key[2] <= scope[1]:
                self._pic_load_work.pop(key, None)
            return work

    def _pic_load_complete(self, key, payload, *, home_takeover_source=False):
        with self._pic_load_lock:
            scope = self._pic_load_scopes.get(key[0])
            work = self._pic_load_work.get(key)
            if scope is None or scope[0] != key[1]:
                return _PicLoadWork(state="FENCED")
            if work is None:
                if not home_takeover_source or key[2] <= scope[1]:
                    return _PicLoadWork(state="FENCED")
                # Only a scheduler-certified transferred source may complete
                # before registration; existing scope/frontier fencing remains.
                work = self._pic_load_work[key] = _PicLoadWork(state="REGISTERING")
            if (work.state in ("REGISTERING", "OWNED")
                    or (home_takeover_source and work.state == "FENCED"
                        and work.home_takeover_owner is not None)):
                work.state = "COMPLETED"
                work.payload = payload
                work.home_takeover_owner = None
            if work.state in ("COMPLETED", "FENCED") and key[2] <= scope[1]:
                self._pic_load_work.pop(key, None)
            return work

    def _pic_load_apply_frontier(self, router_id, generation, frontier):
        with self._pic_load_lock:
            return self._pic_load_observe_scope_locked(router_id, generation, frontier)

    def _pic_load_fence_generation(self, router_id, generation):
        if generation == 2**64 - 1:
            self._pic_load_fence_origin(router_id)
            return
        with self._pic_load_lock:
            self._pic_load_observe_scope_locked(router_id, generation + 1, 0)

    def _pic_load_fence_origin(self, router_id):
        with self._pic_load_lock:
            for key in [key for key in self._pic_load_work if key[0] == router_id]:
                del self._pic_load_work[key]
            self._pic_load_scopes[router_id] = (2**64 - 1, 2**64 - 1)

    def _pic_load_origin_fenced(self, router_id):
        with self._pic_load_lock:
            return self._pic_load_scopes.get(router_id) == (2**64 - 1, 2**64 - 1)

    def _pic_load_observe_origin(self, router_id):
        with self._pic_load_lock:
            self._pic_load_origins_observed.add(router_id)

    def _pic_load_reconcile_origins(self, raw_router_ids):
        raw_router_ids = set(raw_router_ids)
        with self._pic_load_lock:
            removed = self._pic_load_origins_observed - raw_router_ids
            self._pic_load_origins_observed = raw_router_ids
        for router_id in removed:
            self._pic_load_fence_origin(router_id)

    def _pic_load_validate_ack(self, ack):
        if not isinstance(ack, dict) or ack.get("success") is not True:
            raise RuntimeError(f"invalid PIC load ACK: {ack!r}")
        status = ack.get("status")
        self._pic_load_uint(ack, "closed_frontier")
        if status not in ("applied", "duplicate", "stale_generation", "invalid"):
            raise RuntimeError(f"invalid PIC load ACK status: {status!r}")
        return status

    def _pic_load_apply_ack(self, key, ack):
        status = self._pic_load_validate_ack(ack)
        if status in ("applied", "duplicate"):
            frontier = ack["closed_frontier"]
            self._pic_load_apply_frontier(key[0], key[1], frontier)
        elif status == "stale_generation":
            self._pic_load_fence_generation(key[0], key[1])
        elif status == "invalid":
            with self._pic_load_lock:
                scope = self._pic_load_scopes.get(key[0])
                if scope is not None and scope[0] == key[1]:
                    work = self._pic_load_work.get(key)
                    if work is None:
                        if key[2] > scope[1]:
                            self._pic_load_work[key] = _PicLoadWork(state="FENCED")
                    else:
                        work.state = "FENCED"
                        work.payload = None
                    if key[2] <= scope[1]:
                        self._pic_load_work.pop(key, None)
            logger.error("invalid PIC compute DONE rejected for %s", key)
        return status

    def _pic_load_work_close(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("PIC WORK_CLOSE must be an object")
        if type(payload.get("version")) is not int or payload["version"] != 1:
            raise ValueError("invalid PIC load version")
        if payload.get("op") != "work_close":
            raise ValueError("invalid PIC load op")

        expected_model = getattr(
            self.config.server_args, "served_model_name", None
        ) or getattr(self.config.server_args, "model_path", None)
        if type(payload.get("model")) is not str or payload["model"] != expected_model:
            raise ValueError("invalid PIC load model")
        expected_namespace = self.config.dynamo_args.namespace
        if (
            type(payload.get("namespace")) is not str
            or payload["namespace"] != expected_namespace
        ):
            raise ValueError("invalid PIC load namespace")
        worker_id = self._pic_load_uint(payload, "worker_instance_id")
        if worker_id != self._own_instance_id:
            raise ValueError("invalid PIC load worker_instance_id")

        key, frontier = self._pic_load_key(payload)
        router_id, generation, _ = key
        with self._pic_load_lock:
            if not self._pic_load_observe_scope_locked(router_id, generation, frontier):
                return {"success": True, "status": "no_work_fenced"}
            work = self._pic_load_work.get(key)
            if work is None:
                if key[2] > self._pic_load_scopes[router_id][1]:
                    self._pic_load_work[key] = _PicLoadWork(state="FENCED")
                return {"success": True, "status": "no_work_fenced"}
            if (work.state == "REGISTERING" and work.startup is None
                    and work.home_takeover_owner is not None
                    and work.home_takeover_owner.state in ("COMPLETED", "FENCED")):
                work.state = "FENCED"
            if work.state in ("REGISTERING", "OWNED"):
                return {"success": True, "status": "running"}
            if work.state == "COMPLETED":
                return {
                    "success": True,
                    "status": "completed",
                    "completion": work.payload,
                }
            return {"success": True, "status": "no_work_fenced"}

    async def pic_scatter_handle(self, request, context=None):
        """PIC peer control: transfer handles, scatter admission and cache control.

        Scatter batches stream one ACK per item; other operations return one ACK.
        """
        if isinstance(request, dict) and request.get("op") == "peer_setup":
            setup = getattr(self, "_pic_peer_setup", None)
            yield {"success": setup is not None and await setup(request)}
            return
        if isinstance(request, dict) and request.get("op") == "scatter_batch":
            items = request.get("requests")
            if not self._pic_prefill_endpoints or not isinstance(items, list) or not items or any(
                not isinstance(item, dict)
                or not isinstance(item.get("extra_args"), dict)
                or item["extra_args"].get("pic_scatter_single_seg") is not True
                for item in items
            ):
                yield {"success": False, "error": "invalid scatter batch"}
                return

            async def admit(slot, item):
                try:
                    async for output in self.generate(item, context):
                        admitted = (output.get("disaggregated_params") or {}).get(
                            "pic_scatter_admitted"
                        )
                        return {"slot": slot, "admitted": admitted if type(admitted) is bool else None}
                except Exception:
                    logger.exception("scatter batch item admission failed")
                return {"slot": slot, "admitted": None}

            tasks = [asyncio.create_task(admit(slot, item)) for slot, item in enumerate(items)]
            try:
                for task in asyncio.as_completed(tasks):
                    yield await task
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            return

        if isinstance(request, dict) and request.get("op") == "cache_partition":
            from sglang.srt.managers.io_struct import SetInternalStateReq

            try:
                model = (
                    self.config.server_args.served_model_name
                    or self.config.server_args.model_path
                )
                if (
                    request.get("model") != model
                    or request.get("namespace") != self.config.dynamo_args.namespace
                ):
                    raise ValueError("cache partition scope mismatch")
                result = await self.engine.tokenizer_manager.set_internal_state(
                    SetInternalStateReq(
                        server_args={
                            "pic_cache_partition": {
                                "p": request["p"],
                                "version": request["version"],
                            }
                        }
                    )
                )
                yield {"success": bool(result) and all(result)}
            except Exception as e:
                logger.warning("cache partition rejected: %s", e)
                yield {"success": False, "error": str(e)}
            return

        if isinstance(request, dict) and request.get("op") == "work_close":
            try:
                yield self._pic_load_work_close(request)
            except Exception as e:
                logger.warning("pic WORK_CLOSE rejected: %s", e)
                yield {"success": False, "error": str(e)}
            return

        from sglang.srt.managers.io_struct import PicScatterHandleReq

        items = request if isinstance(request, list) else [request]
        try:
            if not items:
                raise ValueError("empty PIC scatter envelope")
            objects = [_pic_handle_request(PicScatterHandleReq, item) for item in items]
        except Exception as e:
            logger.warning("pic_scatter_handle rejected invalid envelope: %s", e)
            yield {"success": False, "error": str(e)}
            return

        try:
            if len(objects) == 1:
                results = [await self.engine.tokenizer_manager.pic_scatter_handle(objects[0])]
            else:
                results = await asyncio.gather(
                    *(self.engine.tokenizer_manager.pic_scatter_handle(obj) for obj in objects)
                )
            for result in results:
                if result is not None and getattr(result, "ok", True) is not True:
                    raise RuntimeError(getattr(result, "error", "PIC handoff failed"))
        except Exception as e:
            logger.warning("pic_scatter_handle handoff failed: %s", e)
            yield {"success": False, "error": str(e)}
            return
        yield {"success": True}

    async def pic_resident_segments(self, request, context=None):
        """PIC bootstrap: report this worker's currently-resident seg_token_hash
        set (the router-directory keys) so the frontend can seed its residency
        directory ONCE at subscribe/reconnect, closing the pure-event
        cold-start deficit.

        Control-plane READ only: reuses the existing
        ``tokenizer_manager.get_internal_state()`` accessor (same call the
        standalone http_server /pic_scatter/cached_segments poll uses); touches
        no data-plane / kernel / NIXL state. Unions ``text_hashes`` across DP
        ranks (mirrors http_server._merge_pic_cache_residency).
        """
        hashes: set[int] = set()
        tiers: dict[int, str] = {}
        hit_progress = []
        try:
            states = await self.engine.tokenizer_manager.get_internal_state()
            for state in states:
                if "pic_hit_progress" in state:
                    hit_progress.append(state["pic_hit_progress"])
                residency = state.get("pic_cache_residency", {})
                hashes.update(int(h) for h in residency.get("text_hashes", []))
                # device wins any cross-DP-rank collision (mirrors _entry_tier /
                # resident_seg_tiers device-dominates-host). Missing key = pre-tier
                # engine -> tiers stays empty -> Rust bootstrap defaults all Device.
                for h, t in residency.get("tiers", {}).items():
                    hi = int(h)
                    if tiers.get(hi) != "device":
                        tiers[hi] = t
        except Exception as e:
            logger.warning("pic_resident_segments failed: %s", e)
        # The read itself never carries peer registrations.
        start = getattr(self, "_pic_start_peers", None)
        if start is not None:
            start()
        # json.dumps coerces int keys to strings, matching the Rust hash.to_string() lookup.
        yield {"hashes": sorted(hashes), "tiers": tiers, "hit_progress": hit_progress}

    def _register_pic_scatter_routes(self, runtime: DistributedRuntime) -> None:
        """PIC C2/C3: wire the scheduler out-callback (envelope -> peer RPC,
        residency delta -> pic-residency bus).

        The inbound peer route (pic_scatter_handle) is serve_endpoint-registered
        by init_llm so the sender's Client.direct() reaches it through discovery.
        """
        if self.engine is None or not callable(
            getattr(self.engine.tokenizer_manager, "register_pic_out_callback", None)
        ):
            return  # PIC is optional for native SGLang engines.
        ns = self.config.dynamo_args.namespace
        route_name = _pic_scatter_route(ns)

        async def _peer_client():
            if self._pic_peer_client is None:
                self._pic_peer_client = await runtime.endpoint(route_name).client()
            return self._pic_peer_client

        def _spawn_pic_bg(coro):
            # Track the task (strong ref) and log any exception it raises,
            # instead of letting a bare ensure_future GC or swallow it.
            task = asyncio.ensure_future(coro)
            self._pic_bg_tasks.add(task)
            task.add_done_callback(self._pic_bg_tasks.discard)

            def _log_exc(t):
                if not t.cancelled() and t.exception() is not None:
                    logger.warning("pic bridge task failed: %r", t.exception())

            task.add_done_callback(_log_exc)
            return task

        async def _consume_ack(stream):
            ack = None
            count = 0
            async for item in stream:
                count += 1
                ack = item.data() if hasattr(item, "data") else item
            if (
                count != 1
                or not isinstance(ack, dict)
                or ack.get("success") is not True
            ):
                raise RuntimeError(f"invalid PIC bridge ACK: {ack!r}")
            return ack

        async def _consume_load_acks(stream, keys):
            acks = []
            async for item in stream:
                acks.append(item.data() if hasattr(item, "data") else item)
            if len(acks) != len(keys):
                raise RuntimeError(
                    f"invalid PIC load ACK count: {len(acks)} != {len(keys)}"
                )
            for ack in acks:
                self._pic_load_validate_ack(ack)
            return acks

        async def _send_compute_done(keys, payload):
            router_id = keys[0][0]
            attempt = 0
            while True:
                if self._pic_load_origin_fenced(router_id):
                    return
                try:
                    client = await _peer_client()
                    self._pic_load_reconcile_origins(client.instance_ids())
                    if self._pic_load_origin_fenced(router_id):
                        return
                    stream = await asyncio.wait_for(
                        client.direct(payload, router_id),
                        timeout=_PIC_BRIDGE_ACK_TIMEOUT_S,
                    )
                    acks = await asyncio.wait_for(
                        _consume_load_acks(stream, keys),
                        timeout=_PIC_BRIDGE_ACK_TIMEOUT_S,
                    )
                    self._pic_load_observe_origin(router_id)
                    for key, ack in zip(keys, acks):
                        self._pic_load_apply_ack(key, ack)
                    return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    attempt += 1
                    await asyncio.sleep(
                        min(
                            _PIC_BRIDGE_RETRY_DELAY_S * (2 ** min(attempt - 1, 6)),
                            5.0,
                        )
                    )

        async def _terminalize_local(handles, error, may_have_been_delivered):
            from sglang.srt.managers.io_struct import PicScatterHandleReq

            # This worker is the combine home for normal handle envelopes. If a
            # peer never accepted them, release its exact gates locally instead
            # of leaving the combine parked. Once direct() was attempted, a
            # lost ACK cannot distinguish rejection from an active remote DMA;
            # only skip_transfer remains safe to terminalize locally.
            for handle in handles:
                if (
                    not isinstance(handle, dict)
                    or handle.get("terminal_error") is not None
                ):
                    continue
                if may_have_been_delivered and not handle.get("skip_transfer", False):
                    logger.warning(
                        "PIC bridge left possibly delivered DMA handle pending: %s",
                        (handle.get("room"), handle.get("seg_index")),
                    )
                    continue
                terminal = {
                    "room": handle.get("room"),
                    "seg_index": handle.get("seg_index"),
                    "combine_instance_id": handle.get(
                        "combine_instance_id", self._own_instance_id
                    ),
                    "terminal_error": f"PIC handle delivery failed: {error}",
                    "home_tp_rank": handle.get("home_tp_rank"),
                }
                try:
                    result = await self.engine.tokenizer_manager.pic_scatter_handle(
                        _pic_handle_request(PicScatterHandleReq, terminal)
                    )
                    if result is not None and getattr(result, "ok", True) is not True:
                        raise RuntimeError(
                            getattr(result, "error", "PIC terminal handoff failed")
                        )
                except Exception:
                    logger.exception(
                        "PIC bridge could not terminalize local gate %s",
                        (terminal["room"], terminal["seg_index"]),
                    )

        async def _send_envelope(handles, target_instance_id):
            may_have_been_delivered = False

            async def _direct_and_ack():
                nonlocal may_have_been_delivered
                client = await _peer_client()
                # Once direct() is attempted, an exception cannot prove the peer
                # did not accept the envelope before its response was lost.
                may_have_been_delivered = True
                stream = await client.direct(handles, target_instance_id)
                await _consume_ack(stream)

            last_error = RuntimeError("peer client not ready")
            attempt = 0
            timeout_s = max(
                float(getattr(self.config.server_args, "pic_scatter_timeout_s", 30.0)),
                _PIC_BRIDGE_RETRY_DELAY_S,
            )
            deadline = asyncio.get_running_loop().time() + timeout_s
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                attempt += 1
                try:
                    await asyncio.wait_for(
                        _direct_and_ack(),
                        timeout=min(_PIC_BRIDGE_ACK_TIMEOUT_S, remaining),
                    )
                    return
                except Exception as e:
                    last_error = e
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        break
                    await asyncio.sleep(
                        min(
                            _PIC_BRIDGE_RETRY_DELAY_S * (2 ** min(attempt - 1, 6)),
                            5.0,
                            remaining,
                        )
                    )
            logger.error(
                "PIC envelope delivery to %s failed after %s attempts: %s",
                target_instance_id,
                attempt,
                last_error,
            )
            await _terminalize_local(handles, last_error, may_have_been_delivered)

        # Never send registrations through public engine state or RPC responses.
        # Both sides challenge an active prefill instance over its private route.
        def _install_peer_setup():
            from sglang.srt.managers.io_struct import PicScatterHandleReq

            args = self.config.dynamo_args
            server = self.config.server_args
            scope = [ns, args.component, server.served_model_name or server.model_path, server.tp_size]
            own = self._own_instance_id
            peers = None
            discovery_lock = asyncio.Lock()
            manager = self.engine.tokenizer_manager
            challenges, offers, seen = {}, {}, set()

            async def discover():
                nonlocal peers
                async with discovery_lock:
                    if peers is None:
                        endpoint = runtime.endpoint(f"{ns}.{args.component}.pic_resident_segments")
                        peers = await endpoint.client()
                    return peers

            def start():
                if self._pic_start_peers is not None:
                    self._pic_start_peers = None
                    self._pic_bootstrap_task = _spawn_pic_bg(bootstrap())

            async def accept(msg):
                src = msg.get("src")
                if (type(src) is not int or src == own or type(msg.get("dst")) is not int or msg["dst"] != own
                        or msg.get("scope") != scope):
                    return False
                token = msg.get("nonce")
                if not isinstance(token, str) or len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
                    return False
                if src not in (await discover()).instance_ids():
                    return False
                if "agents" not in msg:
                    if "guards" in msg:
                        return False
                    # Discovery can miss the router's one-shot read. An active
                    # peer's challenge starts the same reciprocal handshake.
                    start()
                    proof = offers.setdefault(src, asyncio.get_running_loop().create_future())
                    if not proof.done():
                        proof.set_result(token)
                    return True
                agents = msg["agents"]
                if (challenges.get(src) != token or not isinstance(agents, list)
                        or len(agents) != server.tp_size or not all(isinstance(a, str) and a for a in agents)):
                    return False
                try:
                    for metadata in agents:
                        base64.b64decode(metadata, validate=True)
                except ValueError:
                    return False
                guards = msg.get("guards")
                if guards is not None and (
                    not isinstance(guards, list) or len(guards) != len(agents)
                    or not all(isinstance(g, list) and len(g) == 2
                               and type(g[0]) is int and 0 <= g[0] < 2**31
                               and isinstance(g[1], list) and 0 < len(g[1]) <= MAX_PEER_GUARDS
                               and all(type(p) is int and 0 < p < 2**64 - PEER_GUARD_BYTES
                                       and p % PEER_GUARD_BYTES == 0 for p in g[1])
                               and len(set(g[1])) == len(g[1]) for g in guards)
                ):
                    return False
                challenges.pop(src)
                for rank, meta in enumerate(agents):
                    gpu, ptrs = guards[rank] if guards else (0, [])
                    await manager._async_dispatch_to_scheduler(PicScatterHandleReq(
                        room=-1, seg_index=0, home_tp_rank=rank, agent_meta_b64=meta,
                        dst_gpu_id=gpu, probe_guards=ptrs,
                    ))
                return True

            async def send(peer):
                client = await _peer_client()
                async def call(**payload):
                    stream = await client.direct(dict(op="peer_setup", scope=scope,
                        src=own, dst=peer, **payload), peer)
                    await _consume_ack(stream)
                try:
                    proof = offers.setdefault(peer, asyncio.get_running_loop().create_future())
                    challenge = challenges[peer] = secrets.token_hex(16)
                    try:
                        await call(nonce=challenge)
                    except RuntimeError:
                        # Discovery can be asymmetric on the first hello. Retry
                        # once on reciprocal discovery, within the same timeout.
                        await proof
                        if peer not in peers.instance_ids():
                            return
                        await call(nonce=challenge)
                    nonce = await proof
                    if peer in peers.instance_ids():
                        ranks = [agents[i] for i in range(server.tp_size)]
                        await call(nonce=nonce, agents=[r["agent_meta_b64"] for r in ranks],
                                   guards=([[r["dst_gpu_id"], r["guards"]] for r in ranks]
                                           if all(r.get("guards") for r in ranks) else None))
                except Exception as exc:
                    logger.info("PIC peer setup deferred to first WRITE (%s)", type(exc).__name__)

            async def bootstrap():
                await discover()
                manager.auto_create_handle_loop()
                await manager._async_dispatch_to_scheduler(PicScatterHandleReq(room=-1, seg_index=0))
                while True:
                    active = set(peers.instance_ids()) - {own}
                    seen.intersection_update(active)
                    for peer in (challenges.keys() | offers.keys()) - active:
                        challenges.pop(peer, None)
                        offers.pop(peer, None)
                    pending = active - seen
                    if pending and len(agents) == server.tp_size:
                        seen.update(pending)
                        await asyncio.gather(*(asyncio.wait_for(send(peer), _PIC_BRIDGE_ACK_TIMEOUT_S)
                                               for peer in pending), return_exceptions=True)
                    await asyncio.sleep(_PIC_ORIGIN_GC_INTERVAL_S)

            self._pic_start_peers = start
            self._pic_peer_setup = accept

        async def _monitor_pic_origins():
            while True:
                try:
                    client = await _peer_client()
                    self._pic_load_reconcile_origins(client.instance_ids())
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    self._pic_peer_client = None
                    logger.warning("PIC raw origin discovery unavailable: %s", e)
                await asyncio.sleep(_PIC_ORIGIN_GC_INTERVAL_S)

        self._pic_pub = EventPublisher(self.generate_endpoint, "pic-residency")
        # connection_id() is the routable instance id this worker's serve_endpoint
        # registers under; carried in residency events so the router directory
        # maps seg_token_hash -> this instance for later .direct().
        self._own_instance_id = self.generate_endpoint.connection_id()

        agents = {}

        def _on_pic_out(struct):
            is_batch = isinstance(struct, PicControlBatchOut)
            items = struct.items if is_batch else [struct]
            handles_by_target = {}
            residency = []
            completions_by_router = {}

            for item in items:
                if isinstance(item, PicScatterEnvelopeOut):
                    if item.target_instance_id == -1:
                        for agent in item.handles:
                            agents[agent["home_tp_rank"]] = agent
                        continue
                    handles_by_target.setdefault(item.target_instance_id, []).extend(
                        item.handles
                    )
                elif isinstance(item, PicLoadEventOut):
                    try:
                        key, _ = self._pic_load_key(item.pic_load_meta)
                        payload = {
                            "version": 1,
                            "op": "compute_done",
                            "model": getattr(
                                self.config.server_args, "served_model_name", None
                            )
                            or self.config.server_args.model_path,
                            "namespace": ns,
                            "router_connection_id": key[0],
                            "generation": key[1],
                            "reservation_id": key[2],
                            "worker_instance_id": self._own_instance_id,
                        }
                        feedback = item.pic_load_meta.get("cache_feedback")
                        if isinstance(feedback, dict):
                            payload["cache_feedback"] = feedback
                    except Exception as e:
                        logger.error("invalid PIC compute completion: %s", e)
                        continue
                    completed = self._pic_load_complete(
                        key, payload,
                        home_takeover_source=item.pic_load_meta.get("home_takeover_source") is True,
                    )
                    if completed.state == "COMPLETED" and completed.payload is not payload:
                        continue
                    scope = self._pic_load_scopes.get(key[0])
                    if scope is not None and scope[0] == key[1] and key[2] <= scope[1]:
                        continue
                    completions_by_router.setdefault(key[0], []).append((key, payload))
                elif isinstance(item, PicResidencyDeltaOut):
                    residency.append(
                        {
                            "seg_token_hash": item.seg_token_hash,
                            "instance_id": self._own_instance_id,
                            "op": item.op,
                            "is_replica": item.is_replica,
                            "tier": item.tier,
                        }
                    )

            for target_instance_id, handles in handles_by_target.items():
                _spawn_pic_bg(_send_envelope(handles, target_instance_id))

            if residency:
                if self._pic_pub is None:
                    logger.warning("pic residency dropped: publisher not ready")
                else:
                    payload = residency if is_batch else residency[0]
                    _spawn_pic_bg(self._pic_pub.publish(json.dumps(payload).encode()))

            for entries in completions_by_router.values():
                keys = [key for key, _ in entries]
                payloads = [payload for _, payload in entries]
                payload = payloads[0] if len(payloads) == 1 else payloads
                _spawn_pic_bg(_send_compute_done(keys, payload))

        self.engine.tokenizer_manager.register_pic_out_callback(_on_pic_out)
        self._pic_origin_gc_task = asyncio.ensure_future(_monitor_pic_origins())
        server = getattr(self.config, "server_args", None)
        if (self._pic_prefill_endpoints and getattr(server, "disaggregation_transfer_backend", "") == "nixl"
                and server.dp_size == server.pp_size == server.attn_cp_size == 1):
            from nebula.integrations.sglang.server_args import is_pic_enabled

            if is_pic_enabled(server):
                _install_peer_setup()
        elif (getattr(server, "disaggregation_mode", None) == "decode"
              and server.disaggregation_transfer_backend == "nixl"
              and server.dp_size == server.pp_size == server.attn_cp_size == server.tp_size == 1):
            self._pic_bootstrap_task = _spawn_pic_bg(_connect_prefills(
                runtime, ns, server.served_model_name or server.model_path,
                getattr(self.config.dynamo_args, "model_source_uri", None) or server.model_path,
                self.engine.tokenizer_manager,
            ))


class PicPrefillMixin:
    """PIC admission and result consumption within the native prefill lifecycle."""

    _pic_prefill_endpoints = True

    def _pic_kwargs(self, inner_request: Dict[str, Any]) -> Dict[str, Any]:
        """Forward PIC scatter/combine control fields from ``extra_args`` to the
        engine. The Rust ScatterRouter puts them there: scatter sub-requests carry
        ``pic_scatter_single_seg`` + ``pic_scatter_meta``; a combine request carries
        ``pic_combine`` plus the frontend-preprocessor ``pic_segments`` (segment
        boundaries the engine needs to gate + compose the scattered segments —
        without it the engine defaults to one full-prompt segment and reuses
        nothing). Only present keys are passed (empty dict for non-PIC), so the
        engine's PIC path fires exactly when the router asked for it.
        """
        extra = inner_request.get("extra_args")
        return pic_request_values(extra) if isinstance(extra, dict) else {}

    def _pic_native_inputs(self, payload, pic_kwargs, bootstrap):
        payload = {**payload, **pic_kwargs}
        if pic_kwargs.get("pic_scatter_single_seg"):
            for key in ("bootstrap_host", "bootstrap_port", "bootstrap_room"):
                payload.pop(key, None)
            bootstrap = {}
        return payload, bootstrap

    async def _consume_pic_results(self, results):
        """Shared PIC work outlives the individual RPCs waiting for its result."""
        final_meta_info = None
        async for res in results:
            meta_info = res.get("meta_info") or (
                res.get("engine_data", {})
                .get("sglang_response", {})
                .get("meta_info", {})
            )
            if meta_info.get("finish_reason"):
                final_meta_info = meta_info
        return final_meta_info

    async def _generate_pic(
        self, pic_kwargs, submit, bootstrap_info, context, *, kv_cache_hit_engine_data
    ):
        """Admit PIC work once and retain reservation ownership through completion."""
        is_scatter = bool(pic_kwargs.get("pic_scatter_single_seg"))
        pic_load_meta = pic_kwargs.get("pic_load_meta")
        pic_load_key = None
        pic_load_work = None
        pic_load_leader = False
        if pic_load_meta is not None:
            candidate = asyncio.get_running_loop().create_future()
            pic_load_key, pic_load_work = self._pic_load_register(
                pic_load_meta, candidate
            )
            pic_load_leader = pic_load_work.startup is candidate

        if is_scatter:
            # ACK only after SGLang has validated/tokenized the request and handed
            # it to scheduler IPC. The scheduler owns the source from that point;
            # later failures return to the combine as terminal envelopes.
            admitted = True
            if pic_load_meta is not None:
                if pic_load_work.startup is None:
                    admitted = False
                else:
                    if pic_load_leader:
                        try:
                            await submit()
                        except BaseException as error:
                            self._pic_load_mark_fenced(pic_load_key)
                            if not pic_load_work.startup.done():
                                pic_load_work.startup.set_result(False)
                            if not isinstance(error, Exception):
                                raise
                        else:
                            self._pic_load_mark_owned(pic_load_key)
                            if not pic_load_work.startup.done():
                                pic_load_work.startup.set_result(True)
                    admitted = await asyncio.shield(pic_load_work.startup)
            else:
                await submit()
            yield {
                "token_ids": [],
                "text": None,
                "finish_reason": None,
                "disaggregated_params": {"pic_scatter_admitted": admitted},
            }
            return

        results = None
        if pic_load_meta is None or pic_load_leader:
            try:
                if pic_load_leader:
                    for item in pic_kwargs.get("pic_combine") or []:
                        source_meta = item.get("source_load_meta")
                        if not item.get("is_local") or not source_meta:
                            continue
                        source_key, _ = self._pic_load_key(source_meta)
                        if source_key[:2] != pic_load_key[:2]:
                            continue
                        _, source_work = self._pic_load_register(
                            source_meta, home_takeover_owner=pic_load_work,
                        )
                        if source_work.state == "FENCED":
                            # WORK_CLOSE may already have fenced the old source.
                            # Preserve the existing terminal-leg local fallback.
                            from sglang.srt.managers.io_struct import PicScatterHandleReq

                            terminal = _pic_handle_request(PicScatterHandleReq, dict(
                                room=item["room"], seg_index=item["seg_index"],
                                combine_instance_id=item["combine_instance_id"],
                                terminal_error="home source reservation already fenced",
                            ))
                            result = await self.engine.tokenizer_manager.pic_scatter_handle(terminal)
                            if result is not None and getattr(result, "ok", True) is not True:
                                raise RuntimeError(getattr(result, "error", "PIC terminal handoff failed"))
                results, submitted_request_id = await submit()
            except BaseException as error:
                if pic_load_meta is None:
                    raise
                self._pic_load_mark_fenced(pic_load_key)
                callback = getattr(self.engine.tokenizer_manager, "_pic_out_cb", None)
                if callback is None:
                    logging.error("PIC combine no-work completion callback is missing")
                else:
                    try:
                        failed_meta = dict(pic_load_meta)
                        # Close the reservation without counting failed work as cache feedback.
                        failed_meta.pop("cache_feedback", None)
                        callback(PicLoadEventOut(pic_load_meta=failed_meta))
                    except Exception:
                        logging.exception(
                            "PIC combine no-work completion callback failed"
                        )
                if not pic_load_work.startup.done():
                    pic_load_work.startup.set_exception(error)
                    pic_load_work.startup.exception()
                raise

        if pic_load_meta is not None:
            if pic_load_work.startup is None:
                raise RuntimeError("PIC load work is fenced")
            if pic_load_leader:
                self._pic_load_mark_owned(pic_load_key)
                task = asyncio.create_task(
                    self._consume_pic_results(results)
                )
                self._consume_tasks.add(task)
                task.add_done_callback(self._consume_tasks.discard)
                pic_load_work.startup.set_result((bootstrap_info, task))
            shared_bootstrap_info, task = await asyncio.shield(pic_load_work.startup)
            yield {
                "token_ids": [],
                "text": None,
                "finish_reason": None,
                "disaggregated_params": shared_bootstrap_info,
            }
            final_meta_info = await asyncio.shield(task)
            if final_meta_info:
                kv_cache_hit = kv_cache_hit_engine_data(final_meta_info)
                if kv_cache_hit:
                    yield {
                        "token_ids": [],
                        "engine_data": {"kv_cache_hit": kv_cache_hit},
                    }
            return

        yield {
            "token_ids": [],
            "text": None,
            "finish_reason": None,
            "disaggregated_params": bootstrap_info,
        }
        task = asyncio.create_task(
            self._consume_results(results, submitted_request_id, context)
        )
        self._consume_tasks.add(task)
        task.add_done_callback(self._consume_tasks.discard)
        final_meta_info = await task
        if final_meta_info:
            kv_cache_hit = kv_cache_hit_engine_data(final_meta_info)
            if kv_cache_hit:
                yield {"token_ids": [], "engine_data": {"kv_cache_hit": kv_cache_hit}}
