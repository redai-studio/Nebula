"""NIXL room lifecycle and host-memory adapter selected by the native factory."""

import logging
import threading
import time
from contextlib import closing
from copy import copy
from types import SimpleNamespace
from typing import Any, List, Tuple
from weakref import WeakValueDictionary

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.nixl.conn import NixlKVManager, NixlKVReceiver
from sglang.srt.disaggregation.utils import DisaggregationMode

from nebula.integrations.sglang.server_args import is_pic_enabled
from nebula.integrations.sglang.serving.messages import PEER_GUARD_BYTES
from nebula.integrations.sglang.transfer.transport import register_host_buffers

# Do not keep pools alive after construction. The manager pins its own views.
_guarded_buffers = WeakValueDictionary()
logger = logging.getLogger(__name__)


def _guard_views(kv):
    if (kv.num_draft_entries or not kv.kv_data_ptrs
            or len(kv.kv_data_lens) != len(kv.kv_data_ptrs)
            or list(kv.kv_data_mem_kinds or ()) != ["VRAM"] * len(kv.kv_data_ptrs)):
        return []
    views = []
    for ptr, size in zip(kv.kv_data_ptrs, kv.kv_data_lens):
        t = _guarded_buffers.get(ptr)
        if (t is None or not t.is_cuda or t.device.index != kv.gpu_id
                or t.data_ptr() != ptr or not t.is_contiguous() or t.storage_offset()
                or t.nbytes != size or t.untyped_storage().nbytes() < size + PEER_GUARD_BYTES):
            return []
        views.append(t)
    return views


class _Registration(NixlKVReceiver):
    """Run native address discovery and publish only the roomless registration."""

    def __init__(self, manager):
        # Leave the production connection pool and failures untouched. Snapshot
        # metadata on the scheduler thread; the background job never uses NIXL.
        self.kv_mgr = copy(manager)
        self.kv_mgr.prefill_info_table = {}
        self.kv_mgr.request_status = {}
        self.kv_mgr.failure_records = {}
        metadata = manager.agent.get_agent_metadata()
        self.kv_mgr.agent = SimpleNamespace(name=manager.agent.name, get_agent_metadata=lambda: metadata)
        self.bootstrap_room = None

    @classmethod
    def _connect(cls, endpoint, is_ipv6=False):
        # _register_kv_args scopes each send with the second return value.
        # Keep this PUSH socket and its timeout off the scheduler's cache.
        import zmq

        sock = cls._ctx.socket(zmq.PUSH)
        try:
            sock.ipv6 = int(is_ipv6)
            sock.immediate = 1
            sock.linger = sock.sndtimeo = 250
            sock.connect(endpoint)
        except Exception:
            sock.close(linger=0)
            raise
        return sock, closing(sock)

    def publish(self, addresses):
        for addr in addresses:
            if self.kv_mgr._pd_stop.is_set():
                return
            try:
                self.bootstrap_addr = addr
                if not self.kv_mgr.try_ensure_parallel_info(addr):
                    continue
                info = self.kv_mgr.prefill_info_table[addr]
                if (info.attn_tp_size, info.attn_cp_size, info.dp_size, info.pp_size) != (1, 1, 1, 1):
                    continue
                route = self._get_bootstrap_info_from_server(0, 0, 0, 0)
                if route is not None and not self.kv_mgr._pd_stop.is_set():
                    self.bootstrap_infos = [route]
                    self._register_kv_args()
            except Exception as exc:
                logger.info("PD peer registration deferred (%s)", type(exc).__name__)


class NebulaNixlKVManager(NixlKVManager):
    def connect_prefills(self, addresses):
        if (self.disaggregation_mode != DisaggregationMode.DECODE or self._pd_stop.is_set()
                or self.request_status or not getattr(self, "_pic_guard_views", None)
                or self.attn_tp_size != 1 or self.enable_staging or self.defer_decode_allocation):
            return False
        try:
            if hasattr(self, "_pd_until") or not self._pic_guard_views[0]._pic_guard_ready.query():
                return False
            self._pd_next = 0
            self._pd_until = time.monotonic() + 10
            threading.Thread(target=_Registration(self).publish, args=(addresses,), daemon=True).start()
            return True
        except Exception as exc:
            logger.info("PD preconnection deferred (%s)", type(exc).__name__)
            return False

    def progress_connect(self):
        now = time.monotonic()
        if self._pd_stop.is_set() or self.request_status or now >= self._pd_until:
            self._pd_stop.set()
            return False
        if now >= self._pd_next:
            self._pd_next = now + 0.001
            try:
                self.update_transfer_status()
            except Exception as exc:
                self._pd_stop.set()
                logger.info("PD idle progress stopped (%s)", type(exc).__name__)
                return False
        return True

    def _add_remote_peer(self, info):
        known = info.agent_name in self.decode_kv_args_table
        super()._add_remote_peer(info)
        if (known or self._pd_stop.is_set() or self.request_status or not info.dst_num_slots
                or self.attn_tp_size != 1 or info.decode_tp_size != 1
                or not getattr(self, "_pic_guard_slots", None)
                or len(info.dst_kv_ptrs) != len(self._pic_guard_views)
                or info.dst_kv_item_lens != list(self.kv_args.kv_item_lens)
                or min(info.dst_kv_item_lens) <= PEER_GUARD_BYTES
                or not all(kind == "VRAM" for kind in info.dst_kv_mem_kinds)):
            return
        # Only the bootstrap thread claims the dedicated PD row. Busy peers
        # and later arrivals keep their ordinary on-demand initialization.
        if self._pd_lock.acquire(blocking=False):
            try:
                threading.Thread(target=self._read_decoder, args=(info,), daemon=True).start()
            except RuntimeError:
                self._pd_lock.release()

    def _read_decoder(self, info):
        from nebula.integrations.sglang.transfer.scatter_xfer import _prepare_guard_read

        try:
            if self._pd_stop.is_set() or not self._pic_guard_ready.query():
                return
            lengths = [n * info.dst_num_slots for n in info.dst_kv_item_lens]
            guards = [p + n for p, n in zip(info.dst_kv_ptrs, lengths, strict=True)]
            self.agent.make_connection(info.agent_name)
            handle = _prepare_guard_read(self, info.agent_name, info.gpu_id, guards, lengths, -1)
            if not handle:
                return
            if self._pd_stop.is_set():
                self.agent.release_xfer_handle(handle)
                return
            self._pd_read = handle
            self.agent.transfer(handle)
            until = time.monotonic() + 10
            while time.monotonic() < until:
                state = self.agent.check_xfer_state(handle)
                if state in ("DONE", "ERR"):
                    self.agent.release_xfer_handle(handle)
                    self._pd_read = None
                    logger.info("PD peer read %s", state)
                    return
                time.sleep(0.001)
        except Exception as exc:
            logger.info("PD peer read deferred (%s)", type(exc).__name__)
        finally:
            # Ambiguous DMA ownership quarantines only the private row.
            if self._pd_read is None:
                self._pd_lock.release()


    @property
    def backend_params_defaults(self):
        return {"UCX": {"split_batch_size": "1"}} if is_pic_enabled(self.server_args) else {}

    def check_status(self, bootstrap_room: int):
        if bootstrap_room in self.aborted_rooms:
            return KVPoll.Failed
        return super().check_status(bootstrap_room)

    def update_status(self, bootstrap_room: int, status: KVPoll):
        if status == KVPoll.Bootstrapping and hasattr(self, "_pd_stop") and not self._pd_stop.is_set():
            self._pd_stop.set()
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            if status == KVPoll.Failed:
                self.aborted_rooms.pop(bootstrap_room, None)
                if len(self.aborted_rooms) >= 65536:
                    self.aborted_rooms.pop(next(iter(self.aborted_rooms)))
                self.aborted_rooms[bootstrap_room] = None
            elif bootstrap_room in self.aborted_rooms:
                return
        super().update_status(bootstrap_room, status)

    def _await_handles(
        self, handles: List[Any], *, failure_seen: bool
    ) -> Tuple[bool, bool]:
        while handles:
            try:
                states = [self.agent.check_xfer_state(handle) for handle in handles]
            except Exception:
                # Retain ownership until every submitted handle is terminal.
                time.sleep(0.01)
                continue
            if all(state in ("DONE", "ERR") for state in states):
                return True, failure_seen or "ERR" in states
            time.sleep(0)
        return True, failure_seen

    def is_room_aborted(self, bootstrap_room: int) -> bool:
        return bootstrap_room in self.aborted_rooms

    def register_buffer_to_engine(self):
        kv = self.kv_args
        self._pd_stop = threading.Event()
        views = _guard_views(kv)
        lengths = kv.kv_data_lens
        try:
            # Only registration includes the guard. PD and slot accounting
            # always see the original tensor size.
            if views:
                kv.kv_data_lens = [n + PEER_GUARD_BYTES for n in lengths]
            super().register_buffer_to_engine()
        finally:
            kv.kv_data_lens = lengths
        register_host_buffers(self)
        if views:
            import torch

            self._pic_guard_views = views
            if self.disaggregation_mode == DisaggregationMode.DECODE:
                return
            self._pd_lock = threading.Lock()
            self._pd_read = None
            try:
                # The last destination is reserved for PD, outside all PIC slot lists.
                scratch = torch.empty((17, len(views) * PEER_GUARD_BYTES), dtype=torch.uint8,
                                      device=views[0].device)
                reg = self.agent.register_memory(
                    [(scratch.data_ptr(), scratch.nbytes, int(kv.gpu_id), "")], "VRAM"
                )
                if reg:
                    self._pic_guard_scratch = (scratch, reg)
                    self._pic_guard_ready = torch.cuda.current_stream(kv.gpu_id).record_event()
                    self._pic_guard_slots = list(range(len(scratch) - 1))
            except Exception as exc:
                logging.info("PIC peer guard unavailable (%s)", type(exc).__name__)
