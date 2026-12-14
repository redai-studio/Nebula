"""NIXL room lifecycle and host-memory adapter selected by the native factory."""

import logging
import time
from typing import Any, List, Tuple
from weakref import WeakValueDictionary

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.utils import DisaggregationMode

from nebula.integrations.sglang.server_args import is_pic_enabled
from nebula.integrations.sglang.serving.messages import PEER_GUARD_BYTES
from nebula.integrations.sglang.transfer.transport import register_host_buffers

# Do not keep pools alive after construction. The manager pins its own views.
_guarded_buffers = WeakValueDictionary()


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


class NebulaNixlKVManager(NixlKVManager):
    @property
    def backend_params_defaults(self):
        return {"UCX": {"split_batch_size": "1"}} if is_pic_enabled(self.server_args) else {}

    def check_status(self, bootstrap_room: int):
        if bootstrap_room in self.aborted_rooms:
            return KVPoll.Failed
        return super().check_status(bootstrap_room)

    def update_status(self, bootstrap_room: int, status: KVPoll):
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
        views = _guard_views(kv) if self.disaggregation_mode == DisaggregationMode.PREFILL else []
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
            try:
                scratch = torch.empty((16, len(views) * PEER_GUARD_BYTES), dtype=torch.uint8,
                                      device=views[0].device)
                reg = self.agent.register_memory(
                    [(scratch.data_ptr(), scratch.nbytes, int(kv.gpu_id), "")], "VRAM"
                )
                if reg:
                    self._pic_guard_scratch = (scratch, reg)
                    self._pic_guard_ready = torch.cuda.current_stream(kv.gpu_id).record_event()
                    self._pic_guard_slots = list(range(len(scratch)))
            except Exception as exc:
                logging.info("PIC peer guard unavailable (%s)", type(exc).__name__)
