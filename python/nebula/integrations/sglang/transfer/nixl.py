"""NIXL room lifecycle and host-memory adapter selected by the native factory."""

import time
from typing import Any, List, Tuple

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.utils import DisaggregationMode

from nebula.integrations.sglang.server_args import is_pic_enabled
from nebula.integrations.sglang.transfer.transport import register_host_buffers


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
        super().register_buffer_to_engine()
        register_host_buffers(self)
