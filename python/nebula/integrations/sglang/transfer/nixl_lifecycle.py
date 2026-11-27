"""DMA ownership helpers bound by the native NIXL manager."""

from __future__ import annotations

from typing import Any


def post_xfer(self, handle: Any, error_message: str) -> Any:
    handles = getattr(getattr(self, "_worker_handles", None), "value", None)
    if handles is not None:
        # Register before posting so an exception cannot lose ownership.
        handles.append(handle)
    if self.agent.transfer(handle) == "ERR":
        raise RuntimeError(error_message)
    return handle
