"""Shared CPU fixtures for PIC host-write policy tests."""

import torch

from nebula.integrations.sglang.cache.picache import PICache


class _StubWriteController:
    """Records write() and simulates native in-place PoolTransfer backfill.

    _resolve_pool_transfers_allocation sets pool.host_indices in place for every
    extra pool whose device_indices are given (alloc_host=True) and returns the
    KV host indices from mem_pool_host.alloc — we mirror both. write(flush=False)
    enqueues without flushing; start_writing() drains the queue in one batch (the
    deferred-then-pumped path)."""

    def __init__(self, write_policy="write_through"):
        self.calls = []
        self.write_policy = write_policy
        self.write_queue = []
        self.start_writing_calls = 0

    def write(
        self, device_indices, priority=None, node_id=-1, extra_pools=None, flush=True
    ):
        for pt in extra_pools or []:
            pt.host_indices = torch.arange(
                2000, 2000 + len(pt.device_indices), dtype=torch.int64
            )
        self.calls.append((device_indices, node_id, list(extra_pools or [])))
        self.write_queue.append(node_id)
        if flush:
            self.start_writing()
        return torch.arange(1000, 1000 + len(device_indices), dtype=torch.int64)

    def start_writing(self):
        self.start_writing_calls += 1
        self.write_queue.clear()

def _mk_write_picache(controller):
    """Bare PICache exercising _insert_segment + _pic_host_write, no GPU/pools."""
    from sglang.srt.mem_cache.evict_policy import LRUStrategy

    pic = object.__new__(PICache)
    pic._entries = {}
    pic._resident_full_tokens = pic._resident_mamba_slots = 0
    pic._locked_full_tokens = pic._locked_mamba_slots = 0
    pic._pic_pending = {}
    pic._pic_sentinel = -1000
    pic._hicache_controller = controller
    pic.eviction_strategy = LRUStrategy()
    return pic
