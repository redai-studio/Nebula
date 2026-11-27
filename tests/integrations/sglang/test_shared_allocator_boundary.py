"""Prefix replacement may reclaim only slots with no remaining owner."""

from types import SimpleNamespace

import torch

from nebula.integrations.sglang.cache.radix import NebulaRadixCache


def test_reconciliation_excludes_radix_pic_and_deferred_free_slots():
    freed = []
    allocator = SimpleNamespace(
        free_pages=torch.tensor([3]), release_pages=torch.tensor([4]),
        free=lambda slots: freed.extend(slots.tolist()),
    )
    cache = SimpleNamespace(
        page_size=1,
        token_to_kv_pool_allocator=allocator,
        all_values_flatten=lambda: torch.tensor([1, 9]),
        _uni_cache=SimpleNamespace(
            pic=SimpleNamespace(all_values_flatten=lambda: torch.tensor([2]))
        ),
    )
    NebulaRadixCache._reconcile_inserted_prefix(
        cache, torch.tensor([9, 9, 9, 9, 9, 6]), torch.tensor([1, 2, 3, 4, 5, 6]), 6, 6,
    )
    assert freed == [5]
    NebulaRadixCache._reconcile_inserted_prefix(cache, None, torch.tensor([7]), 1, 1)
    assert freed == [5]


def test_reconciliation_does_not_repeat_native_grouped_duplicate_free():
    """Dense prompt-boundary reinsert sees frees queued by the first insert."""
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator

    allocator = TokenToKVPoolAllocator(8, torch.float32, "cpu", None, False)
    slots = allocator.alloc(6)
    cache = SimpleNamespace(
        page_size=1,
        token_to_kv_pool_allocator=allocator,
        all_values_flatten=lambda: slots[3:],
        _uni_cache=SimpleNamespace(
            pic=SimpleNamespace(all_values_flatten=lambda: torch.empty(0, dtype=torch.int64))
        ),
    )
    allocator.free_group_begin()
    allocator.free(slots[:3])
    NebulaRadixCache._reconcile_inserted_prefix(cache, slots[3:], slots[:3], 3, 3)
    allocator.free_group_end()
    assert allocator.available_size() == 5
    assert allocator.free_pages.unique().numel() == allocator.free_pages.numel()
