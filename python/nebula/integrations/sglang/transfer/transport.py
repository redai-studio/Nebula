"""Host-tier addressing and memory registration metadata for NIXL."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.disaggregation.base.conn import KVArgs


def plan_kv_transfer_blocks(src_indices, dst_indices, src_slot_stride_mult):
    import numpy as np

    if src_slot_stride_mult != 1:
        # Interleaved host slots must stay separate; gaps are not transfer data.
        return (
            np.asarray(src_indices, dtype=np.uint64) * np.uint64(src_slot_stride_mult),
            np.asarray(dst_indices, dtype=np.uint64),
            np.ones(len(src_indices), dtype=np.uint64),
        )
    from sglang.srt.disaggregation.common.utils import group_concurrent_contiguous

    src_blocks, dst_blocks = group_concurrent_contiguous(src_indices, dst_indices)
    return (
        np.fromiter((block[0] for block in src_blocks), dtype=np.uint64),
        np.fromiter((block[0] for block in dst_blocks), dtype=np.uint64),
        np.fromiter((len(block) for block in src_blocks), dtype=np.uint64),
    )


def _resolve_host_pools(tree_cache):
    """Return ``(kv_host_pool, mamba_host_pool)`` when a host tier is present,
    else ``(None, None)``. Reuses the two existing host-pool access idioms:

    * Nebula PICache/UniCache -> host pools live in the internal HiCache
      controller's HostPoolGroup, reached exactly like picache.py:1195
      (``ctrl.mem_pool_host.entry_map[PoolName.X].host_pool``).
    * Native hierarchical (HiRadix / HiMamba) -> direct ``*_pool_host``
      attributes, same as metrics_reporter.py:920.
    """
    if tree_cache is None:
        return None, None
    ctrl = getattr(tree_cache, "_hicache_controller", None)
    entry_map = getattr(getattr(ctrl, "mem_pool_host", None), "entry_map", None)
    if entry_map:
        from sglang.srt.mem_cache.hicache_storage import PoolName

        kv_entry = entry_map.get(PoolName.KV)
        mamba_entry = entry_map.get(PoolName.MAMBA)
        return (
            kv_entry.host_pool if kv_entry is not None else None,
            mamba_entry.host_pool if mamba_entry is not None else None,
        )
    kv_host = getattr(tree_cache, "token_to_kv_pool_host", None) or getattr(
        tree_cache, "full_kv_pool_host", None
    )
    return kv_host, getattr(tree_cache, "mamba_pool_host", None)


def _whole_buffer_reg(pool):
    """Register whole backing buffers; page/layer views cover only a subset."""
    accessor = getattr(pool, "get_hybrid_pool_buffer", None)
    buffers = accessor() if accessor is not None else pool.kv_buffer
    if buffers is None:
        bufs = []
    else:
        bufs = list(buffers) if isinstance(buffers, (list, tuple)) else [buffers]
    return [b.data_ptr() for b in bufs], [b.nbytes for b in bufs]


def _flat_kv_addr_ptrs(pool):
    """Per-LAYER host KV base ptrs -- the P1.4 addressing hint (base of layer L's
    slot 0). MLA/DeepSeekV4 expose ``get_contiguous_buf_infos``; the MHA host has
    no such method (bug 1) but keeps per-layer views in ``k_data_refs`` /
    ``v_data_refs``.

    ``k_data_refs`` are correct layer bases for layer_first (per-layer contiguous)
    and page_first (transposed [layer, slot, ...] views), but for
    page_first_direct the else-branch aliases them to ``k_buffer[i]`` which indexes
    the PAGE dim -> page bases, not layer bases (P1.5 bug). For page_first_direct
    compute the layer base explicitly: ``k_buffer.data_ptr() + L*page_size*
    token_stride_size`` (K then V, matching the device kv_data_ptrs order)."""
    if hasattr(pool, "get_contiguous_buf_infos"):
        return list(pool.get_contiguous_buf_infos()[0])
    if getattr(pool, "layout", None) == "page_first_direct":
        step = pool.page_size * pool.token_stride_size
        ptrs = []
        for buf in (pool.k_buffer, pool.v_buffer):
            base = buf.data_ptr()
            ptrs.extend(base + L * step for L in range(pool.layer_num))
        return ptrs
    ptrs = []
    for name in ("k_data_refs", "v_data_refs"):
        ptrs.extend(x.data_ptr() for x in (getattr(pool, name, None) or []))
    return ptrs


def _host_kv_slot_mult(pool) -> int:
    """Per-slot stride multiplier over item_len for a host KV pool (P1.5). In
    page_first[_direct] consecutive token slots are ``layout_dim ==
    token_stride_size*layer_num`` bytes apart, i.e. item_len*layer_num, because the
    layer dim sits between slots; layer_first slots are item_len apart (mult 1).
    page_first_direct's single-stride slot model only holds for page_size==1 (else
    tokens split across pages) -- PIC enforces page_size==1, asserted here so a
    future change fails LOUD instead of silently corrupting."""
    layout = getattr(pool, "layout", "layer_first")
    if layout in ("page_first", "page_first_direct"):
        if layout == "page_first_direct":
            assert pool.page_size == 1, (
                f"host-src KV transfer needs page_size==1 for {layout}, "
                f"got {pool.page_size}"
            )
        return pool.layer_num
    return 1


def setup_host_kv_args(kv_args: KVArgs, tree_cache) -> None:
    """Nebula host tier (P1.3): thread host-resident KV + mamba pool pointers
    onto ``kv_args`` so the NIXL manager can register them as DRAM buffers and a
    later task (P1.4) can transfer host-resident segments to a peer.

    When no host tier is present the adapter's fields stay empty, so NIXL
    registration is unchanged. Called only from prefill; decode does not need
    host metadata. For both KV and mamba we thread a per-slot/per-layer
    addressing hint (``*_data_ptrs``, for P1.4) and a whole-buffer registration
    list (``*_reg_ptrs/lens``); page_first interleaves slot/layer dims, so only
    the whole buffer is a single registrable range covering every slot.
    """
    # Host metadata belongs to the prefill adapter, not every native KVArgs.
    kv_args.host_kv_data_ptrs = []
    kv_args.host_kv_reg_ptrs = []
    kv_args.host_kv_reg_lens = []
    kv_args.host_state_data_ptrs = []
    kv_args.host_state_reg_ptrs = []
    kv_args.host_state_reg_lens = []
    kv_args.host_kv_slot_mult = 1
    kv_args.host_state_slot_mult = 1
    kv_host_pool, mamba_host_pool = _resolve_host_pools(tree_cache)
    if kv_host_pool is not None:
        kv_args.host_kv_data_ptrs = _flat_kv_addr_ptrs(kv_host_pool)
        kv_args.host_kv_reg_ptrs, kv_args.host_kv_reg_lens = _whole_buffer_reg(
            kv_host_pool
        )
        # Per-slot stride multiplier: page_first[_direct] slots step item_len*layer_num,
        # NOT item_len (P1.5 silent-corruption fix). 1 for layer_first (== device).
        kv_args.host_kv_slot_mult = _host_kv_slot_mult(kv_host_pool)
    if mamba_host_pool is not None:
        # Flat per-(subtensor, layer) slot bases for P1.4 host-src addressing.
        state_infos = mamba_host_pool.host_state_buf_infos()
        kv_args.host_state_data_ptrs = [ptr for ptr, _ in state_infos]
        from sglang.srt.disaggregation.base.conn import StateType

        for i, state_type in enumerate(getattr(kv_args, "state_types", []) or []):
            if state_type == StateType.MAMBA:
                host_item_lens = [length for _, length in state_infos]
                if host_item_lens != list(kv_args.state_item_lens[i]):
                    raise ValueError("Host and device Mamba transfer state layouts differ")
        kv_args.host_state_reg_ptrs, kv_args.host_state_reg_lens = _whole_buffer_reg(
            mamba_host_pool
        )
        # Mamba host layout is [size, num_mamba_layers, 1, *shape] on page_first
        # (the deployed stack), so within a layer the slot stride is
        # num_mamba_layers*item_len (host_state_buf_infos docstring). layer_first
        # keeps item_len (mult 1).
        page_first = getattr(mamba_host_pool, "layout", "layer_first") in (
            "page_first",
            "page_first_direct",
        )
        kv_args.host_state_slot_mult = (
            mamba_host_pool.num_mamba_layers if page_first else 1
        )


def register_host_buffers(manager) -> None:
    """Register host pools after native device/aux registration succeeds."""
    for kind in ("kv", "state"):
        args = manager.kv_args
        addrs = [
            (ptr, length, 0, "")
            for ptr, length in zip(
                getattr(args, f"host_{kind}_reg_ptrs", []) or [],
                getattr(args, f"host_{kind}_reg_lens", []) or [],
            )
        ]
        if addrs:
            descs = manager.agent.register_memory(addrs, "DRAM")
            if not descs:
                raise RuntimeError(
                    f"NIXL memory registration failed for host {kind} tensors"
                )
            setattr(manager, f"host_{kind}_descs", descs)
