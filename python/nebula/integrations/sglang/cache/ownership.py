"""Check worker-local KV and Mamba slot ownership against native pools."""

from typing import Optional, Tuple


class NebulaInvariantCheckerMixin:
    __slots__ = ()

    @staticmethod
    def _check_pic_slots(name, size, free_values, cache_values, private_values, borrowed_values):
        import torch

        device = free_values.device
        free, cached, private, borrowed = (
            values.reshape(-1).to(device=device, dtype=torch.int64)
            for values in (free_values, cache_values, private_values, borrowed_values)
        )
        if (device.type == "cuda" and not borrowed.numel() and not private.numel()
                and free.numel() + cached.numel() == size):
            # With exactly size owners, covering every legal slot proves
            # uniqueness and range. Keep the full diagnostics on failure.
            seen = torch.zeros(size + 2, device=device, dtype=torch.bool)
            seen.index_fill_(0, free.clamp(0, size + 1), True)
            seen.index_fill_(0, cached.clamp(0, size + 1), True)
            if seen[1:-1].all().item():
                return False, f"PIC {name}: free={free.numel()}, owned={cached.numel()}, total={size}"

        values = torch.cat((free, cached, private))
        # Invalid IDs land in reserved buckets; duplicates retain their multiplicity.
        # The range is known; bincount still synchronizes CUDA extrema to size its output.
        counts = values.new_zeros(size + 2)
        counts.index_add_(0, values.clamp(0, size + 1), torch.ones_like(values))
        bad_borrow = borrowed.new_empty((0,), dtype=torch.bool)
        if borrowed.numel():
            cache_present = torch.zeros(size + 2, dtype=torch.bool, device=device)
            cache_present[cached.clamp(0, size + 1)] = True
            bad_borrow = (borrowed < 1) | (borrowed > size) | ~cache_present[borrowed.clamp(0, size + 1)]
        leak = bool((
            (counts[0] != 0) | (counts[-1] != 0)
            | (counts[1:-1] != 1).any() | bad_borrow.any()
        ).item())
        msg = f"PIC {name}: free={free.numel()}, owned={cached.numel() + private.numel()}, total={size}"
        if leak:
            missing = ((counts[1:-1] == 0).nonzero().flatten()[:20] + 1).tolist()
            owners = torch.cat((cached, private))
            counts.index_add_(0, free.clamp(0, size + 1), -torch.ones_like(free))
            overlap = free[
                (free > 0) & (free <= size) & (counts[free.clamp(0, size + 1)] > 0)
            ].unique()[:20].tolist()
            invalid = values[(values < 1) | (values > size)].unique()[:20].tolist()
            msg += (
                f", missing={missing}, free_owned={overlap}, invalid={invalid}, "
                f"duplicate_free={free.unique().numel() != free.numel()}, "
                f"duplicate_owner={owners.unique().numel() != owners.numel()}, "
                f"unbacked_borrow={borrowed[bad_borrow].unique()[:20].tolist()}"
            )
        return leak, msg

    def _check_pic_memory(self) -> Optional[Tuple[bool, str]]:
        """Reconcile allocation tensors and position-proven cache borrowing."""
        import torch

        from nebula.integrations.sglang.cache.picache import PICache
        from nebula.integrations.sglang.cache.uni_cache import UniCache

        outer = self.tree_cache
        if not isinstance(outer, (PICache, UniCache)):
            return None
        cache = getattr(outer, "pic", outer)
        radix = getattr(outer, "radix", None)
        pool = self.req_to_token_pool
        allocator = self.token_to_kv_pool_allocator
        device = allocator.free_pages.device
        empty = allocator.free_pages.new_empty((0,))
        full_cache = [cache.all_values_flatten()]
        mamba_allocator = getattr(pool, "mamba_allocator", None)
        mamba_cache = [cache.all_mamba_values_flatten()] if mamba_allocator is not None else []
        if radix is not None:
            full_cache.append(radix.all_values_flatten())
            # Unified radix retains float snapshots even when an unused int8 pool exists.
            if mamba_allocator is not None:
                mamba_cache.append(radix.all_mamba_values_flatten())
        full_private, full_borrowed = [], []
        mamba_private, mamba_borrowed = [], []

        # Registration precedes native COW/admission and survives PD/overlap queues.
        requests = [
            req for req in cache.__dict__.get("_pic_requests", {}).values()
            if req.kv.req_pool_idx is not None or req.finished_reason is None
        ]
        active_indices = {req.kv.req_pool_idx for req in requests if req.kv.req_pool_idx is not None}
        session = getattr(radix, "session", None)
        requests += [
            slot for slot in getattr(session, "slots", {}).values()
            if slot.kv.req_pool_idx not in active_indices
        ]
        for req in requests:
            full_private.extend(slot.to(device=device) for slot in getattr(req, "pic_segment_workspace", {}).values())
            if req.kv.req_pool_idx is not None:
                full_values = pool.req_to_token[
                    req.kv.req_pool_idx, :req.kv.kv_allocated_len
                ].tolist()
                hits = getattr(req, "pic_hit_segments", ())
                prefix_len = req.kv.cache_protected_len
                if hits:
                    prefix_len = min(prefix_len, getattr(req, "uni_radix_prefix_len", 0))
                prefix = (
                    (outer.prefix_device_indices(req) if hasattr(req, "prefix_len")
                     else radix.path_device_indices(req.last_node)).tolist()
                    if prefix_len else []
                )
                borrowed = dict(enumerate(prefix[:prefix_len]))
                if hits:
                    for (start, end), slots in req.pic_borrowed_hit_slots.items():
                        expected = slots.tolist()
                        if full_values[start:end] == expected:
                            borrowed.update(zip(range(start, end), expected))
                exclusive, proven = [], []
                for pos, slot in enumerate(full_values):
                    (proven if borrowed.get(pos) == slot else exclusive).append(slot)
                full_private.append(torch.tensor(exclusive, dtype=torch.int64, device=device))
                full_borrowed.append(torch.tensor(proven, dtype=torch.int64, device=device))
                settled = getattr(req, "pic_settled_miss_segments", ())
                for key, (_, public, mamba) in getattr(req, "pic_miss_segment_slots", {}).items():
                    if key in settled:
                        continue
                    if public is not None:
                        full_private.append(public.to(device=device))
                    if mamba is not None:
                        mamba_private.append(int(mamba))
            if req.kv.mamba_pool_idx is not None:
                mamba_private.append(int(req.kv.mamba_pool_idx))
            if req.kv.mamba_ping_pong_track_buffer is not None:
                mamba_private += [int(slot) for slot in req.kv.mamba_ping_pong_track_buffer.tolist() if slot != -1]

        scheduler = cache.__dict__.get("_pic_scheduler", lambda: None)()
        for name in ("_pic_scatter_pending", "_pic_scatter_quarantine"):
            for pending in getattr(scheduler, name, {}).values():
                entry = (
                    cache._entries.get(pending.get("seg_hash"))
                    if pending.get("injected") and not pending.get("was_present") else None
                )
                if not pending.get("kv_freed"):
                    slots = pending["kv_slots"]
                    shared = entry is not None and entry.full_kv_slots is not None and torch.equal(
                        slots, entry.full_kv_slots
                    )
                    (full_borrowed if shared else full_private).append(slots.to(device=device))
                if pending.get("mamba_slot") is not None and not pending.get("mamba_freed"):
                    slot = int(pending["mamba_slot"])
                    shared = entry is not None and entry.mamba_state_slot is not None and slot == int(entry.mamba_state_slot)
                    (mamba_borrowed if shared else mamba_private).append(slot)

        free_values = allocator.free_pages
        if allocator.release_pages.numel():
            free_values = torch.cat((free_values, allocator.release_pages))
        leak, msg = self._check_pic_slots(
            "full", allocator.size, free_values,
            torch.cat([values.to(device=device) for values in full_cache]),
            torch.cat(full_private) if full_private else empty,
            torch.cat(full_borrowed) if full_borrowed else empty,
        )
        if mamba_allocator is not None:
            mamba_device = mamba_allocator.free_slots.device
            mamba_leak, mamba_msg = self._check_pic_slots(
                "mamba", pool.mamba_pool.size, mamba_allocator.free_slots,
                torch.cat([values.to(device=mamba_device) for values in mamba_cache]),
                torch.tensor(mamba_private, dtype=torch.int64, device=mamba_device),
                torch.tensor(mamba_borrowed, dtype=torch.int64, device=mamba_device),
            )
            leak |= mamba_leak
            msg += "\n" + mamba_msg
        checkpoint_pool = getattr(pool, "mamba_ckpt_pool", None)
        if checkpoint_pool is not None:
            checkpoint_leak, checkpoint_msg = self._check_pic_slots(
                "mamba-int8", checkpoint_pool.num_slots,
                checkpoint_pool.allocator.free_slots, empty, empty, empty,
            )
            leak |= checkpoint_leak
            msg += "\n" + checkpoint_msg
        return leak, msg
