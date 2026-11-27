"""Nebula persistent state allocated inside SGLang's native Mamba pool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, MambaPool


class _PICSlotState:
    """Native slot sibling for PIC's additional per-layer checkpoints."""

    def __init__(self, pool, state):
        self.layer_ids = pool.mamba_layer_ids
        self.tensors = []
        if state.transition is not None:
            self.tensors.append(("transition", state.transition))
        if state.conv_tails is not None:
            self.tensors.extend(("conv_tails", tensor) for tensor in state.conv_tails)

    def reset_slots(self, indices):
        for _, tensor in self.tensors:
            tensor.index_fill_(1, torch.as_tensor(indices, dtype=torch.int64, device=tensor.device).reshape(-1), 0)

    def copy_slots(self, src_index, dst_index):
        for _, tensor in self.tensors:
            tensor[:, dst_index] = tensor[:, src_index]

    def get_cpu_slots(self, indices):
        return [tensor[:, indices].to("cpu", non_blocking=True) for _, tensor in self.tensors]

    def load_cpu_slots(self, data, indices):
        for (_, tensor), saved in zip(self.tensors, data, strict=True):
            tensor[:, indices] = saved.to(tensor.device, non_blocking=True)

    def iter_transfer_state_entries(self):
        for name, tensor in self.tensors:
            for layer, layer_id in enumerate(self.layer_ids):
                yield name, tensor[layer], 0, layer_id


class NebulaMambaPool(MambaPool):
    _NON_TRANSFER_STATE_FIELDS = MambaPool._NON_TRANSFER_STATE_FIELDS | {
        "transition", "conv_tails"
    }

    @dataclass(frozen=True, kw_only=True)
    class State(MambaPool.State):
        transition: Optional[torch.Tensor] = None
        conv_tails: Optional[list[torch.Tensor]] = None

    @dataclass(frozen=True, kw_only=True)
    class SpeculativeState(MambaPool.SpeculativeState, State):
        pass

    def __init__(self, *, transition=False, conv_tails=False, **kwargs):
        self._allocate_transition = transition
        self._allocate_conv_tails = conv_tails
        # Native backends may transform conv/temporal layouts before _make_state.
        self._pic_state_shape = kwargs["cache_params"].shape
        self._pic_conv_dtype = kwargs["cache_params"].dtype.conv
        self._pic_temporal_dtype = kwargs["cache_params"].dtype.temporal
        self._pic_shape_prefix = (len(kwargs["mamba_layer_ids"]), kwargs["size"] + 1)
        super().__init__(**kwargs)
        side_state = _PICSlotState(self, self.mamba_cache)
        if side_state.tensors:
            self.register_slot_state(side_state)

    def _make_state(self, **state_fields):
        transition = None
        if self._allocate_transition:
            heads = self._pic_state_shape.temporal[0]
            key_dim = self._pic_state_shape.temporal[2]
            transition = torch.zeros(
                self._pic_shape_prefix + (heads, key_dim, key_dim),
                dtype=self._pic_temporal_dtype,
                device=self.device,
            )
        conv_tails = None
        if self._allocate_conv_tails:
            conv_tails = [
                torch.zeros(
                    self._pic_shape_prefix + shape,
                    dtype=self._pic_conv_dtype,
                    device=self.device,
                )
                for shape in self._pic_state_shape.conv
            ]
        return super()._make_state(
            **state_fields, transition=transition, conv_tails=conv_tails
        )

    def get_pic_mamba_pd_entry_indices(self):
        """Entries consumed by native decode; scatter retains every checkpoint."""
        return [
            index
            for index, (name, *_metadata) in enumerate(self._iter_transfer_state_entries())
            if name not in {"transition", "conv_tails"}
        ]

    def iter_persistent_state(self):
        for name in ("conv", "temporal", "transition", "conv_tails"):
            value = getattr(self.mamba_cache, name)
            if value is not None:
                for tensor in value if isinstance(value, list) else [value]:
                    yield name, tensor


class NebulaReqToTokenPool(HybridReqToTokenPool):
    def __init__(self, *, transition=False, conv_tails=False, **kwargs):
        from functools import partial

        self.mamba_pool_cls = partial(NebulaMambaPool, transition=transition, conv_tails=conv_tails)
        super().__init__(**kwargs)


def build_decode_req_pool(*, transition=False, conv_tails=False, **kwargs):
    from functools import partial

    from sglang.srt.disaggregation.decode import HybridMambaDecodeReqToTokenPool

    class NebulaDecodeReqToTokenPool(HybridMambaDecodeReqToTokenPool):
        mamba_pool_cls = staticmethod(partial(NebulaMambaPool, transition=transition, conv_tails=conv_tails))

    return NebulaDecodeReqToTokenPool(**kwargs)
