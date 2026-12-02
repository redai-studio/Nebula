"""PIC host layout and async copies over SGLang's native host ownership."""

import torch

from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost


class NebulaMambaPoolHost(MambaPoolHost):
    def __init__(self, device_pool, host_to_device_ratio, host_size, **kwargs):
        if kwargs.get("layout", "layer_first") not in ("page_first", "page_first_direct"):
            raise ValueError("Unsupported Mamba host layout")
        self._pic_extra_tensors = [
            tensor for name, tensor in device_pool.iter_persistent_state()
            if name not in ("conv", "temporal")
        ]
        (info,) = device_pool.get_device_pool_infos()
        super().__init__(
            info.buffer_info, host_to_device_ratio, host_size,
            device_capacity=kwargs.pop("device_capacity", device_pool.size), **kwargs,
        )
        self.device_pool = device_pool
        self._pic_extra_ptrs = [
            torch.tensor([layer.data_ptr() for layer in tensor],
                         dtype=torch.uint64, device=tensor.device)
            for tensor in self._pic_extra_tensors
        ]

    def init_kv_buffer(self):
        # Keep every field page-first so NIXL's common layer stride stays valid.
        side_tensors = self.slot_state_device_tensors
        if (len(side_tensors) != len(self._pic_extra_tensors) * self.num_mamba_layers
                or any(tensor.shape[0] != self.num_mamba_layers for tensor in self._pic_extra_tensors)):
            raise ValueError("PIC packed host layout requires matching target checkpoint layers")
        self.slot_state_device_tensors = ()
        buffers = super().init_kv_buffer()
        self.slot_state_device_tensors = side_tensors
        allocate = ALLOC_MEMORY_FUNCS[self._buffer_device.type]
        self._pic_extra_buffers = [
            allocate(
                (self.size, self.num_mamba_layers, *tensor.shape[2:]),
                dtype=tensor.dtype, device=self.device, pin_memory=self.pin_memory,
                allocator=self.allocator,
                registration_granularity_bytes=self.num_mamba_layers * tensor[0, 0].nbytes,
            )
            for tensor in self._pic_extra_tensors
        ]
        self.slot_state_buffers = [
            buffer[:, layer] for buffer in self._pic_extra_buffers
            for layer in range(self.num_mamba_layers)
        ]
        return [*buffers, *self._pic_extra_buffers]

    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io_backend="kernel",
        *, is_draft=False,
    ):
        super().load_to_device_per_layer(
            device_pool, host_indices, device_indices, layer_id, io_backend,
            is_draft=is_draft,
        )
        self._transfer_slot_states(host_indices, device_indices, to_device=True, layer_id=layer_id)

    def _transfer_slot_states(self, host_indices, device_indices, *, to_device, layer_id=None):
        # The native layer-zero hook has no layer ID. PIC rows travel with
        # their own conv/temporal layer, before its completion event.
        if to_device and layer_id is None:
            return
        # Packed siblings use native JIT kernels even for the direct backend.
        if not self._pic_extra_tensors:
            return
        device = self._pic_extra_tensors[0].device
        host_indices = host_indices.to(device, non_blocking=True)
        device_indices = device_indices.to(device, non_blocking=True)
        for tensor, buffer, pointers in zip(
            self._pic_extra_tensors, self._pic_extra_buffers, self._pic_extra_ptrs,
            strict=True,
        ):
            if to_device:
                self._copy_tensor_pf_lf(
                    buffer, tensor[layer_id], host_indices, device_indices,
                    layer_id, self.num_mamba_layers, "kernel",
                )
            else:
                self._copy_tensor_all_layers_lf_pf(
                    tensor, buffer, device_indices, host_indices,
                    self.num_mamba_layers, "kernel", pointers,
                )

    def host_state_buf_infos(self):
        buffers = [*self.conv_buffer, self.temporal_buffer, *self._pic_extra_buffers]
        infos = []
        for buffer in buffers:
            for layer in range(self.num_mamba_layers):
                item_len = buffer[0, layer].nbytes
                infos.append((buffer.data_ptr() + layer * item_len, item_len))
        return infos

    def get_hybrid_pool_buffer(self):
        return [self.temporal_buffer, *self.conv_buffer, *self._pic_extra_buffers]

    def get_page_buffer_meta(self, indices):
        if len(indices) % self.page_size:
            raise ValueError("Mamba host indices must contain complete pages")
        pages = [(buffer.data_ptr(), buffer[0].nbytes) for buffer in self.get_hybrid_pool_buffer()]
        pointers, lengths = [], []
        for index in indices.tolist()[::self.page_size]:
            for base, slot_bytes in pages:
                pointers.append(base + index * slot_bytes)
                lengths.append(self.page_size * slot_bytes)
        return pointers, lengths
