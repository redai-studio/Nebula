"""MambaPoolHost must preserve PIC per-segment state (transition + conv_tails)
across a device->host->device tier round-trip.

Regression test for the multitier UniCache correctness bug: MambaPoolHost used
to mirror only conv + temporal, silently dropping `transition` (TRANSITION
compose modes) and `conv_tails` (any linear PIC algorithm). A PIC segment demoted to host
and later loaded back would compose on zeroed transition / conv history and
produce wrong output. The device pool treats all four as must-travel
(MambaPool.copy_from / clear_slots), so the host tier must too.

On pre-fix code the transition / conv_tails assertions FAIL (host never stored
them, so the reloaded device slots keep their zeroed values).

Uses a SINGLE MambaPool built in TRANSITION mode (which allocates transition
AND conv_tails AND temporal AND conv) shared across test methods — constructing
more than one MambaPool per process trips `CUDA error: resource already mapped`
in the custom NVLink mem pool, unrelated to this fix.
"""

import unittest

import torch

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from nebula.integrations.sglang.cache.mamba_pool import NebulaMambaPool
from nebula.integrations.sglang.cache.mamba_host_pool import NebulaMambaPoolHost as MambaPoolHost
from sglang.srt.utils import get_device



class TestMambaHostTransitionRoundTrip(unittest.TestCase):
    NUM_LAYERS = 4

    @classmethod
    def setUpClass(cls):
        cls.device = get_device()
        mamba_layers = list(range(cls.NUM_LAYERS))
        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=4096,
            n_groups=16,
            num_heads=32,
            head_dim=128,
            state_size=128,
            conv_kernel=4,
        )
        with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
            cache_params = Mamba2CacheParams(shape=shape, layers=mamba_layers)
        # TRANSITION mode -> allocates transition + conv_tails + temporal + conv.
        cls.device_pool = NebulaMambaPool(
            size=32,
            spec_state_size=0,
            cache_params=cache_params,
            mamba_layer_ids=mamba_layers,
            device=cls.device,
            enable_memory_saver=False,
            speculative_num_draft_tokens=None,
            transition=True, conv_tails=True,
        )
        # Production tier path: page_first layout + kernel io_backend
        # (post-backport default). Direct uses a dedicated stream below, like
        # the production controller; cudaMemcpyBatchAsync rejects the legacy
        # default stream even for temporal/conv.
        cls.host_pool = MambaPoolHost(
            device_pool=cls.device_pool,
            host_to_device_ratio=2.0,
            host_size=0,
            pin_memory=True,
            device="cpu",
            layout="page_first",
        )
        mc = cls.device_pool.mamba_cache
        assert mc.transition is not None, "transition must exist in TRANSITION mode"
        assert mc.conv_tails is not None, "conv_tails must exist for any linear PIC algorithm"

    def _roundtrip(self, io_backend, src_slots, dst_slots, host_slots):
        device_pool, host_pool = self.device_pool, self.host_pool
        mc = device_pool.mamba_cache

        src = torch.tensor(src_slots, dtype=torch.int64, device=self.device)
        # Fill EVERY buffer at src with known random state.
        golden = {}
        for name in ("conv", "temporal", "transition", "conv_tails"):
            t = getattr(mc, name)
            if t is None:
                continue
            tensors = t if isinstance(t, list) else [t]
            saved = []
            for sub in tensors:
                rnd = torch.randn_like(sub[:, src])
                sub[:, src] = rnd
                saved.append(rnd.clone())
            golden[name] = saved

        host_idx = torch.tensor(host_slots, dtype=torch.int64)
        # The direct controller stages both slot-ID vectors on CPU.
        transfer_src = src.cpu() if io_backend == "direct" else src
        host_pool.backup_from_device_all_layer(device_pool, host_idx, transfer_src, io_backend)

        dst = torch.tensor(dst_slots, dtype=torch.int64, device=self.device)
        device_pool.clear_slots(dst)  # dst starts zeroed (esp. transition/conv_tails)
        transfer_dst = dst.cpu() if io_backend == "direct" else dst
        for layer_id in range(self.NUM_LAYERS):
            host_pool.load_to_device_per_layer(
                device_pool, host_idx, transfer_dst, layer_id, io_backend
            )
        torch.cuda.synchronize()

        for name, saved in golden.items():
            t = getattr(mc, name)
            tensors = t if isinstance(t, list) else [t]
            for sub, want in zip(tensors, saved):
                got = sub[:, dst]
                self.assertTrue(
                    torch.equal(got, want),
                    f"[{io_backend}] {name} not preserved across host round-trip "
                    f"(max abs diff {(got.float() - want.float()).abs().max().item()})",
                )

    def test_kernel_roundtrip(self):
        # Production path (post-backport default --hicache-io-backend kernel).
        self._roundtrip("kernel", src_slots=[3, 7], dst_slots=[11, 19], host_slots=[0, 1])

    def test_direct_roundtrip_on_copy_stream(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._roundtrip("direct", src_slots=[3, 7], dst_slots=[11, 19], host_slots=[0, 1])

    def test_partial_load_only_writes_requested_layer_and_slot(self):
        pool, host = self.device_pool, self.host_pool
        tensors = list(pool.iter_persistent_state())
        dst = torch.tensor([11], device=self.device)
        host_idx = torch.tensor([2])
        consumer = torch.cuda.current_stream()
        copy_stream = torch.cuda.Stream()
        for buffer in host.get_hybrid_pool_buffer():
            for layer in range(self.NUM_LAYERS):
                buffer[2, layer].fill_(layer + 1)

        for backend in ("kernel", "direct"):
            transfer_dst = dst.cpu() if backend == "direct" else dst
            for layer in range(self.NUM_LAYERS):
                with self.subTest(backend=backend, layer=layer):
                    # Slot 12 guards the destination. Reload each layer alone
                    # so an eager copy of any sibling layer is observable.
                    for _, tensor in tensors:
                        tensor[:, 11:13].zero_()
                    copy_stream.wait_stream(consumer)
                    with torch.cuda.stream(copy_stream):
                        host.load_to_device_per_layer_physical(
                            pool, host_idx, transfer_dst, layer, backend,
                        )
                        ready = copy_stream.record_event()
                    consumer.wait_event(ready)
                    for name, tensor in tensors:
                        observed = tensor[:, 11:13]
                        expected = torch.zeros_like(observed)
                        expected[layer, 0].fill_(layer + 1)
                        self.assertTrue(torch.equal(observed, expected), name)

    def test_page_buffer_meta_covers_transition_and_conv_tails(self):
        """get_page_buffer_meta (zero-copy storage I/O metadata) must emit pointers
        for transition + conv_tails too, in _iter_page_tensors order. On pre-fix code
        it emitted only temporal + conv, so the reported bytes were < size_per_token
        and the PIC segment's transition/conv_tails silently dropped on storage I/O.
        """
        host_pool = self.host_pool
        ps = host_pool.page_size
        n_pages = 2
        indices = torch.arange(ps * n_pages, dtype=torch.int64)

        ptr_list, elem_list = host_pool.get_page_buffer_meta(indices)

        n_conv = len(host_pool.conv_buffer)
        n_conv_tails = len(host_pool.device_pool.mamba_cache.conv_tails)
        # temporal(1) + conv(n) + transition(1) + conv_tails(n) per page.
        per_page = 1 + n_conv + 1 + n_conv_tails
        self.assertEqual(len(ptr_list), n_pages * per_page)
        self.assertEqual(len(elem_list), n_pages * per_page)
        # Total advertised bytes must equal the full per-token footprint (all four
        # components) — this is what fails if transition/conv_tails are dropped.
        self.assertEqual(sum(elem_list), int(indices.numel()) * host_pool.size_per_token)

    def test_cpu_copy_roundtrip(self):
        """MambaPool.get_cpu_copy / load_cpu_copy (decode-disagg retract offload,
        a device<->CPU path independent of the host tier) must also preserve
        transition + conv_tails. On pre-fix code the offload dropped them, so the
        reloaded dst slots keep their cleared values and these assertions FAIL.
        """
        device_pool = self.device_pool
        mc = device_pool.mamba_cache

        src = torch.tensor([5, 9], dtype=torch.int64, device=self.device)
        golden = {}
        for name in ("conv", "temporal", "transition", "conv_tails"):
            t = getattr(mc, name)
            if t is None:
                continue
            tensors = t if isinstance(t, list) else [t]
            saved = []
            for sub in tensors:
                rnd = torch.randn_like(sub[:, src])
                sub[:, src] = rnd
                saved.append(rnd.clone())
            golden[name] = saved

        cpu_copy = device_pool.get_cpu_copy(src)
        # Native snapshots append registered slot-sibling payloads after conv/temporal.
        self.assertEqual(len(cpu_copy), 3)
        self.assertEqual(len(cpu_copy[2]), 1)
        self.assertEqual(len(cpu_copy[2][0]), 1 + len(mc.conv_tails))

        dst = torch.tensor([13, 21], dtype=torch.int64, device=self.device)
        device_pool.clear_slots(dst)  # dst starts zeroed (esp. transition/conv_tails)
        device_pool.load_cpu_copy(cpu_copy, dst)
        torch.cuda.synchronize()

        for name, saved in golden.items():
            t = getattr(mc, name)
            tensors = t if isinstance(t, list) else [t]
            for sub, want in zip(tensors, saved):
                got = sub[:, dst]
                self.assertTrue(
                    torch.equal(got, want),
                    f"{name} not preserved across CPU offload round-trip "
                    f"(max abs diff {(got.float() - want.float()).abs().max().item()})",
                )


if __name__ == "__main__":
    unittest.main()
