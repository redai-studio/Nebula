"""MambaPoolHost.host_state_buf_infos() must be element-by-element aligned to
the DEVICE MambaPool flat state-buffer list (invariant inv-6).

The NIXL host-src mamba transfer builds descriptors from a FLAT list of
(ptr, item_len) per (subtensor x layer). The device side produces this via
MambaPool.get_contiguous_buf_infos() (== HybridReqToTokenPool.get_state_buf_infos,
which just delegates to it), iterating `vars(self.mamba_cache)` in field order
conv -> temporal -> transition -> conv_tails, each flattened x num_mamba_layers.

If the host flat list's element order or per-element item_len does NOT exactly
match the device flat list, a host-src transfer scatters bytes into the WRONG
remote slots -> silent corruption. A hand-ordered host build (e.g. temporal
first) would diverge from the device's conv-first vars() order; because conv and
temporal slots have different nbytes, the per-index item_len comparison below
catches that regression.

Uses a SINGLE TRANSITION-mode MambaPool (allocates all four subtensors) shared
across methods, mirroring test_mamba_host_transition_roundtrip.py — constructing
more than one MambaPool per process trips CUDA "resource already mapped".
"""

import unittest


from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from nebula.integrations.sglang.cache.mamba_pool import NebulaMambaPool
from nebula.integrations.sglang.cache.mamba_host_pool import NebulaMambaPoolHost as MambaPoolHost
from sglang.srt.utils import get_device



class TestHostStateBufInfosAlign(unittest.TestCase):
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

    def _expected_field_and_item_lens(self):
        """Independently rebuild the device flat list as (field_name, item_len)
        entries by mirroring get_contiguous_buf_infos' documented iteration, so
        we can assert the SAME field at each index (not just item_len)."""
        mc = self.device_pool.mamba_cache
        expected = []
        for field in vars(mc):
            if field in ("intermediate_ssm", "intermediate_conv_window"):
                continue
            value = getattr(mc, field)
            if value is None:
                continue
            subs = value if isinstance(value, list) else [value]
            for sub in subs:
                for layer in range(self.NUM_LAYERS):
                    expected.append((field, sub[layer][0].nbytes))
        return expected

    def test_structure_matches_device(self):
        # Device reference: get_contiguous_buf_infos is what get_state_buf_infos
        # delegates to (HybridReqToTokenPool.get_state_buf_infos), so the send
        # path consumes exactly this flat list.
        dev_ptrs, _dev_lens, dev_item_lens = (
            self.device_pool.get_contiguous_buf_infos()
        )
        expected = self._expected_field_and_item_lens()

        # Sanity: our independent rebuild matches the device method's item_lens.
        self.assertEqual(
            dev_item_lens,
            [il for _, il in expected],
            "test's device-order rebuild diverged from get_contiguous_buf_infos",
        )

        host_infos = self.host_pool.host_state_buf_infos()

        # SAME length.
        self.assertEqual(len(host_infos), len(expected))
        self.assertEqual(len(host_infos), len(dev_item_lens))

        # conv-first: index 0 must be a conv element (catches a temporal-first
        # hand-ordered host build).
        self.assertEqual(expected[0][0], "conv")

        # SAME field per index + SAME per-index item_len.
        for i, ((field, exp_item_len), (host_ptr, host_item_len)) in enumerate(
            zip(expected, host_infos)
        ):
            self.assertEqual(
                host_item_len,
                exp_item_len,
                f"item_len mismatch at index {i} (device field={field}): "
                f"host={host_item_len} device={exp_item_len} — host flat list "
                f"is not aligned to device vars() order (inv-6)",
            )
            self.assertEqual(host_item_len, dev_item_lens[i])
            # Ptr VALUES differ (host buffers vs device buffers) but must be real.
            self.assertGreater(host_ptr, 0)
            self.assertNotEqual(host_ptr, dev_ptrs[i])


if __name__ == "__main__":
    unittest.main()
