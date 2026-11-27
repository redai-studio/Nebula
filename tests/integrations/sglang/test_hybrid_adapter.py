"""CPU-only coverage of native inheritance and PIC hybrid dispatch/plan gates."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import nebula
from nebula.algorithms import get_algorithm
from nebula.algorithms.hypic import HYPICAlgorithm
from nebula.algorithms.interface import FullAttentionPIC


def _load_classes(path, names, namespace):
    # Load adapter definitions without importing GPU kernels and model runners.
    tree = ast.parse(path.read_text())
    nodes = ast.parse("from __future__ import annotations").body + [
        node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in names
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


class TestHybridAdapter(unittest.TestCase):
    def test_naive_does_not_correct_ring_state_positions(self):
        namespace = {"FullAttentionPIC": FullAttentionPIC}
        plugin = Path(nebula.__file__).parent / "integrations/sglang/attention/hybrid.py"
        _load_classes(plugin, {"HybridLinearPICMixin"}, namespace)
        adapter = namespace["HybridLinearPICMixin"]()
        adapter.linear_attn_backend = SimpleNamespace(pic_state_needs_rope_rerotate=True)
        adapter._init_pic_rope_cache = Mock(side_effect=AssertionError("unexpected RoPE setup"))
        for cache in (None, object()):
            adapter._pic_rope_cos_sin_cache = cache
            self.assertEqual(adapter._pic_linear_rope_kwargs(
                SimpleNamespace(pic_algorithm=get_algorithm("naive"))), {})
        adapter._pic_rope_is_neox, adapter._pic_rope_rotary_dim = True, 64
        from nebula.algorithms.hypic import HYPICSetting
        transition = get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0))
        self.assertFalse(transition.settings.position_correction)
        self.assertIs(adapter._pic_linear_rope_kwargs(
            SimpleNamespace(pic_algorithm=transition))["pic_rope_cos_sin_cache"], cache)

    def test_scatter_state_split_uses_full_attention_recompute_range(self):
        import sys
        import torch
        from nebula.algorithms.hypic import HYPICSetting
        from nebula.integrations.sglang.execution.segment_forward import (
            SegmentForward, SegmentWork, linear_compute_rows, linear_segment_slots,
        )

        namespace = {
            "torch": torch, "linear_compute_rows": linear_compute_rows,
            "linear_segment_slots": linear_segment_slots,
        }
        directory = Path(nebula.__file__).parent / "integrations/sglang/attention"
        _load_classes(directory / "gdn.py", {"GDNPICMixin", "_reuse_workspace"}, namespace)
        _load_classes(directory / "kda.py", {"KDAPICMixin"}, namespace)
        indices = torch.arange(16)
        work = SegmentWork(0, (0, 16), "chunk", True, "compile", 0, 0, 16,
                           tuple(range(16)))
        plan = SegmentForward(indices, indices, indices, [16], [work])
        with patch.dict(sys.modules, {
            "nebula.integrations.sglang.attention.gdn": SimpleNamespace(GDNPICMixin=namespace["GDNPICMixin"]),
        }):
            for name, conv_shape in (("GDN", (10, 4, 3)), ("KDA", (10, 3, 4))):
                adapter = namespace[f"{name}PICMixin"]()
                adapter.forward_metadata = SimpleNamespace(
                    mamba_cache_indices=torch.tensor([9], dtype=torch.int32),
                )
                cache = SimpleNamespace(temporal=torch.empty(10, 1, 2, 2), conv=[torch.empty(conv_shape)])
                adapter.req_to_token_pool = SimpleNamespace(mamba2_layer_cache=lambda _: cache)
                with self.assertRaisesRegex(ValueError, "requires a SegmentForward"):
                    adapter.init_pic_metadata(SimpleNamespace())
                for seam, expected in ((0, 0), (1, 1), (8, 8), (4, 4), (32, 15)):
                    with self.subTest(backend=name, seam=seam):
                        req = SimpleNamespace(
                            pic_hit_segments=[], pic_miss_segments=[(0, 16)],
                            pic_miss_segment_slots={(0, 16): (None, None, 3)},
                            pic_segment_entries={}, uni_used_radix=False,
                        )
                        batch = SimpleNamespace(
                            pic_segment_forward=plan, pic_reqs=[req], batch_size=1,
                            pic_algorithm=HYPICAlgorithm(HYPICSetting(recompute_tokens=seam)),
                        )
                        adapter.init_pic_metadata(batch)
                        self.assertEqual(adapter._pic_compute_cu_seqlens.tolist(),
                                         [0, expected, 16] if expected else [0, 16])
                        self.assertEqual(adapter._pic_compute_persist_src.tolist(), [int(expected > 0)])
                        self.assertEqual(adapter._pic_compute_persist_dst.tolist(), [3])
                        self.assertEqual(adapter._pic_tail_rows.tolist(), [[13, 14, 15]])
                        self.assertEqual(adapter._pic_history_cache_read[0].shape[-1], 3)
                        self.assertEqual(adapter._pic_req_dst_indices_long.tolist(), [9])

    def test_pic_convolution_preserves_both_history_layouts(self):
        import torch
        from nebula.integrations.sglang.attention.conv_tails import capture_conv_tails, gather_conv_history

        namespace = {"torch": torch, "capture_conv_tails": capture_conv_tails,
                     "gather_conv_history": gather_conv_history}
        plugin = Path(nebula.__file__).parent / "integrations/sglang/attention/gdn.py"
        _load_classes(plugin, {"_convolve_pic_qkv"}, namespace)
        mixed_qkv = torch.arange(24).reshape(4, 6).float()
        original = torch.arange(36).reshape(3, 2, 6).float()
        history_slots = torch.tensor([[1, 1], [-1, 1]])
        history_rows = torch.tensor([[-1, 2], [3, -1]])
        backend = SimpleNamespace(
            _pic_phys_seg_cu_seqlens=torch.tensor([0, 4]),
            _pic_phys_seg_lengths=[4], _pic_phys_seg_conv_indices=torch.tensor([0]),
            _pic_tail_rows=torch.empty((0,2), dtype=torch.long),
            _pic_tail_valid=torch.empty((0,2), dtype=torch.bool),
            _pic_compute_persist_dst=torch.empty(0, dtype=torch.long),
            _pic_radix_prefix_slots=torch.tensor([1]),
            _pic_history_cache_read=(history_slots.clamp(min=0), (history_slots >= 0)[:, :, None]),
            _pic_history_offsets=torch.tensor([[0, 1], [0, 1]]),
            _pic_history_input_read=(history_rows.clamp(min=0), (history_rows >= 0)[:, :, None]),
            _pic_req_dst_indices_long=torch.tensor([2]),
            _pic_conv_writeback=(torch.tensor([0]), torch.tensor([2])),
        )
        layer = SimpleNamespace(conv_weights=torch.ones(6, 3), bias=None)
        for layout in ("gdn", "kda"):
            for needs_conv_tails in (False, True):
                with self.subTest(layout=layout, needs_conv_tails=needs_conv_tails):
                    rows = original.clone()
                    pool = rows if layout == "kda" else rows.transpose(1, 2)
                    mamba = SimpleNamespace(
                        conv=[pool], conv_tails=[torch.zeros_like(pool)],
                        transition=torch.ones(3, 1),
                    )
                    backend._pic_phys_seg_has_initial_states = torch.tensor([needs_conv_tails])

                    def depthwise_conv(x, weight, bias, *, conv_states, has_initial_state, **kwargs):
                        torch.testing.assert_close(x, mixed_qkv.T)
                        self.assertTrue(bool(has_initial_state[0]) == needs_conv_tails)
                        if needs_conv_tails:
                            seed = torch.stack((original[1, 0], mixed_qkv[2]))
                            torch.testing.assert_close(conv_states[0], seed.T)
                        conv_states[0] = x[:, -2:]
                        return x

                    kernel = Mock(side_effect=depthwise_conv)
                    batch = SimpleNamespace(batch_size=1, pic_algorithm=SimpleNamespace(
                        settings=SimpleNamespace(needs_conv_tails=needs_conv_tails),
                    ))
                    output = namespace["_convolve_pic_qkv"](
                        backend, mamba, layer, batch, mixed_qkv, kernel,
                        layout=layout, activation="silu",
                    )
                    kernel.assert_called_once()
                    torch.testing.assert_close(output, mixed_qkv)
                    expected = (torch.stack((mixed_qkv[3], original[1, 1])) if needs_conv_tails
                                else mixed_qkv[-2:])
                    torch.testing.assert_close(rows[2], expected)
                    self.assertEqual(mamba.transition[1, 0].item(), float(not needs_conv_tails))

    def test_native_delegation_and_pic_gates(self):
        native = Path(importlib.util.find_spec("sglang").origin).parent
        namespace = {"AttentionBackend": object, "FullAttentionPIC": FullAttentionPIC,
                     "check_cuda_graph_backend": lambda *args: False,
                     "Phase": SimpleNamespace(PREFILL=object()),
                     "Backend": SimpleNamespace(BREAKABLE=object(), FULL=object())}
        plugin = Path(nebula.__file__).parent / "integrations/sglang/attention/hybrid.py"
        _load_classes(plugin, {"HybridLinearPICMixin"}, namespace)
        _load_classes(native / "srt/layers/attention/hybrid_linear_attn_backend.py",
                      {"HybridLinearAttnBackend"}, namespace)
        _load_classes(plugin, {"NebulaHybridLinearAttnBackend"}, namespace)
        adapter_cls = namespace["NebulaHybridLinearAttnBackend"]
        native_cls = namespace["HybridLinearAttnBackend"]
        full = SimpleNamespace(token_to_kv_pool=object(), req_to_token_pool=object(),
                               needs_cpu_seq_lens=False, kv_index_translator=object(),
                               init_forward_metadata=Mock(), forward_extend=Mock())
        linear = SimpleNamespace(needs_cpu_seq_lens=True,
                                 init_forward_metadata=Mock(), forward_extend=Mock(),
                                 init_pic_metadata=Mock(),
                                 forward_extend_hypic=Mock(), forward_extend_naive=Mock())
        runner = object()
        adapter = adapter_cls(full, linear, [2], model_runner=runner)
        self.assertIsInstance(adapter, native_cls)
        self.assertIs(adapter._model_runner, runner)
        self.assertTrue(adapter.needs_cpu_seq_lens)
        adapter._pic_linear_rope_kwargs = Mock(return_value={})
        adapter._pic_segment_full_backend = SimpleNamespace(forward_extend=Mock())
        segmented = SimpleNamespace(pic_segment_forward=object())
        self.assertTrue(adapter.can_run_prefill_cuda_graph(segmented))
        with patch.dict(namespace, check_cuda_graph_backend=lambda phase, backend: True):
            self.assertFalse(adapter.can_run_prefill_cuda_graph(segmented))
        adapter.use_captured_forward_metadata_for_breakable_cuda_graph = True
        self.assertFalse(adapter.can_run_prefill_cuda_graph(segmented))
        self.assertTrue(adapter.can_run_prefill_cuda_graph(SimpleNamespace()))
        layer = SimpleNamespace(layer_id=2, rotary_emb=object())
        values = [object() for _ in range(6)]
        q, k, v, mixed, a, b = values
        for name in ("naive", "hypic"):
            settings = get_algorithm(name).settings
            batch = SimpleNamespace(
                pic_algorithm=SimpleNamespace(name="custom", settings=settings),
                pic_segment_forward=object(),
            )
            expected = getattr(linear, f"forward_extend_{name}")
            adapter._pic_linear_metadata_ready = False
            linear.init_pic_metadata.reset_mock()
            for _ in range(2):
                output = adapter.forward_extend(None, batch, False, *values, layer_id=9)
                self.assertIs(output, expected.return_value)
                expected.assert_called_with(layer=None, forward_batch=batch, q=q, k=k, v=v,
                                            mixed_qkv=mixed, a=a, b=b, layer_id=9)
            linear.init_pic_metadata.assert_called_once_with(batch)
            expected_full = adapter._pic_segment_full_backend.forward_extend
            self.assertIs(adapter.forward_extend(layer, batch, False, *values),
                          expected_full.return_value)
            expected_full.assert_called_with(q, k, v, layer, batch, False)

            batch.pic_segment_forward = None
            with self.assertRaisesRegex(ValueError, "requires a SegmentForward"):
                adapter.forward_extend(layer, batch, False, *values)
            with self.assertRaisesRegex(ValueError, "requires a SegmentForward"):
                adapter.forward_extend(None, batch, False, *values, layer_id=9)

        unsupported = SimpleNamespace(
            pic_algorithm=SimpleNamespace(settings=SimpleNamespace(compose=None)),
            pic_segment_forward=object(),
        )
        with self.assertRaisesRegex(ValueError, "Unsupported linear PIC composition"):
            adapter.forward_extend(None, unsupported, False, *values, layer_id=9)

        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_draft_extend_v2=lambda: False))
        adapter.init_forward_metadata(batch)
        full.init_forward_metadata.assert_called_once_with(batch)
        linear.init_forward_metadata.assert_called_once_with(batch)
        self.assertIs(adapter.forward_extend(None, batch, False, *values, layer_id=2),
                      full.forward_extend.return_value)
        full.forward_extend.assert_called_once_with(q, k, v, None, batch, False, layer_id=2)
        self.assertIs(adapter.forward_extend(None, batch, False, *values, layer_id=9),
                      linear.forward_extend.return_value)
        linear.forward_extend.assert_called_once_with(q=q, k=k, v=v, layer=None,
            forward_batch=batch, save_kv_cache=False, mixed_qkv=mixed, a=a, b=b, layer_id=9)
