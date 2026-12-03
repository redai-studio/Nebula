"""Exercise the plugin boundary without importing CUDA/Torch runtime modules."""

import ast
import importlib.util
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import nebula
from nebula.algorithms.epic import EPICSetting


NATIVE_ROOT = Path(importlib.util.find_spec("sglang").origin).parent
NATIVE = ast.parse(
    (NATIVE_ROOT / "srt/layers/attention/flashattention_backend.py").read_text()
)
PLUGIN = ast.parse(
    (
        Path(nebula.__file__).parent
        / "integrations/sglang/attention/flashattention.py"
    ).read_text()
)


def named(tree, name):
    return next(node for node in tree.body if getattr(node, "name", None) == name)


class NativeBackend:
    use_captured_forward_metadata_for_breakable_cuda_graph = False

    def init_forward_metadata_out_graph(self, batch, in_capture=False):
        self.events.append(("graph", batch, in_capture))

    def init_forward_metadata(self, batch):
        self.forward_metadata = namespace["FlashAttentionMetadata"]()
        self.forward_metadata.page_table = "encoder/strided table"
        self.events.append("native")

    def forward_extend(self, *args, **kwargs):
        return args, kwargs


namespace = {
    "dataclass": dataclass, "field": field, "EPICSetting": EPICSetting,
    "NativeFlashAttentionBackend": NativeBackend,
}
exec(
    compile(
        ast.Module(
            body=[
                *ast.parse("from __future__ import annotations").body,
                named(NATIVE, "FlashAttentionMetadata"),
                named(PLUGIN, "FlashAttentionPICMetadata"),
                named(PLUGIN, "FlashAttentionPICMixin"),
                named(PLUGIN, "FlashAttentionPICBackend"),
            ],
            type_ignores=[],
        ),
        "<flashattention-boundary>",
        "exec",
    ),
    namespace,
)
Backend = namespace["FlashAttentionPICBackend"]


class FlashAttentionPluginBoundaryTest(unittest.TestCase):
    def test_selected_row_cutoffs_share_kv_across_groups(self):
        import torch
        from nebula.integrations.sglang.attention.selected_prefix import build_selected_prefix

        slots = torch.arange(8192)
        groups = [(0, 62, 0, 64), (62, 64, 0, 660), (64, 1025, 0, 7641)]
        ends, cu_q, cu_k, used = build_selected_prefix(groups, {0: slots}, enable_row_cutoff=True).row_cutoff
        self.assertEqual(ends.tolist(), [*range(3, 65), 659, 660, *range(6681, 7642)])
        self.assertEqual(cu_q.tolist(), [*range(0, 1025, 64), 1025])
        self.assertEqual(cu_k.tolist(), [0] * 17 + [8192])
        self.assertEqual(used.tolist(), ends[cu_q[1:].long() - 1].tolist())
        self.assertTrue(all(t.dtype == torch.int32 and t.is_contiguous() for t in (ends, cu_q, cu_k, used)))
        for candidates, contexts in ((groups[:1], {0: slots}), (groups, {0: slots, 1: slots}),
                                    (groups, {0: slots[:8000]}), ([(0, 1024, 0, 1800), (1024, 1025, 0, 1100)], {0: slots})):
            self.assertIsNone(build_selected_prefix(candidates, contexts, enable_row_cutoff=True).row_cutoff)
        self.assertIsNone(build_selected_prefix(groups, {0: slots}).row_cutoff)

    def test_dual_cutoff_preserves_both_softmax_partitions(self):
        import sys
        import torch
        from nebula.integrations.sglang.attention.selected_prefix import _attend_row_cutoff, _row_cutoff_layout

        # Two discontinuous Q groups. The first group starts at zero and has an empty prefix.
        layout = _row_cutoff_layout([1, 3, 6, 8], 8, "cpu", split_counts=[2, 2])
        self.assertEqual([t.tolist() for t in layout], [
            [0, 0, 5, 5, 1, 3, 1, 3], [0, 2, 4, 6, 8], [0, 0, 0, 5, 8], [0, 5, 3, 3]])
        q = torch.arange(4, dtype=torch.bfloat16).view(4, 1, 1)
        slots = torch.arange(8)
        kv = slots.to(q.dtype).view(8, 1, 1)
        empty = torch.tensor([True, True, False, False])
        partials = torch.arange(8, dtype=q.dtype).view(8, 1, 1)
        lse = torch.arange(8, dtype=torch.float32).view(1, 8)
        op = Mock(return_value=(partials, lse))
        merge = Mock(side_effect=lambda prefix, lp, tail, lt: (prefix + tail, None))
        target = torch.empty_like(q)
        extension = SimpleNamespace(merge_state_v2=merge)
        with patch("nebula.integrations.sglang.attention.indexed_fp8.prepare_fp8_qkv",
                   return_value=((q, kv, kv), [torch.ones(1)] * 3)), patch.dict(sys.modules, {"sgl_kernel": extension}):
            result = _attend_row_cutoff(op, q, kv, kv, slots, layout, 0.125, target, empty)
        self.assertIs(result, target)
        torch.testing.assert_close(op.call_args.args[0], q.repeat(2, 1, 1))
        self.assertIs(op.call_args.args[1], kv)
        self.assertIs(op.call_args.args[2], kv)
        prefix, lp, tail, lt = merge.call_args.args
        self.assertEqual(prefix.flatten().tolist(), [0, 0, 2, 3])
        self.assertEqual(lp.flatten().tolist(), [float("-inf"), float("-inf"), 2, 3])
        self.assertEqual(lt.flatten().tolist(), [4, 5, 6, 7])
        torch.testing.assert_close(result, prefix + tail)

    def test_selected_row_cutoff_dispatch_preserves_output_tail(self):
        import sys
        import torch
        from nebula.integrations.sglang.attention.selected_prefix import attend_selected_prefix, build_selected_prefix

        plan = build_selected_prefix([(0, 1024, 0, 8192)], {0: torch.arange(8192)}, enable_row_cutoff=True)
        q = torch.empty((1024, 32, 128), dtype=torch.bfloat16)
        kv = torch.empty((8192, 4, 128), dtype=q.dtype)
        storage = torch.zeros((1025, 32, 128), dtype=q.dtype)
        scales = tuple(torch.tensor([v]) for v in (1., 2., 3.))
        layer = SimpleNamespace(scaling=0.125, logit_cap=0.)
        kernel = Mock(side_effect=lambda *args: (args[-1].fill_(1), None))
        varlen = Mock(side_effect=lambda **kw: (torch.zeros_like(kw["q"]), torch.zeros((32, len(kw["q"])))))
        native = SimpleNamespace(merge_state_v2=lambda left, *args: (left, None))
        with patch("nebula.integrations.sglang.attention.indexed_fp8.prepare_fp8_qkv",
                   return_value=((q, kv, kv), scales)) as prepare, patch.dict(sys.modules, {"sgl_kernel": native}):
            out = storage[:-1]
            self.assertIs(attend_selected_prefix(None, plan, q, kv, kv, layer, 0, out,
                                                 row_cutoff=kernel, row_cutoff_fp8=True), out)
            self.assertTrue(torch.all(out == 1) and torch.all(storage[-1] == 0))
            self.assertTrue(torch.equal(prepare.call_args.args[3], plan.prefix_table.flatten().long()))
            ends, cq, ck, used = plan.row_cutoff
            passed = kernel.call_args.args
            self.assertTrue(all(actual is expected for actual, expected in zip(passed[:7], (q, kv, kv, cq, ck, used, ends))))
            self.assertEqual(passed[7].shape, (16, 4))
            self.assertEqual(passed[10:13], (64, layer.scaling, 1))
            varlen.assert_not_called()
            strided_q = torch.empty((1024, 32, 129), dtype=q.dtype)[:, :, :128]
            for queries, target, splits, op in ((q, out, 2, kernel), (q, out, 0, None),
                                                (strided_q, out, 0, kernel), (q, strided_q, 0, kernel)):
                attend_selected_prefix(None, plan, queries, kv, kv, layer, splits, target, varlen_flash=varlen, row_cutoff=op)
            self.assertEqual(varlen.call_count, 8)
            kernel.assert_called_once()

    def test_bf16_selected_rows_use_physical_slot_order_without_bitmap_or_descales(self):
        import torch
        from nebula.integrations.sglang.attention.selected_prefix import attend_selected_prefix, build_selected_prefix

        for rows, width in ((153, 984), (320, 2048)):
            with self.subTest(rows=rows, width=width):
                slots = torch.arange(width - 1, -1, -1)
                groups = [(0, rows, 0, width)]
                plan = build_selected_prefix(groups, {0: slots}, enable_bf16_cutoff=True)
                self.assertIsNone(build_selected_prefix(groups, {0: slots}, enable_row_cutoff=True).row_cutoff)
                self.assertIsNone(build_selected_prefix(groups, {0: slots, 1: slots}, enable_bf16_cutoff=True).row_cutoff)
                q = torch.empty((rows, 32, 128), dtype=torch.bfloat16)
                keys = torch.arange(width, dtype=q.dtype)[:, None, None].expand(-1, 4, 128).contiguous()
                values = -keys
                storage = torch.zeros((rows + 1, 32, 128), dtype=q.dtype)
                out = storage[:-1]
                kernel = Mock(side_effect=lambda *args: (args[-1].fill_(1), None))
                result = attend_selected_prefix(None, plan, q, keys, values, SimpleNamespace(scaling=0.125), 1, out,
                                                row_cutoff=kernel)
                self.assertIs(result, out)
                self.assertTrue(torch.all(out == 1) and torch.all(storage[-1] == 0))
                args = kernel.call_args.args
                self.assertIs(args[0], q)
                self.assertTrue(torch.equal(args[1], keys[slots]) and torch.equal(args[2], values[slots]))
                self.assertEqual(args[6].tolist(), list(range(width - rows + 1, width + 1)))
                self.assertEqual(args[7:10], (None, None, None))
        for rows, width in ((319, 2048), (320, 2047), (1024, 8192)):
            self.assertIsNone(build_selected_prefix([(0, rows, 0, width)], {0: torch.arange(width)},
                                                    enable_bf16_cutoff=True).row_cutoff)

    def test_stock_fa3_preserves_selected_positions_in_padded_fallback(self):
        import sys
        import torch
        from nebula.integrations.sglang.attention.selected_prefix import attend_selected_prefix, build_selected_prefix

        slots = torch.arange(6)
        plan = build_selected_prefix([(0, 1, 0, 2), (1, 2, 0, 4)], {0: slots}, split_row_cutoff=True)
        q = torch.tensor([1., 2.], dtype=torch.bfloat16).view(2, 1, 1)
        kv = slots.to(q.dtype).view(6, 1, 1)
        flash = Mock(side_effect=lambda **kwargs: (kwargs["q"], torch.zeros(1, len(kwargs["q"]))))
        merge = Mock(side_effect=lambda prefix, lp, tail, lt: (prefix + tail, None))
        with patch.dict(sys.modules, {"sgl_kernel": SimpleNamespace(merge_state_v2=merge)}):
            output = attend_selected_prefix(
                flash, plan, q, kv, kv, SimpleNamespace(scaling=1., logit_cap=0.), 1, None,
            )
        prefix, tail = (call.kwargs for call in flash.call_args_list)
        self.assertFalse(prefix["causal"])
        self.assertTrue(tail["causal"])
        self.assertEqual(tail["q"].flatten().tolist(), [1., 0., 2.])
        self.assertEqual(tail["page_table"].tolist(), [[1, 2, 3]])
        torch.testing.assert_close(output, 2 * q)

    def test_bf16_bitmap_tail_keeps_stock_prefix_and_exact_query_bounds(self):
        import sys
        import torch
        from nebula.integrations.sglang.attention.selected_prefix import attend_selected_prefix, build_selected_prefix

        slots = torch.tensor([5, 3, 4, 1, 0, 2])
        plan = build_selected_prefix([(0, 1, 0, 2), (1, 2, 0, 4)], {0: slots}, split_row_cutoff=True)
        q = torch.tensor([1., 2.], dtype=torch.bfloat16).view(2, 1, 1)
        kv = torch.arange(6, dtype=q.dtype).view(6, 1, 1)
        lse = torch.zeros(1, 2)
        flash = Mock(return_value=(q, lse))
        bitmap = Mock(return_value=(q, lse))
        merge = Mock(side_effect=lambda prefix, lp, tail, lt: (prefix + tail, None))
        with patch.dict(sys.modules, {"sgl_kernel": SimpleNamespace(merge_state_v2=merge)}):
            output = attend_selected_prefix(
                flash, plan, q, kv, kv, SimpleNamespace(scaling=1., logit_cap=0.), 1, None,
                bitmap_tail=bitmap,
            )
        flash.assert_called_once()
        self.assertFalse(flash.call_args.kwargs["causal"])
        bitmap.assert_called_once()
        query, keys, values, cu_q, used, table, mask, max_q, max_k, scale = bitmap.call_args.args
        self.assertIs(query, q)
        torch.testing.assert_close(keys, kv.unsqueeze(1))
        torch.testing.assert_close(values, kv.unsqueeze(1))
        self.assertEqual(cu_q.tolist(), [0, 2])
        self.assertEqual(used.tolist(), [3])
        self.assertEqual(table.tolist(), [[3, 4, 1]])
        self.assertEqual(mask[:, 0].tolist(), [[1, 0, 0, 0], [3, 1, 0, 0]])
        self.assertEqual((max_q, max_k, scale), (2, 3, 1.))
        torch.testing.assert_close(output, 2 * q)

    def test_checkpoint_row_cutoff_quantizes_selected_queries_and_writes_static_output(self):
        import torch
        from nebula.integrations.sglang.attention.selected_prefix import _row_cutoff_layout, attend_checkpoint_selected

        # Two Q groups share one complete context, including the cached prefix.
        slots = torch.arange(79, -1, -1)
        q = torch.arange(70, dtype=torch.bfloat16)[:, None, None].expand(-1, 32, 128)
        rows = torch.arange(70)[torch.arange(70) % 14 != 0]
        keys = torch.empty((len(slots), 4, 128), dtype=q.dtype)
        values = torch.empty_like(keys)
        ends = (rows + 11).tolist()
        layout = _row_cutoff_layout(ends, len(slots), q.device)
        scales = [torch.tensor(1.)] * 3
        storage = torch.full((len(q) + 1, 32, 128), -3., dtype=q.dtype)
        out = storage[:-1]
        kernel = Mock(side_effect=lambda *args: (args[0] + 1, None))
        with patch("nebula.integrations.sglang.attention.indexed_fp8.prepare_fp8_qkv",
                   side_effect=lambda packed, k, v, indices: ((packed, k, v), scales)) as prepare:
            result = attend_checkpoint_selected(kernel, q, keys, values, slots, rows, layout, 0.125, out)
        self.assertIs(result, out)
        packed, k, v, indices = prepare.call_args.args
        torch.testing.assert_close(packed, q[rows])
        self.assertIs(k, keys)
        self.assertIs(v, values)
        torch.testing.assert_close(indices, slots)
        cu_q, cu_k, used, actual_ends = kernel.call_args.args[3:7]
        self.assertEqual((cu_q.tolist(), cu_k.tolist(), used.tolist(), actual_ends.tolist()),
                         ([0, 64, 65], [0, 0, 80], [ends[63], ends[64]], ends))
        expected = torch.zeros_like(q)
        expected[rows] = q[rows] + 1
        torch.testing.assert_close(out, expected)
        self.assertTrue((storage[-1] == -3).all())

    def test_native_metadata_stays_independent_in_allocation_paths(self):
        native = named(NATIVE, "FlashAttentionBackend")
        factories = [
            node.func
            for node in ast.walk(native)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "FlashAttentionMetadata"
        ]
        self.assertGreater(len(factories), 0)
        self.assertFalse(
            any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "metadata_cls"
                for node in ast.walk(native)
            )
        )
        metadata = namespace["FlashAttentionPICMetadata"]()
        self.assertNotIsInstance(metadata, namespace["FlashAttentionMetadata"])
        self.assertIsNone(metadata.pic_redknot_zoff)
        self.assertTrue(
            all(
                not field.name.startswith("pic_")
                for field in fields(namespace["FlashAttentionMetadata"])
            )
        )

    def test_only_virtual_prefill_builds_pic_metadata(self):
        backend = Backend.__new__(Backend)
        backend.use_mla = True
        backend.events = []
        backend._init_segment_metadata = lambda batch, meta, device: (
            backend.events.append((meta, device))
        )
        native = SimpleNamespace(
            pic_algorithm=object(),
            forward_mode=SimpleNamespace(is_extend_or_draft_extend_or_mixed=lambda **kwargs: True),
            seq_lens=SimpleNamespace(device="cpu"),
        )
        backend.init_forward_metadata(native)
        self.assertEqual(backend.events, ["native"])
        self.assertIsNone(backend.pic_forward_metadata)
        native_metadata = backend.forward_metadata
        self.assertEqual(native_metadata.page_table, "encoder/strided table")

        segment = SimpleNamespace(pic_algorithm=object(), pic_segment_forward=object(),
                                  seq_lens=SimpleNamespace(device="cpu"))
        backend.init_forward_metadata(segment)
        self.assertEqual(backend.events, ["native", (backend.pic_forward_metadata, "cpu")])
        self.assertIs(backend.forward_metadata, native_metadata)
        self.assertIsNot(backend.pic_forward_metadata, native_metadata)

    def test_forward_gates_and_native_argument_forwarding(self):
        backend = Backend.__new__(Backend)
        backend.pic_forward_metadata = object()
        backend._prepare_pic_mla_kv = Mock()
        backend._forward_extend_pic_gqa = lambda *args: "gqa"
        backend._forward_extend_pic_mla = lambda *args: "mla"
        for mla in (False, True):
            for segment in (None, object()):
                for algorithm in (None, object()):
                    for save in (False, True):
                        with self.subTest(mla=mla, segment=segment, algorithm=algorithm, save=save):
                            backend.use_mla = mla
                            batch = SimpleNamespace(pic_segment_forward=segment, pic_algorithm=algorithm)
                            args = ("q", "k", "v", "layer", batch, save)
                            kwargs = dict(q_rope="qr", k_rope="kr", sinks="sink")
                            result = backend.forward_extend(*args, **kwargs)
                            expected = (args, kwargs)
                            if segment is not None and algorithm is not None:
                                if not mla:
                                    expected = "gqa"
                                elif not save:
                                    expected = "mla"
                            self.assertEqual(result, expected)
        backend._prepare_pic_mla_kv.assert_not_called()

    def test_body_graph_uses_live_pic_metadata_but_static_graphs_stay_disabled(self):
        backend = Backend.__new__(Backend)
        for graph_backend in ("breakable", "full", "tc_piecewise"):
            namespace.update(Phase=SimpleNamespace(PREFILL="prefill"),
                Backend=SimpleNamespace(FULL="full", TC_PIECEWISE="tc_piecewise", BREAKABLE="breakable"),
                check_cuda_graph_backend=lambda *args: args[-1] == graph_backend)
            for captured_metadata in (False, True):
                backend.use_captured_forward_metadata_for_breakable_cuda_graph = captured_metadata
                for mla in (False, True):
                    backend.use_mla = mla
                    for tbo in (False, True):
                        for kind in (None, "range", "token", "head"):
                            batch = SimpleNamespace(pic_segment_forward=object(), can_run_tbo=tbo,
                                pic_algorithm=SimpleNamespace(settings=SimpleNamespace(correction_kind=kind)))
                            with self.subTest(graph_backend=graph_backend, captured_metadata=captured_metadata,
                                              mla=mla, tbo=tbo, kind=kind):
                                expected = not (graph_backend == "full" or captured_metadata or kind == "head"
                                                or kind == "token" and (mla or graph_backend != "breakable")
                                                or mla and (graph_backend == "tc_piecewise" or tbo))
                                self.assertEqual(backend.can_run_prefill_cuda_graph(batch), expected)
                                if kind == "token":
                                    batch.pic_token_selection = object()
                                    self.assertEqual(backend.can_run_prefill_cuda_graph(batch), expected)
                self.assertTrue(backend.can_run_prefill_cuda_graph(SimpleNamespace()))

    def test_graph_capture_and_replay_release_the_eager_plan(self):
        backend = Backend.__new__(Backend)
        backend.events = []
        batch = object()
        for in_capture in (True, False):
            backend.pic_forward_metadata = object()
            backend.init_forward_metadata_out_graph(batch, in_capture=in_capture)
            self.assertIsNone(backend.pic_forward_metadata)
            self.assertEqual(backend.events[-1], ("graph", batch, in_capture))

    def test_segment_attention_preserves_native_split_policy(self):
        backend = Backend.__new__(Backend)
        backend.flash_attn_varlen_func = Mock(return_value="output")
        layer = SimpleNamespace(scaling=0.5, logit_cap=0.0)
        meta = SimpleNamespace(pic_dense_q_index=None, pic_page_table=None,
            pic_k_gather_index=slice(None), pic_cu_seqlens_q=[0, 1],
            pic_cu_seqlens_k=[0, 1], pic_max_seqlen_q=1, pic_max_seqlen_k=1)
        for splits in (0, 1):
            backend.num_splits = splits
            self.assertEqual(backend._pic_attention("q", ["k"], ["v"], layer, meta), "output")
            self.assertEqual(backend.flash_attn_varlen_func.call_args.kwargs["num_splits"], splits)

    def test_epic_fp8_keeps_first_two_layers_and_one_causal_late_call(self):
        class EPICSetting:
            dummy_tokens, dummy_content = 0, None

        q = MagicMock(shape=(1024, 4096), dtype="bf16", is_cuda=True)
        q.view.return_value = MagicMock(shape=(1024, 32, 128))
        kbuf = MagicMock(ndim=3, dtype="bf16", is_cuda=True)
        kbuf.stride.return_value = 1
        kbuf.__getitem__.return_value = MagicMock(shape=(8192, 4, 128))
        fp8 = tuple(MagicMock() for _ in range(3))
        prepare = Mock(return_value=(fp8, tuple(MagicMock() for _ in range(3))))
        backend = Backend.__new__(Backend)
        backend.num_splits, backend.has_swa = 1, False
        backend.req_to_token_pool = SimpleNamespace()
        backend.token_to_kv_pool = SimpleNamespace(get_kv_buffer=lambda _: (kbuf, kbuf))
        backend.flash_attn_with_kvcache = Mock()
        backend.flash_attn_varlen_func = Mock()
        meta = backend.pic_forward_metadata = namespace["FlashAttentionPICMetadata"]()
        meta.pic_gqa_page_table, meta.pic_cu_seqlens_q = object(), Mock()
        meta.pic_cu_seqlens_q.numel.return_value = 4
        meta.pic_cu_seqlens_k, meta.pic_cache_seqlens = object(), object()
        meta.pic_max_seqlen_q = 512
        meta.pic_kv_gather_slots = Mock()
        meta.pic_kv_gather_slots.numel.return_value = 8192
        batch = SimpleNamespace(batch_size=1, pic_algorithm=SimpleNamespace(settings=EPICSetting()))
        layer = SimpleNamespace(layer_id=0, head_dim=128, v_head_dim=128,
            tp_q_head_num=32, tp_k_head_num=4, logit_cap=0, sliding_window_size=-1, scaling=0.125)
        torch = SimpleNamespace(bfloat16="bf16", float16="fp16", float32="fp32",
            cuda=SimpleNamespace(get_device_capability=lambda _: (9, 0)))
        package = "nebula.integrations.sglang.attention"
        with patch.dict(namespace, torch=torch, EPICSetting=EPICSetting, __package__=package), patch.dict(
            "sys.modules", {package + ".indexed_fp8": SimpleNamespace(prepare_fp8_qkv=prepare)}
        ):
            for layer_id in (0, 1, 2):
                layer.layer_id = layer_id
                backend._forward_extend_pic_gqa(q, None, None, layer, batch, False)
            self.assertEqual(backend.flash_attn_with_kvcache.call_count, 2)
            self.assertEqual(backend.flash_attn_varlen_func.call_count, 1)
            prepare.assert_called_once_with(q.view.return_value, kbuf, kbuf, meta.pic_kv_gather_slots)
            args = backend.flash_attn_varlen_func.call_args.kwargs
            self.assertEqual((args["q"], args["k"], args["v"]), fp8)
            self.assertTrue(args["causal"])
            self.assertIs(args["cu_seqlens_k"], meta.pic_cu_seqlens_k)
            self.assertIs(args["seqused_k"], meta.pic_cache_seqlens)
            self.assertEqual(args["num_splits"], 1)
            batch.pic_algorithm.settings.dummy_tokens = 4
            backend._forward_extend_pic_gqa(q, None, None, layer, batch, False)
            self.assertEqual(backend.flash_attn_varlen_func.call_count, 1)


    def test_pic_shared_read_snapshot_guards_and_preparation(self):
        # Exercise the real adapter methods without importing CUDA runtime modules.
        from enum import Enum
        import copy
        hybrid = ast.parse((Path(nebula.__file__).parent /
            "integrations/sglang/attention/hybrid.py").read_text())
        gdn = ast.parse((Path(nebula.__file__).parent /
            "integrations/sglang/attention/gdn.py").read_text())
        mode = Enum("ForwardMode", "EXTEND DECODE TARGET_VERIFY")
        ends = Enum("SharedReadEnds", "PRE_REPLAY UNKNOWN")
        pd = Enum("DisaggregationMode", "PREFILL DECODE")
        class Parent:
            def shared_read_ends(self, fm):
                return ends.UNKNOWN
            def init_forward_metadata(self, fb):
                pass
        class GDN:
            prepare_pic_shared_read_snapshot = None
        class KVPool:
            dtype = "bf16"
        class HybridPool:
            def __init__(self):
                self.full_kv_pool = KVPool()
        read_done = SimpleNamespace(value=True)
        read_done.get = lambda: read_done.value
        coarse = SimpleNamespace(value=False)
        coarse.get = lambda: coarse.value
        parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, attn_dcp_size=1)
        schedule = SimpleNamespace(disable_overlap_schedule=False)
        disagg = SimpleNamespace(disaggregation_mode=pd.PREFILL)
        class Mixin:
            pass
        ns = dict(HybridLinearPICMixin=Mixin, HybridLinearAttnBackend=Parent,
            SharedReadEnds=ends, ForwardMode=mode, GDNAttnBackend=GDN,
            MHATokenToKVPool=KVPool, HybridLinearKVPool=HybridPool,
            envs=SimpleNamespace(SGLANG_ENABLE_PREFILL_WAR_READ_DONE=read_done,
                SGLANG_FORCE_COARSE_WAR_BARRIER=coarse),
            FlashAttentionPICBackend=Backend,
            get_parallel=lambda: parallel, get_disagg=lambda: disagg,
            get_schedule=lambda: schedule, DisaggregationMode=pd,
            get_exec=lambda: SimpleNamespace(dllm=SimpleNamespace(dllm_algorithm=None)),
            torch=SimpleNamespace(float16="fp16", bfloat16="bf16",
                cuda=SimpleNamespace(is_current_stream_capturing=lambda: False)))
        cls = copy.deepcopy(named(hybrid, "NebulaHybridLinearAttnBackend"))
        # Imports bind the same explicitly supplied boundary doubles as above.
        for method in cls.body:
            if isinstance(method, ast.FunctionDef):
                method.body = [n for n in method.body if not isinstance(n, ast.ImportFrom)]
        exec(compile(ast.Module(body=[*ast.parse("from __future__ import annotations").body,
            cls], type_ignores=[]), "<hybrid-read-done>", "exec"), ns)
        helper = named(named(gdn, "GDNPICMixin"), "prepare_pic_shared_read_snapshot")
        exec(compile(ast.Module(body=[helper], type_ignores=[]), "<gdn-read-done>", "exec"), ns)
        GDN.prepare_pic_shared_read_snapshot = ns["prepare_pic_shared_read_snapshot"]
        backend = ns["NebulaHybridLinearAttnBackend"].__new__(ns["NebulaHybridLinearAttnBackend"])
        backend._pic_shared_read_ready = False
        backend._pic_linear_metadata_ready = False
        backend._model_runner = SimpleNamespace(is_draft_worker=False,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            model_config=SimpleNamespace(is_encoder_decoder=False))
        full = Backend.__new__(Backend)
        full.token_to_kv_pool = HybridPool()
        full.kv_index_translator = SimpleNamespace(is_translating=False)
        full.kv_cache_dtype, full.use_mla, full.use_sliding_window_kv_pool = "bf16", False, False
        backend._pic_segment_full_backend = full
        linear = backend.linear_attn_backend = GDN()
        linear.req_to_token_pool = SimpleNamespace(mamba_translate_is_fusable=True, mamba_v2p_table=None)
        linear.init_pic_metadata = Mock()
        backend.can_run_prefill_cuda_graph = lambda fb: True  # body-only BCG is eligible
        fb = SimpleNamespace(forward_mode=mode.EXTEND, pic_segment_forward=object(),
            pic_algorithm=SimpleNamespace(settings=SimpleNamespace(correction_kind="range")),
            input_ids=SimpleNamespace(is_cuda=True, numel=lambda: 7),
            pic_reqs=[SimpleNamespace(uni_used_radix=True)])
        self.assertIsNone(backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8))
        linear.init_pic_metadata.assert_called_once_with(fb)
        self.assertTrue(backend._pic_linear_metadata_ready)
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.PRE_REPLAY)
        self.assertEqual(backend.shared_read_ends(mode.DECODE), ends.UNKNOWN)
        for flag, value in [(read_done, False), (coarse, True)]:
            with self.subTest(native_flag=flag, value=value), patch.object(flag, "value", value):
                linear.init_pic_metadata.reset_mock()
                backend._pic_shared_read_ready = True
                backend._pic_linear_metadata_ready = False
                backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
                linear.init_pic_metadata.assert_not_called()
                self.assertFalse(backend._pic_linear_metadata_ready)
                self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)
        for obj, attr, value in [(fb, "pic_segment_forward", None),
                (full, "token_to_kv_pool", SimpleNamespace(full_kv_pool=KVPool())),
                (full.token_to_kv_pool, "full_kv_pool", object()),
                (full.token_to_kv_pool.full_kv_pool, "dtype", "fp8"),
                (fb, "forward_mode", mode.TARGET_VERIFY), (fb.input_ids, "is_cuda", False),
                (parallel, "pp_size", 2), (parallel, "attn_cp_size", 2),
                (parallel, "attn_dcp_size", 2), (disagg, "disaggregation_mode", pd.DECODE),
                (schedule, "disable_overlap_schedule", True),
                (linear.req_to_token_pool, "mamba_v2p_table", object()),
                (full.kv_index_translator, "is_translating", True), (full, "use_mla", True),
                (fb, "can_run_tbo", True), (fb, "full_prefill_cuda_graph_capture", True)]:
            with self.subTest(attribute=attr, value=value), patch.object(obj, attr, value, create=True):
                backend._pic_shared_read_ready = True  # previous successful batch
                backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
                self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)
        linear.init_pic_metadata.side_effect = RuntimeError("snapshot failed")
        with self.assertRaisesRegex(RuntimeError, "snapshot failed"):
            backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)
        backend._pic_shared_read_ready = True
        backend.init_forward_metadata(SimpleNamespace())  # native suffix cannot reuse readiness
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)


    def test_mha_shared_read_ready_requires_current_private_pic_metadata(self):
        from enum import Enum
        import copy

        mode = Enum("ForwardMode", "EXTEND DECODE")
        ends = Enum("SharedReadEnds", "PRE_REPLAY UNKNOWN")
        pd = Enum("DisaggregationMode", "PREFILL DECODE")
        class Parent(NativeBackend):
            def shared_read_ends(self, fm):
                return ends.UNKNOWN
        class Pool:
            dtype = "bf16"
            post_capture_active = False
            use_hnd = False
            layer_transfer_counter = None
        read_done = SimpleNamespace(value=True)
        read_done.get = lambda: read_done.value
        coarse = SimpleNamespace(value=False)
        coarse.get = lambda: coarse.value
        parallel = SimpleNamespace(tp_size=1, pp_size=1, attn_cp_size=1, attn_dcp_size=1)
        schedule = SimpleNamespace(disable_overlap_schedule=False)
        disagg = SimpleNamespace(disaggregation_mode=pd.PREFILL)
        ns = dict(namespace, NativeFlashAttentionBackend=Parent,
            ForwardMode=mode, SharedReadEnds=ends, MHATokenToKVPool=Pool,
            envs=SimpleNamespace(SGLANG_ENABLE_PREFILL_WAR_READ_DONE=read_done,
                SGLANG_FORCE_COARSE_WAR_BARRIER=coarse),
            get_parallel=lambda: parallel, get_schedule=lambda: schedule,
            get_disagg=lambda: disagg, DisaggregationMode=pd,
            get_exec=lambda: SimpleNamespace(dllm=SimpleNamespace(dllm_algorithm=None)),
            torch=SimpleNamespace(float16="fp16", bfloat16="bf16",
                cuda=SimpleNamespace(is_current_stream_capturing=lambda: False)))
        cls = copy.deepcopy(named(PLUGIN, "FlashAttentionPICBackend"))
        for method in cls.body:
            if isinstance(method, ast.FunctionDef):
                method.body = [n for n in method.body if not isinstance(n, ast.ImportFrom)]
        exec(compile(ast.Module(body=[*ast.parse("from __future__ import annotations").body,
            cls], type_ignores=[]), "<mha-read-done>", "exec"), ns)
        cls = ns["FlashAttentionPICBackend"]
        backend = cls.__new__(cls)
        backend._model_runner = SimpleNamespace(attn_backend=backend, is_draft_worker=False,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            model_config=SimpleNamespace(is_encoder_decoder=False))
        backend.events = []
        backend.token_to_kv_pool = Pool()
        backend.req_to_token_pool = SimpleNamespace(mamba_allocator=None)
        backend.kv_index_translator = SimpleNamespace(is_translating=False)
        backend.use_mla, backend.use_sliding_window_kv_pool = False, False
        backend.fa_impl_ver, backend.kv_cache_dtype = 3, "bf16"
        backend.can_run_prefill_cuda_graph = lambda fb: True
        backend._init_segment_metadata = Mock()
        fb = SimpleNamespace(forward_mode=mode.EXTEND, pic_segment_forward=object(),
            pic_algorithm=SimpleNamespace(settings=SimpleNamespace(correction_kind="range")),
            input_ids=SimpleNamespace(is_cuda=True, numel=lambda: 7),
            seq_lens=SimpleNamespace(device="cuda"))
        backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size), patch.object(parallel, "tp_size", tp_size):
                backend.init_forward_metadata(fb)
                backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
                self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.PRE_REPLAY)
                self.assertEqual(backend.shared_read_ends(mode.DECODE), ends.UNKNOWN)
        for obj, attr, value in [(read_done, "value", False), (coarse, "value", True),
                (parallel, "pp_size", 2),
                (parallel, "attn_cp_size", 2), (parallel, "attn_dcp_size", 2),
                (disagg, "disaggregation_mode", pd.DECODE),
                (schedule, "disable_overlap_schedule", True),
                (backend, "use_mla", True), (backend, "fa_impl_ver", 4),
                (backend, "use_sliding_window_kv_pool", True),
                (backend.kv_index_translator, "is_translating", True),
                (backend.token_to_kv_pool, "post_capture_active", True),
                (backend.token_to_kv_pool, "use_hnd", True),
                (backend.token_to_kv_pool, "layer_transfer_counter", object()),
                (backend.token_to_kv_pool, "dtype", "fp8"),
                (backend.req_to_token_pool, "mamba_allocator", object()),
                (backend._model_runner, "attn_backend", object()),
                (backend._model_runner, "is_draft_worker", True),
                (fb, "pic_token_selection", object()), (fb, "can_run_tbo", True),
                (fb, "full_prefill_cuda_graph_capture", True),
                (fb, "forward_mode", mode.DECODE),
                (fb.pic_algorithm.settings, "correction_kind", "head")]:
            with self.subTest(attribute=attr, value=value), patch.object(obj, attr, value, create=True):
                backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
                self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)
        other = SimpleNamespace(**fb.__dict__)
        backend.prepare_prefill_shared_read_snapshot(other, num_qo_tokens=8)
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)
        backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=6)
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)
        backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
        backend._init_segment_metadata.side_effect = RuntimeError("metadata failed")
        with self.assertRaisesRegex(RuntimeError, "metadata failed"):
            backend.init_forward_metadata(fb)
        backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)
        backend._init_segment_metadata.side_effect = None
        backend.init_forward_metadata(fb)
        backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.PRE_REPLAY)
        backend.init_forward_metadata_out_graph(SimpleNamespace())
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)
        backend.prepare_prefill_shared_read_snapshot(fb, num_qo_tokens=8)
        self.assertEqual(backend.shared_read_ends(mode.EXTEND), ends.UNKNOWN)


    def test_redknot_cpu_boundaries_and_runs_match_tensor_metadata(self):
        import sys
        import torch

        namespace.update(torch=torch, _PIC_SCRATCH_PAGE_SIZE=64)
        backend = Backend.__new__(Backend)
        backend.use_mla, backend.page_size, backend.fa_impl_ver = True, 1, 3
        backend.req_to_token_pool = SimpleNamespace(req_to_token=torch.arange(6)[None])
        works = [SimpleNamespace(kind=kind, request=0, span=(a, b),
                 real_positions=tuple(range(a, b)), real_row_start=a, row_start=a, row_end=b)
                 for kind, a, b in [("link", 0, 2), ("link", 2, 4), ("compile", 4, 6), ("compile", 6, 6)]]
        entry = SimpleNamespace(full_kv_slots=torch.tensor([2, 3]), z_off={0: torch.ones(2, 1, 2)})
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0),
              pic_hit_segments=[(2, 4, "hit")], pic_segment_entries={"hit": entry},
              pic_miss_segment_slots={(0, 2): (torch.empty(0), None, 0), (4, 6): (torch.empty(0), None, 0), (6, 6): (torch.empty(0), None, 0)})
        fb = SimpleNamespace(pic_segment_forward=SimpleNamespace(works=works,
             input_ids=torch.arange(6), out_cache_loc=torch.arange(6)),
             pic_algorithm=SimpleNamespace(settings=SimpleNamespace(position_correction=False, correction_kind="head")),
             pic_reqs=[req], seq_lens_cpu=torch.tensor([6]), out_cache_loc=torch.arange(6))
        dependency = SimpleNamespace(independent_hit_segments=lambda req: req.pic_hit_segments)
        with patch.dict(sys.modules, {"nebula.integrations.sglang.execution.segment_plan": dependency}):
            meta = namespace["FlashAttentionPICMetadata"]()
            backend._init_segment_metadata(fb, meta, "cpu")
        self.assertEqual(meta.pic_redknot_cu_seqlens,
                         (meta.pic_cu_seqlens_q.tolist(), meta.pic_cu_seqlens_k.tolist()))
        for has_zoff in (False, True):
            categories = torch.zeros(6, dtype=torch.uint8)
            categories[meta.pic_redknot_dense_row_idx] = 1
            if has_zoff:
                categories[meta.pic_redknot_zoff_row_idx] = 2
            cu_q, _ = meta.pic_redknot_cu_seqlens
            for g, (lo, hi) in enumerate(zip(cu_q, cu_q[1:])):
                group = categories[lo:hi]
                boundaries = [0] + ((group[1:] != group[:-1]).nonzero(as_tuple=True)[0] + 1).tolist() + [hi-lo]
                expected = tuple((a, b, int(group[a])) for a, b in zip(boundaries, boundaries[1:]) if a < b)
                self.assertEqual(meta.pic_redknot_runs[has_zoff][g], expected)


    def test_real_pic_kv_and_native_state_indices_survive_mapping_rewrite(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU Torch is required for tensor snapshot semantics")
        namespace.update(torch=torch, _PIC_SCRATCH_PAGE_SIZE=64)
        slots = torch.tensor([[3, 7, 11]], dtype=torch.int32)
        backend = Backend.__new__(Backend)
        backend.use_mla, backend.page_size, backend.fa_impl_ver = False, 1, 3
        backend.kv_cache_dtype = torch.bfloat16
        backend.req_to_token_pool = SimpleNamespace(req_to_token=slots)
        fb = SimpleNamespace(pic_segment_forward=SimpleNamespace(
            works=[SimpleNamespace(kind="link", request=0, span=(0, 3),
                real_positions=(0, 1, 2), real_row_start=0, row_start=0, row_end=3)],
            input_ids=torch.arange(3)), pic_algorithm=SimpleNamespace(settings=SimpleNamespace(
                position_correction=False, correction_kind="range")),
            pic_reqs=[SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0), pic_hit_segments=[])],
            seq_lens_cpu=torch.tensor([3]), out_cache_loc=torch.tensor([3, 7, 11]))
        meta = namespace["FlashAttentionPICMetadata"]()
        backend._init_segment_metadata(fb, meta, "cpu")
        slots.fill_(29)
        torch.testing.assert_close(meta.pic_kv_gather_slots, torch.tensor([3, 7, 11]))
        torch.testing.assert_close(meta.pic_gqa_page_table, torch.tensor([[3, 7, 11]], dtype=torch.int32))
        pool_ast = ast.parse((NATIVE_ROOT / "srt/mem_cache/memory_pool.py").read_text())
        get_indices = named(named(pool_ast, "HybridReqToTokenPool"), "get_mamba_indices")
        ns = {"torch": torch}
        exec(compile(ast.Module(body=[get_indices], type_ignores=[]), "<native-state-snapshot>", "exec"), ns)
        mapping = torch.tensor([0, 5, 9], dtype=torch.int32)
        state_indices = ns["get_mamba_indices"](SimpleNamespace(
            req_index_to_mamba_index_mapping=mapping), torch.tensor([1, 2]))
        mapping.fill_(31)
        torch.testing.assert_close(state_indices, torch.tensor([5, 9], dtype=torch.int32))


    def test_real_pic_kv_and_native_state_indices_cuda_interleaved(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU Torch is required for tensor snapshot semantics")
        if not torch.cuda.is_available():
            self.skipTest("CUDA mapping/event test requires one GPU")
        namespace.update(torch=torch, _PIC_SCRATCH_PAGE_SIZE=64)
        reader, writer = torch.cuda.Stream(), torch.cuda.Stream()
        ready = torch.cuda.Event()
        slots = torch.tensor([[3, 7, 11]], dtype=torch.int32, device="cuda")
        backend = Backend.__new__(Backend)
        backend.use_mla, backend.page_size, backend.fa_impl_ver = False, 1, 3
        backend.kv_cache_dtype = torch.bfloat16
        backend.req_to_token_pool = SimpleNamespace(req_to_token=slots)
        fb = SimpleNamespace(pic_segment_forward=SimpleNamespace(
            works=[SimpleNamespace(kind="link", request=0, span=(0, 3),
                real_positions=(0, 1, 2), real_row_start=0, row_start=0, row_end=3)],
            input_ids=torch.arange(3, device="cuda")), pic_algorithm=SimpleNamespace(settings=SimpleNamespace(
                position_correction=False, correction_kind="range")),
            pic_reqs=[SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0), pic_hit_segments=[])],
            seq_lens_cpu=torch.tensor([3]), out_cache_loc=torch.tensor([3, 7, 11], device="cuda"))
        meta = namespace["FlashAttentionPICMetadata"]()
        pool_ast = ast.parse((NATIVE_ROOT / "srt/mem_cache/memory_pool.py").read_text())
        get_indices = named(named(pool_ast, "HybridReqToTokenPool"), "get_mamba_indices")
        ns = {"torch": torch}
        exec(compile(ast.Module(body=[get_indices], type_ignores=[]), "<native-state-snapshot>", "exec"), ns)
        mapping = torch.tensor([0, 5, 9], dtype=torch.int32, device="cuda")
        # The writer depends only on the metadata-read completion event;
        # consumers run after both streams, from the private snapshots.
        reader.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(reader):
            backend._init_segment_metadata(fb, meta, "cuda")
            state_indices = ns["get_mamba_indices"](SimpleNamespace(
                req_index_to_mamba_index_mapping=mapping),
                torch.tensor([1, 2], device="cuda"))
            ready.record()
        with torch.cuda.stream(writer):
            writer.wait_event(ready)
            slots.fill_(29)
            mapping.fill_(31)
        torch.cuda.current_stream().wait_stream(writer)
        torch.testing.assert_close(meta.pic_kv_gather_slots,
            torch.tensor([3, 7, 11], device="cuda"))
        torch.testing.assert_close(meta.pic_gqa_page_table,
            torch.tensor([[3, 7, 11]], dtype=torch.int32, device="cuda"))
        torch.testing.assert_close(state_indices,
            torch.tensor([5, 9], dtype=torch.int32, device="cuda"))
        torch.testing.assert_close(slots, torch.full_like(slots, 29))
        torch.testing.assert_close(mapping, torch.full_like(mapping, 31))


if __name__ == "__main__":
    unittest.main()
