"""CPU regression for KDA's raw-gate contract and cached seam composition.

The GPU FLA stages are replaced by tokenwise Torch recurrences; adapter metadata,
state publication, and HYPIC composition execute unchanged.
"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import nebula
from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
from nebula.algorithms.naive import NaiveAlgorithm, NaiveSetting
from nebula.integrations.sglang.execution.segment_forward import (
    SegmentForward, SegmentWork, linear_compute_rows, linear_segment_slots,
)


def _load(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = ast.parse("from __future__ import annotations").body + [
        n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


def _gate(g, A_log, chunk_size, scale=None, dt_bias=None, cu_seqlens=None,
          lower_bound=None, beta=None):
    raw = g.float() + dt_bias.reshape(g.shape[-2:])
    activated = (-A_log.exp().reshape(-1, 1) * F.softplus(raw) if lower_bound is None
                 else lower_bound * (A_log.exp().reshape(-1, 1) * raw).sigmoid())
    return _cumsum(activated * scale, chunk_size, cu_seqlens), beta.float().sigmoid()


def _cumsum(g, chunk_size, cu_seqlens):
    output = torch.empty_like(g)
    for begin, end in zip(cu_seqlens.tolist(), cu_seqlens.tolist()[1:]):
        for start in range(begin, end, chunk_size):
            output[:, start:min(start + chunk_size, end)] = g[:, start:min(start + chunk_size, end)].cumsum(1)
    return output


def _intra(q, k, v, gk, beta, scale, cu_seqlens, chunk_size, safe_gate=False):
    return beta[..., None] * k, beta[..., None] * v, None, k, None, None


def _state(k, w, u, gk, initial_state, initial_state_indices, cu_seqlens, use_exp2=False):
    history = torch.empty((*u.shape, k.shape[-1]))
    decay_fn = torch.exp2 if use_exp2 else torch.exp
    for row, (begin, end) in enumerate(zip(cu_seqlens.tolist(), cu_seqlens.tolist()[1:])):
        state = initial_state[initial_state_indices[row]].clone()
        previous = torch.zeros_like(gk[0, 0])
        for token in range(begin, end):
            gate = gk[0, token]
            state = state * decay_fn(gate - previous)[:, None, :]
            delta = u[0, token] - torch.einsum("hvk,hk->hv", state, w[0, token])
            state = state + delta[..., None] * k[0, token, :, None, :]
            history[0, token] = state
            previous = gate
        initial_state[initial_state_indices[row]] = state
    return history, u


def _output(q, v, g, A, h, o, scale, **kwargs):
    return torch.einsum("bthk,bthvk->bthv", q, h) * scale


def _reference(qkv, a, b, layer, initial_state=None):
    q, k, v = qkv.reshape(-1, 3, 2).unbind(1)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    raw = a.reshape(-1, 2).float() + layer.dt_bias
    gate = (-layer.A_log.exp() * F.softplus(raw) if layer.lower_bound is None
            else layer.lower_bound * (layer.A_log.exp() * raw).sigmoid())
    state = torch.zeros(2, 2) if initial_state is None else initial_state.clone()
    outputs = []
    for qt, kt, vt, gt, bt in zip(q, k, v, gate, b.reshape(-1).sigmoid()):
        state = state * gt.exp()
        state = state + bt * (vt - state @ kt)[:, None] * kt[None, :]
        outputs.append(state @ qt * 2 ** -0.5)
    return torch.stack(outputs).reshape(1, -1, 1, 2), state


@pytest.mark.parametrize("settings", [
    HYPICSetting(position_correction=False, recompute_tokens=0),
    HYPICSetting(recompute_tokens=0), HYPICSetting(recompute_tokens=2),
    HYPICSetting(recompute_ratio=0.4), HYPICSetting(recompute_tokens=99, dummy_tokens=2),
    NaiveSetting(),
])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
def test_kda_raw_gates_and_cached_segments_match_algorithm(monkeypatch, settings, lower_bound):
    # Omitting gate activation/log2 conversion, beta sigmoid, or exp2 in any H
    # pass changes final request state and the recomputed seam/query outputs.
    directory = Path(nebula.__file__).parent / "integrations/sglang/attention"
    namespace = {"torch": torch, "linear_compute_rows": linear_compute_rows,
                 "linear_segment_slots": linear_segment_slots}
    _load(directory / "gdn.py", {"GDNPICMixin", "_reuse_workspace", "_compose_pic_states", "_write_pic_query_state"}, namespace)
    gdn = SimpleNamespace(**namespace, _convolve_pic_qkv=lambda *args, **kwargs: args[4])
    monkeypatch.setitem(sys.modules, "nebula.integrations.sglang.attention.gdn", gdn)
    namespace.update(kda_gate_chunk_cumsum=_gate, RCP_LN2=1.4426950216293335,
                     chunk_local_cumsum=_cumsum, chunk_kda_fwd_intra=_intra,
                     chunk_gated_delta_rule_fwd_h=_state, chunk_gla_fwd_o_gk=_output,
                     l2norm_fwd=lambda x: F.normalize(x, dim=-1), causal_conv1d_fn=None)
    _load(directory / "kda.py", {"KDAPICMixin"}, namespace)
    adapter = namespace["KDAPICMixin"]()
    naive = isinstance(settings, NaiveSetting)
    cache = SimpleNamespace(temporal=torch.zeros(8, 1, 2, 2),
                            transition=None if naive else torch.zeros(8, 1, 2, 2),
                            conv=[torch.zeros(8, 3, 6)])
    adapter.req_to_token_pool = SimpleNamespace(mamba2_layer_cache=lambda _: cache)
    adapter.forward_metadata = SimpleNamespace(mamba_cache_indices=torch.tensor([7], dtype=torch.int32))
    layer = SimpleNamespace(layer_id=0, q_dim=2, k_dim=2, v_dim=2, head_q_dim=2,
                            head_k_dim=2, head_v_dim=2, A_log=torch.tensor([-.7]),
                            dt_bias=torch.tensor([.2, -.4]), lower_bound=lower_bound)
    algorithm = NaiveAlgorithm(settings) if naive else HYPICAlgorithm(settings)
    generator = torch.Generator().manual_seed(91)
    qkv = torch.randn(9, 6, generator=generator)
    a = torch.randn(1, 9, 1, 2, generator=generator)
    b = torch.randn(1, 9, 1, generator=generator)
    expected, expected_state = _reference(qkv, a, b, layer)
    if naive:
        _, system_state = _reference(qkv[:2], a[:, :2], b[:, :2], layer)
        _, chunk_state = _reference(qkv[2:7], a[:, 2:7], b[:, 2:7], layer)
        query, expected_state = _reference(qkv[7:], a[:, 7:], b[:, 7:], layer,
                                           system_state + chunk_state)
        expected = torch.cat((expected[:, :7], query), dim=1)
    seam = min(algorithm.cold_recompute_prefix_tokens(5), 4)
    dummy = settings.dummy_tokens

    for warm in (False, True):
        works, logical_rows = [], []

        def add(span, role, local, kind, positions, dummy_count=0):
            begin = len(logical_rows)
            logical_rows.extend([-1] * dummy_count + list(positions))
            works.append(SegmentWork(0, span, role, local, kind, begin, begin + dummy_count,
                                     len(logical_rows), tuple(positions)))

        if not warm:
            add((0, 2), "system", True, "compile", range(2))
            add((2, 7), "chunk", True, "compile", range(2, 7), dummy)
        if seam:
            add((2, 7), "chunk", True, "link", range(2, 2 + seam))
        add((7, 9), "query", False, "link", range(7, 9))
        rows = torch.tensor(logical_rows)
        ids = rows.clamp(min=0)
        plan = SegmentForward(ids, ids, ids, [len(ids)], works)
        req = SimpleNamespace(pic_hit_segments=[(0, 2, "system"), (2, 7, "chunk")] if warm else [],
                              pic_miss_segments=[(7, 9)] if warm else [(0, 2), (2, 7), (7, 9)],
                              pic_miss_segment_slots={(0, 2): (None, None, 1), (2, 7): (None, None, 2)},
                              pic_segment_entries={"system": SimpleNamespace(mamba_state_slot=1),
                                                   "chunk": SimpleNamespace(mamba_state_slot=2)},
                              uni_used_radix=False)
        batch = SimpleNamespace(pic_segment_forward=plan, pic_reqs=[req], batch_size=1,
                                pic_algorithm=algorithm)
        adapter.init_pic_metadata(batch)
        forward = getattr(adapter, f"forward_extend_{algorithm.name}")
        output = forward(layer, batch, qkv[ids], a[:, ids], b[:, ids])
        torch.testing.assert_close(cache.temporal[7, 0], expected_state, rtol=1e-5, atol=1e-6)
        for work in works:
            if not work.local or work.kind == "link":
                torch.testing.assert_close(output[:, work.real_row_start:work.row_end],
                                           expected[:, list(work.real_positions)], rtol=1e-5, atol=1e-6)
