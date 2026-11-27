"""Cached SegLA hit composition preserves each eager FP32 rounding point."""

import pytest
import torch

from nebula.algorithms.hypic.state_compose import compose_cached_states


def _torch_reference(accum, states, starts, decays, cache, addition):
    for state, start, decay in zip(states, starts, decays):
        state = state.float()
        if start:
            cos, sin = cache[abs(start)].float().chunk(2, dim=-1)
            if start < 0:
                sin = -sin
            cos, sin = cos.view(1, -1, 1), sin.view(1, -1, 1)
            x1, x2 = state[:, :64].chunk(2, dim=-2)
            rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-2)
            state = torch.cat((rotated, state[:, 64:]), dim=-2)
        accum = accum + state if addition else accum * decay + state
    return accum


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_hits", range(2, 9))
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("addition", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, "mixed"])
def test_cached_states_match_eager_bitwise(n_hits, heads, addition, dtype):
    torch.manual_seed(42)
    # Ring-mini TP1 / Ring-flash TP4; the unrotated tail remains unchanged.
    accum = torch.randn((heads, 128, 128), device="cuda")
    if n_hits % 2 == 0:
        accum.zero_()
    states = tuple(
        torch.randn_like(accum).to(
            (torch.bfloat16 if i == 0 else torch.float32) if dtype == "mixed" else dtype
        )
        for i in range(n_hits)
    )
    # Zero, inverse rotation, and the last available cache row are exercised.
    starts = [0, -1, 2, 7, -9, 13, 15, 4][:n_hits]
    angles = torch.randn((16, 32), device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16)
    decays = tuple(torch.exp(-torch.rand((heads, 1, 1), device="cuda")) for _ in states)
    before = (accum.clone(), tuple(state.clone() for state in states))
    expected = _torch_reference(accum, states, starts, decays, cache, addition)
    actual = compose_cached_states(
        accum, states, torch.tensor(starts, dtype=torch.int32, device="cuda"),
        decays, cache, addition,
    )
    assert actual.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(accum, before[0])
    assert all(torch.equal(state, saved) for state, saved in zip(states, before[1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("addition", [False, True])
def test_hit_path_and_float_cache_reuse_positions(heads, addition):
    from nebula.integrations.sglang.attention.lightning import RopeArgs, _compose_steps

    torch.manual_seed(42)
    accum = torch.zeros((heads, 128, 128), device="cuda")
    states = (torch.randn_like(accum).bfloat16(), torch.randn_like(accum))
    starts = [0, 15]
    angles = torch.randn((16, 32), device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    decays = tuple(torch.exp(-torch.rand((heads, 1, 1), device="cuda")) for _ in states)
    indices = {}
    slots = {b"a": 0, b"b": 1}
    steps = [dict(kind="hit", hit_slots=slots, seg_hash=key, start=start, length=i)
             for i, (key, start) in enumerate(zip(slots, starts))]
    rope = RopeArgs(True, cache, True, 64)
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
    from nebula.algorithms import get_algorithm

    args = (accum, steps, (get_algorithm("naive") if addition else HYPICAlgorithm(
                HYPICSetting(position_correction=False, recompute_tokens=0))),
            rope, lambda step: (states[slots[step["seg_hash"]]], step["start"]), decays.__getitem__)
    actual = _compose_steps(indices, *args)
    if addition:
        # Naive must not enter the fused rerotation path even with supplied RoPE metadata.
        assert actual is None
        return
    positions = indices[(tuple(starts), ())]
    expected = _torch_reference(accum, states, starts, decays, cache, addition)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    repeated = _compose_steps(indices, *args)
    assert torch.equal(repeated.view(torch.int32), expected.view(torch.int32))
    assert indices[(tuple(starts), ())] is positions
    assert _compose_steps(
        indices, accum, steps, args[2],
        RopeArgs(True, cache, False, 64), *args[4:],
    ) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("heads", [8, 16])
def test_mixed_steps_seed_each_forward_row_bitwise(heads):
    torch.manual_seed(42)
    accum = torch.randn((heads, 128, 128), device="cuda")
    states = tuple(torch.randn_like(accum).to(dtype) for dtype in
                   (torch.float32, torch.bfloat16, torch.float32, torch.bfloat16))
    starts = [0, -1, 0, 15]
    angles = torch.randn((16, 32), device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
    decays = tuple(torch.exp(-torch.rand((heads, 1, 1), device="cuda")) for _ in states)
    initial = torch.randn((3, *accum.shape), device="cuda")
    expected_initial = initial.clone()
    expected = accum
    for i, row in enumerate([2, -1, 0, -1]):
        if row >= 0:
            expected_initial[row].copy_(expected)
        expected = _torch_reference(expected, states[i:i+1], starts[i:i+1],
                                    decays[i:i+1], cache, False)
    actual = compose_cached_states(
        accum, states, torch.tensor(starts, dtype=torch.int32, device="cuda"),
        decays, cache, False, initial_states=initial,
        seed_rows=torch.tensor([2, -1, 0, -1], dtype=torch.int32, device="cuda"),
    )
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(initial.view(torch.int32), expected_initial.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("heads", [8, 16])
def test_mixed_adapter_respects_seed_output_and_reuses_indices(heads):
    from nebula.algorithms.hypic import HYPICAlgorithm
    from nebula.integrations.sglang.attention.lightning import RopeArgs, _compose_steps

    torch.manual_seed(42)
    accum = torch.randn((heads, 128, 128), device="cuda")
    states = tuple(torch.randn_like(accum) for _ in range(4))
    starts = [0, -1, 15, 0]
    angles = torch.randn((16, 32), device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    decays = tuple(torch.exp(-torch.rand((heads, 1, 1), device="cuda")) for _ in states)
    steps = [dict(kind="miss", forward_row=2, length=0), dict(kind="hit", length=1),
             dict(kind="miss", forward_row=0, seed_output=False, length=2),
             dict(kind="miss", forward_row=1, length=3)]
    indices = {}
    initial = torch.randn((3, *accum.shape), device="cuda")
    expected_initial, expected = initial.clone(), accum
    for i, step in enumerate(steps):
        if "forward_row" in step and step.get("seed_output", True):
            expected_initial[step["forward_row"]].copy_(expected)
        expected = _torch_reference(expected, states[i:i+1], starts[i:i+1],
                                    decays[i:i+1], cache, False)
    args = (accum, steps, HYPICAlgorithm(), RopeArgs(True, cache, True, 64),
            lambda step: (states[step["length"]], starts[step["length"]]), decays.__getitem__, initial)
    actual = _compose_steps(indices, *args)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(initial.view(torch.int32), expected_initial.view(torch.int32))
    cached = tuple(indices.values())
    repeated = _compose_steps(indices, *args)
    assert torch.equal(repeated.view(torch.int32), expected.view(torch.int32))
    assert all(a is b for a, b in zip(cached, indices.values()))
    assert _compose_steps(indices, *args[:-1], initial.transpose(-1, -2)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_seed_address_beyond_int32_element_offset():
    accum = torch.randn((16, 128, 128), device="cuda")
    initial = torch.empty((8193, *accum.shape), device="cuda")
    initial[0].fill_(-1)
    state = torch.zeros_like(accum)
    decay = torch.ones((16, 1, 1), device="cuda")
    actual = compose_cached_states(
        accum, (state, state), torch.zeros(2, dtype=torch.int32, device="cuda"),
        (decay, decay), torch.zeros((1, 64), device="cuda"), False,
        initial_states=initial, seed_rows=torch.tensor([8192, -1], dtype=torch.int32, device="cuda"),
    )
    assert torch.equal(initial[8192], accum)
    assert torch.equal(actual, accum)
    assert (initial[0] == -1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_matrix_composition_strided_sources_preserves_seeds_and_other_slots():
    from nebula.algorithms.hypic.state_compose import compose_matrix_states

    if (torch.cuda.get_device_capability()[0] < 8
            or torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin < 160 * 1024):
        pytest.skip("Matrix composition requires SM80+ and at least 160 KiB shared memory")
    torch.manual_seed(2411)
    sources, storage = [], []
    for _ in range(2):
        pair = []
        for transition in (False, True):
            pool = torch.full((5, 2 * 128 * 128 + 256), 17.0, device="cuda")
            view = pool[:, :2 * 128 * 128].view(5, 2, 128, 128)
            view.copy_(torch.randn_like(view) * (0.002 if transition else 0.1))
            if transition:
                view.add_(torch.eye(128, device="cuda") * 0.98)
            pair.append(view)
            storage.append((pool, pool.clone()))
        sources.append(tuple(pair))
    orders = [[(0, 1, None), (1, 2, 0), (0, 3, None)],
              [(1, 0, 1), (0, 4, None), (1, 4, 2)]]
    initial, final = torch.randn((5, 2, 128, 128), device="cuda"), torch.randn((3, 2, 128, 128), device="cuda")
    expected_i, expected_f = initial.clone(), final.clone()
    for request, order in enumerate(orders):
        state = expected_f[request]
        for source, row, seed in order:
            if seed is not None:
                expected_i[seed] = state
            state = torch.bmm(state, sources[source][1][row]).add_(sources[source][0][row])
        expected_f[request] = state
    assert compose_matrix_states(orders, sources, initial, final)
    torch.testing.assert_close(initial, expected_i, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(final, expected_f, rtol=1e-5, atol=1e-4)
    assert torch.equal(initial[3:], expected_i[3:]) and torch.equal(final[2:], expected_f[2:])
    assert all(torch.equal(pool, saved) for pool, saved in storage)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_matrix_composition_unsupported_plans_leave_buffers_unchanged():
    from nebula.algorithms.hypic.state_compose import compose_matrix_states

    states = torch.randn((3, 2, 128, 128), device="cuda")
    initial, final = torch.randn_like(states), torch.randn_like(states)
    before = [tensor.clone() for tensor in (states, initial, final)]
    sources = ((states, states), (states, states))
    assert not compose_matrix_states([[(0, 0, 0)]], sources[:1], initial, final)
    assert not compose_matrix_states([[(0, 0, 0), (1, 1, 0)]], sources, initial, final)
    assert not compose_matrix_states([[(0, 0, 0)]], sources, states, final)
    assert not compose_matrix_states([[(0, 3, 0)]], sources, initial, final)
    assert not compose_matrix_states([[(0, 0, 0)]], sources, initial.bfloat16(), final)
    assert all(torch.equal(actual, saved) for actual, saved in zip((states, initial, final), before))
