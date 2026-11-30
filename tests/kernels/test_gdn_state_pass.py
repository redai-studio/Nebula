"""State-only FLA passes must preserve S/T and unrelated pool slots."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("lengths", [(16,), (5, 64, 79)])
@pytest.mark.parametrize("algorithm_name", ["hypic", "naive"])
@pytest.mark.parametrize("prefix", [False, True])
def test_isolated_compile_reuses_output_pass_state(monkeypatch, lengths, algorithm_name, prefix):
    from types import SimpleNamespace
    from nebula.algorithms import get_algorithm
    from nebula.algorithms.hypic import HYPICSetting
    from nebula.integrations.sglang.attention import gdn
    from nebula.integrations.sglang.execution.segment_forward import SegmentForward, SegmentWork

    torch.manual_seed(42)
    count, heads, width = len(lengths), 8, 128
    algorithm = get_algorithm(algorithm_name, HYPICSetting(
        position_correction=False, recompute_tokens=0) if algorithm_name == "hypic" else None)
    qkv = torch.randn(sum(lengths), 3 * heads * width, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(sum(lengths), heads, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    layer = SimpleNamespace(layer_id=0, activation="silu", A_log=torch.zeros(heads, device="cuda"),
        dt_bias=torch.zeros(heads, device="cuda"), q_dim=heads*width, k_dim=heads*width,
        v_dim=heads*width, num_q_heads=heads, num_k_heads=heads, num_v_heads=heads,
        head_q_dim=width, head_k_dim=width, head_v_dim=width)
    states = torch.randn(2*count+2, heads, width, width, device="cuda")
    transitions = torch.randn_like(states) if algorithm_name == "hypic" else None
    works, reqs, cursor = [], [], 0
    for i, length in enumerate(lengths):
        span = (int(prefix), length+int(prefix))
        works.append(SegmentWork(i, span, "chunk", True, "compile", cursor, cursor,
                                 cursor+length, tuple(range(*span))))
        reqs.append(SimpleNamespace(pic_hit_segments=[(0, 1, b"prefix")] if prefix else [],
            pic_segment_entries={b"prefix": SimpleNamespace(mamba_state_slot=2*count)}, pic_miss_segments=[span],
            pic_miss_segment_slots={span: (None, None, count+i)}, uni_used_radix=False))
        cursor += length
    plan = SegmentForward(torch.zeros(sum(lengths), device="cuda", dtype=torch.long),
        torch.arange(sum(lengths), device="cuda"), torch.arange(sum(lengths), device="cuda"),
        list(lengths), works)
    batch = SimpleNamespace(batch_size=count, pic_algorithm=algorithm,
                            pic_segment_forward=plan, pic_reqs=reqs)
    monkeypatch.setattr(gdn, "_convolve_pic_qkv", lambda *args, **kwargs: args[4])
    original_fwd_h = gdn._fla_fwd_h
    calls = []
    def fwd_h(*args, **kwargs):
        calls.append(1)
        return original_fwd_h(*args, **kwargs)
    monkeypatch.setattr(gdn, "_fla_fwd_h", fwd_h)

    def run(reference):
        cache = SimpleNamespace(temporal=states.clone(), transition=transitions.clone()
            if transitions is not None else None,
            conv=[qkv.new_zeros((2*count+2, qkv.shape[-1], 3))])
        backend = gdn.GDNPICMixin()
        backend.req_to_token_pool = SimpleNamespace(mamba2_layer_cache=lambda _: cache)
        backend.forward_metadata = SimpleNamespace(mamba_cache_indices=torch.arange(count, device="cuda"))
        backend.init_pic_metadata(batch)
        if reference:
            backend._pic_isolated_compile = False
        calls.clear()
        with monkeypatch.context() as patch:
            if reference:
                patch.setattr(gdn, "_fla_prepare", lambda q, k, v: (
                    gdn._fla_l2norm(q.contiguous()), gdn._fla_l2norm(k.contiguous()), v.contiguous()))
            output = backend._forward_extend_composed(layer, batch, qkv, a, b)
        return output.clone(), cache.temporal.clone(), cache.transition, len(calls), backend

    reference, actual = run(True), run(False)
    assert torch.equal(actual[0], reference[0])
    assert torch.equal(actual[1], reference[1])
    if transitions is not None:
        assert torch.equal(actual[2], reference[2])
        assert torch.equal(actual[2][-2:], transitions[-2:])
    assert torch.equal(actual[1][-2:], states[-2:])
    assert actual[3] == reference[3] - int(not prefix)
    assert actual[4]._pic_isolated_compile == (not prefix)
    assert len(actual[4]._pic_compose_plan) == count
    assert torch.equal(actual[4]._pic_compute_persist_src, torch.arange(count, device="cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("lengths", [(16,), (5, 64, 79)])
@pytest.mark.parametrize("transition", [False, True])
def test_unused_value_output_does_not_change_state(lengths, transition):
    from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum

    torch.manual_seed(42)
    heads, width, tokens = 8, 128, sum(lengths)
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    k = torch.nn.functional.normalize(torch.randn(1, tokens, heads, width, device="cuda"), dim=-1).bfloat16()
    v = torch.randn_like(k)
    g = chunk_local_cumsum(-torch.rand(1, tokens, heads, device="cuda"), chunk_size=64, cu_seqlens=cu)
    beta = torch.rand(1, tokens, heads, device="cuda", dtype=torch.bfloat16)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta, cu_seqlens=cu)
    if transition:
        u = torch.zeros_like(u)
    rows = torch.tensor([2, 4, 1][:len(lengths)], device="cuda", dtype=torch.int32)
    pool = torch.randn(6, heads, width, width, device="cuda")
    pool[rows.long()] = torch.eye(width, device="cuda") if transition else 0
    expected, actual = pool.clone(), pool.clone()
    kwargs = dict(k=k, w=w, u=u, g=g, initial_state_indices=rows, cu_seqlens=cu)
    _, values = chunk_gated_delta_rule_fwd_h(initial_state=expected, **kwargs)
    _, omitted = chunk_gated_delta_rule_fwd_h(initial_state=actual, save_new_value=False, **kwargs)
    assert values is not None and omitted is None
    assert torch.equal(actual, expected)
    untouched = torch.tensor(sorted(set(range(6))-set(rows.tolist())), device="cuda")
    assert torch.equal(actual[untouched], pool[untouched])

    # Compare the joint call against independent default-None S/T calls.
    joint_rows = rows.clone()
    if len(lengths) > 1:
        joint_rows[1] = -1
    s_storage = torch.randn(12, heads, width, width, device="cuda")
    t_storage = torch.randn(18, heads, width, width, device="cuda")
    joint_s, joint_t = s_storage[::2], t_storage[::3]
    expected_s, expected_t = joint_s.clone(), joint_t.clone()
    valid_rows = joint_rows[joint_rows >= 0].long()
    expected_t[valid_rows] = torch.eye(width, device="cuda")
    joint_t[valid_rows] = float("nan")
    saved_s, saved_t = s_storage.clone(), t_storage.clone()
    track_expected = torch.empty(len(lengths), heads, width, width, device="cuda")
    track_actual = torch.empty_like(track_expected)
    track_rows = torch.zeros(len(lengths), dtype=torch.int32, device="cuda")
    joint_kwargs = dict(kwargs, initial_state_indices=joint_rows)
    expected_h, expected_v = chunk_gated_delta_rule_fwd_h(
        initial_state=expected_s, track_state=track_expected, track_chunk_idx=track_rows,
        transition_state=None, **joint_kwargs)
    chunk_gated_delta_rule_fwd_h(initial_state=expected_t,
        **dict(joint_kwargs, u=torch.zeros_like(u)))
    actual_h, actual_v = chunk_gated_delta_rule_fwd_h(
        initial_state=joint_s, transition_state=joint_t,
        track_state=track_actual, track_chunk_idx=track_rows, **joint_kwargs)
    def byteeq(a, b):
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    for expected_value, actual_value in ((expected_s, joint_s), (expected_t, joint_t),
            (expected_h, actual_h), (expected_v, actual_v), (track_expected, track_actual)):
        assert byteeq(expected_value, actual_value)
    assert byteeq(s_storage[1::2], saved_s[1::2])
    assert byteeq(t_storage[1::3], saved_t[1::3])
    assert byteeq(t_storage[2::3], saved_t[2::3])
    for bad_s, bad_t in ((joint_s, joint_s),
            (joint_s[:1].expand_as(joint_s), joint_t),
            (joint_s, joint_t[:1].expand_as(joint_t))):
        with pytest.raises(AssertionError):
            chunk_gated_delta_rule_fwd_h(initial_state=bad_s, transition_state=bad_t, **joint_kwargs)
    with pytest.raises(AssertionError):
        chunk_gated_delta_rule_fwd_h(initial_state=joint_s, transition_state=joint_t,
            track_state=joint_t, track_chunk_idx=track_rows, **joint_kwargs)



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_composition_keeps_seed_rounding_and_borrowed_sources(dtype):
    from nebula.algorithms.hypic import HYPICAlgorithm

    torch.manual_seed(42)
    sources = tuple((torch.randn(6, 8, 128, 128, device="cuda", dtype=dtype) * .01,
                     torch.randn(6, 8, 128, 128, device="cuda", dtype=dtype) * .01)
                    for _ in range(2))
    saved = tuple((s.clone(), t.clone()) for s, t in sources)
    orders = [[(0, 2, None), (1, 3, 1), (0, 1, 0)], [], [(1, 4, 2)]]
    seeds = torch.randn(4, 8, 128, 128, device="cuda")
    actual_seeds, expected_seeds = seeds.clone(), seeds.clone()
    expected = torch.zeros(3, 8, 128, 128, device="cuda")
    for request, order in enumerate(orders):
        state = expected[request]
        for source, row, forward_row in order:
            if forward_row is not None:
                expected_seeds[forward_row] = state
            s, t = sources[source]
            state = torch.bmm(state, t[row].float()) + s[row].float()
        expected[request] = state
    actual = torch.zeros_like(expected)
    HYPICAlgorithm().compose_recurrent_states(orders, sources, actual_seeds, actual)
    assert torch.equal(actual, expected) and torch.equal(actual_seeds, expected_seeds)
    assert all(torch.equal(s, a) and torch.equal(t, b) for (s, t), (a, b) in zip(sources, saved))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("lengths", [(1,), (2,), (1, 2, 79)])
@pytest.mark.parametrize("algorithm_name", ["hypic", "naive"])
def test_isolated_compile_reuses_native_convolution_tail(lengths, algorithm_name):
    from types import SimpleNamespace
    from nebula.algorithms import get_algorithm
    from nebula.integrations.sglang.attention import gdn

    torch.manual_seed(42)
    count, channels = len(lengths), 128
    qkv = torch.randn(sum(lengths), channels, device="cuda", dtype=torch.bfloat16)
    pool = torch.randn(2 * count + 1, channels, 3, device="cuda", dtype=qkv.dtype)
    tails = torch.randn_like(pool)
    saved_pool, saved_tails = pool.clone(), tails.clone()
    layer = SimpleNamespace(conv_weights=torch.randn(channels, 4, device="cuda", dtype=qkv.dtype), bias=None)
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    indices = torch.arange(count, device="cuda", dtype=torch.int32)
    backend = SimpleNamespace(_pic_isolated_compile=True, _pic_phys_seg_lengths=list(lengths),
        _pic_phys_seg_cu_seqlens=cu, _pic_phys_seg_has_initial_states=torch.zeros(count, device="cuda", dtype=torch.bool),
        _pic_phys_seg_conv_indices=indices, _pic_compute_persist_dst=indices.long() + count,
        _pic_req_dst_indices_long=indices.long())
    cache = SimpleNamespace(conv=[pool], conv_tails=[tails] if algorithm_name == "hypic" else None)
    batch = SimpleNamespace(batch_size=count, pic_algorithm=get_algorithm(algorithm_name))
    state = qkv.new_zeros((count, channels, 3))
    expected = gdn.causal_conv1d_fn(qkv.T, layer.conv_weights, None, activation="silu",
        conv_states=state, has_initial_state=backend._pic_phys_seg_has_initial_states,
        cache_indices=indices, query_start_loc=cu, seq_lens_cpu=list(lengths)).T[:qkv.shape[0]]
    actual = gdn._convolve_pic_qkv(backend, cache, layer, batch, qkv,
        gdn.causal_conv1d_fn, layout="gdn", activation="silu")
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    assert torch.equal(pool[:count].contiguous().view(torch.uint8), state.contiguous().view(torch.uint8))
    assert torch.equal(pool[count:].contiguous().view(torch.uint8), saved_pool[count:].contiguous().view(torch.uint8))
    if cache.conv_tails:
        assert torch.equal(tails[count:2 * count].contiguous().view(torch.uint8), state.contiguous().view(torch.uint8))
        assert torch.equal(tails[:count].contiguous().view(torch.uint8), saved_tails[:count].contiguous().view(torch.uint8))
        assert torch.equal(tails[2 * count:].contiguous().view(torch.uint8), saved_tails[2 * count:].contiguous().view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["gdn", "kda"])
def test_convolution_history_gather_preserves_source_bits(dtype, layout):
    from nebula.integrations.sglang.attention.conv_tails import gather_conv_history

    raw_storage = torch.randn(5, 514, device="cuda", dtype=dtype)
    cache_storage = torch.randn(4, 3, 514, device="cuda", dtype=dtype)
    raw, cache = raw_storage[:, ::2], cache_storage[..., ::2]
    payloads = {torch.float16: [0x7c01, 0x7e51, -32768, -511],
                torch.bfloat16: [0x7f81, 0x7fc7, -32768, -65],
                torch.float32: [0x7f800001, 0x7fc12345, -2147483648, -12345]}
    integer = torch.int32 if dtype == torch.float32 else torch.int16
    raw[0, :4] = cache[0, 0, :4] = torch.tensor(payloads[dtype], device="cuda", dtype=integer).view(dtype)
    saved = raw_storage.clone(), cache_storage.clone()
    tails = cache if layout == "kda" else cache.transpose(1, 2)
    indices = torch.tensor([[0, 0, 1], [2, 3, 0]], device="cuda")
    offsets = torch.tensor([[0, 0, 2], [1, 0, 0]], device="cuda")
    valid = torch.tensor([[[True], [True], [False]], [[True], [False], [False]]], device="cuda")
    rows = torch.tensor([[0, 1, 2], [3, 4, 0]], device="cuda")
    raw_valid = torch.tensor([[[True], [False], [False]], [[False], [True], [True]]], device="cuda")
    history = tails[indices, offsets] if layout == "kda" else tails[indices, :, offsets]
    expected = torch.where(raw_valid, raw[rows], torch.where(valid, history, 0))
    actual = gather_conv_history(raw, tails, (indices, valid), offsets, (rows, raw_valid), layout=layout)
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    assert all(torch.equal(source.view(torch.uint8), before.view(torch.uint8))
               for source, before in zip((raw_storage, cache_storage), saved))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens,dtype", [(1, torch.bfloat16), (23, torch.bfloat16), (5, torch.float32)])
def test_gdn_prepare_keeps_native_norm_and_raw_inputs(tokens, dtype):
    from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd, l2norm_fwd

    torch.manual_seed(17)
    raw = torch.randn(tokens, 4096, device="cuda", dtype=dtype)
    q = raw[:, :1024].view(tokens, 8, 128)
    k = raw[:, 1024:2048].view(tokens, 8, 128)
    v = raw[:, 2048:].view(tokens, 16, 128)
    saved = raw.clone()
    expected = l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()), v.contiguous()
    actual = gdn_prefill_qkv_prepare_fwd(q, k, v)
    for before, after in zip(expected, actual):
        assert torch.equal(before.contiguous().view(torch.uint8), after.contiguous().view(torch.uint8))
    assert torch.equal(raw.view(torch.uint8), saved.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("lengths", [(1,), (1, 7, 79, 512)])
def test_native_gdn_empty_outputs_are_fully_written(monkeypatch, lengths):
    from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o
    from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum

    torch.manual_seed(42)
    tokens, heads, width = sum(lengths), 16, 128
    k = torch.randn(1, tokens, 8, width, device="cuda", dtype=torch.bfloat16) * .1
    v = torch.randn(1, tokens, heads, width, device="cuda", dtype=k.dtype)
    beta = torch.rand(1, tokens, heads, device="cuda", dtype=k.dtype)
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    g = chunk_local_cumsum(-torch.rand(1, tokens, heads, device="cuda"), chunk_size=64, cu_seqlens=cu)
    chunks = sum((n + 63) // 64 for n in lengths)
    h = torch.randn(1, chunks, heads, width, width, device="cuda", dtype=k.dtype)

    original_empty, original_empty_like = torch.empty, torch.empty_like
    def run(fill):
        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", lambda *args, **kwargs: original_empty(*args, **kwargs).fill_(fill))
            patch.setattr(torch, "empty_like", lambda *args, **kwargs: original_empty_like(*args, **kwargs).fill_(fill))
            return (*chunk_gated_delta_rule_fwd_intra(k, v, g, beta, cu_seqlens=cu, all_tokens_covered=True),
                    chunk_fwd_o(k, k, v, h, g, cu_seqlens=cu, all_tokens_covered=True))

    reference, actual = run(0.), run(float("nan"))
    for expected, value in zip(reference, actual):
        assert torch.equal(expected.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))
    storage = v.new_full((1, tokens+4, heads, width), 431.)
    out = storage[:, 2:-2].fill_(float("nan"))
    kwargs = dict(q=k, k=k, v=v, h=h, g=g, cu_seqlens=cu)
    output = chunk_fwd_o(**kwargs, all_tokens_covered=True, out=out)
    assert output.data_ptr() == out.data_ptr()
    assert torch.equal(output.contiguous().view(torch.uint8), reference[-1].contiguous().view(torch.uint8))
    assert torch.all(storage[:, :2] == 431.) and torch.all(storage[:, -2:] == 431.)
    with pytest.raises(AssertionError):
        chunk_fwd_o(**kwargs, out=out)
    with pytest.raises(AssertionError):
        chunk_fwd_o(**kwargs, all_tokens_covered=True, out=out[:, :0])
    from nebula.integrations.sglang.attention.gdn import GDNPICMixin
    backend = GDNPICMixin()
    backend._forward_extend_composed = lambda *args, **kwargs: kwargs["linear_attn_output"]
    for entry in (backend.forward_extend_hypic, backend.forward_extend_naive):
        assert entry(None, None, None, None, None, linear_attn_output=out) is out



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_gdn_zero_initial_state_preserves_sparse_slots():
    from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum

    torch.manual_seed(42)
    lengths, heads, width = (1, 7, 79), 16, 128
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    rows = torch.tensor([4, -1, 1], device="cuda", dtype=torch.int32)
    k = torch.randn(1, sum(lengths), 8, width, device="cuda", dtype=torch.bfloat16) * .1
    u = torch.randn(1, sum(lengths), heads, width, device="cuda", dtype=k.dtype)
    g = chunk_local_cumsum(-torch.rand(1, sum(lengths), heads, device="cuda"), chunk_size=64, cu_seqlens=cu)
    beta = torch.rand(1, sum(lengths), heads, device="cuda", dtype=k.dtype)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(k, u, g, beta, cu_seqlens=cu)
    actual = torch.randn(6, heads, width, width, device="cuda")
    actual[4] = float("nan")
    expected, saved = actual.clone(), actual.clone()
    expected[[4, 1]] = 0
    kwargs = dict(k=k, w=w, u=u, g=g, initial_state_indices=rows, cu_seqlens=cu)
    reference = chunk_gated_delta_rule_fwd_h(initial_state=expected, **kwargs)
    result = chunk_gated_delta_rule_fwd_h(initial_state=actual, zero_initial_state=True, **kwargs)
    for a, b in [(actual, expected), *zip(result, reference), (actual[[0, 2, 3, 5]], saved[[0, 2, 3, 5]])]:
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    with pytest.raises(AssertionError):
        chunk_gated_delta_rule_fwd_h(initial_state=actual, zero_initial_state=True, inplace_update=False, **kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_gdn_default_padding_and_sparse_indices_stay_zero(monkeypatch):
    from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o

    torch.manual_seed(42)
    k = torch.randn(1, 16, 8, 128, device="cuda", dtype=torch.bfloat16) * .1
    v = torch.randn(1, 16, 16, 128, device="cuda", dtype=k.dtype)
    beta = torch.rand(1, 16, 16, device="cuda", dtype=k.dtype)
    g = -torch.arange(16, device="cuda", dtype=torch.float32)[None, :, None].expand(1, 16, 16).contiguous()
    cu = torch.tensor([0, 6, 14], device="cuda", dtype=torch.int32)
    indices = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    _, _, A = chunk_gated_delta_rule_fwd_intra(k, v, g, beta, cu_seqlens=cu, chunk_indices=indices)
    assert not A[:, :6].contiguous().view(torch.uint8).any()
    assert not A[:, 14:].contiguous().view(torch.uint8).any()
    h = torch.randn(1, 2, 16, 128, 128, device="cuda", dtype=k.dtype)
    output = chunk_fwd_o(k, k, v, h, g, cu_seqlens=cu)
    assert not output[:, 14:].contiguous().view(torch.uint8).any()
    provided = torch.tensor([[0, 0], [1, 0]], device="cuda", dtype=torch.int32)
    monkeypatch.setattr("sglang.kernels.ops.attention.fla.chunk_o.prepare_chunk_indices",
                        lambda *_: pytest.fail("Caller-provided chunk indices must bypass GPU metadata preparation"))
    actual = chunk_fwd_o(k, k, v, h, g, cu_seqlens=cu, chunk_indices=provided)
    assert torch.equal(actual, output)


@pytest.mark.parametrize("case", ["eligible", "batch", "cold", "seam", "dummy", "prefix", "public", "naive", "long", "not_terminal", "initial"])
def test_short_global_structural_guard_is_cpu_only(case):
    import ast
    from pathlib import Path
    from types import SimpleNamespace as NS
    path = Path(__file__).resolve().parents[2] / "python/nebula/integrations/sglang/attention/gdn.py"
    tree = ast.parse(path.read_text())
    node = next((n for n in tree.body if getattr(n, "name", None) == "_short_global_plan"), None)
    if node is None:
        actual = None
    else:
        ns = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
        actual = ns["_short_global_plan"]
    system = NS(request=0, role="system", local=False, kind="link", row_start=0,
                real_row_start=0, row_end=14, span=(0,14), real_positions=tuple(range(14)), cache_only=False)
    query = NS(request=0, role="query", local=False, kind="link", row_start=14,
               real_row_start=14, row_end=23, span=(30,39), real_positions=tuple(range(30,39)), cache_only=False)
    req = NS(origin_input_ids=[0]*39, uni_used_radix=False, pic_hit_seam_positions={},
             pic_miss_segments=[(0,14),(30,39)], pic_hit_segments=[(14,30,b"doc")],
             pic_miss_segment_slots={(0,14):(None,None,None),(30,39):(None,None,None)})
    settings = NS(compose="transition", position_correction=False, recompute_positions=False,
                  has_recompute_budget=False, dummy_tokens=0, dummy_content=None)
    fb = NS(batch_size=1, pic_reqs=[req], pic_algorithm=NS(settings=settings),
            pic_segment_forward=NS(works=[system,query], input_ids=NS(numel=lambda:23)))
    orders = [[(1,0,0),(0,1,None),(1,1,1)]]
    if case == "batch": fb.batch_size=2
    elif case == "cold": system.kind="compile"
    elif case == "seam": req.pic_hit_seam_positions={(14,30):[14]}
    elif case == "dummy": settings.dummy_tokens=1
    elif case == "prefix": req.uni_used_radix=True
    elif case == "public": req.pic_miss_segment_slots[(0,14)]=(None,object(),None)
    elif case == "naive": settings.compose="addition"
    elif case == "long": query.row_end=79
    elif case == "not_terminal": req.origin_input_ids.append(0)
    elif case == "initial": orders[0].insert(0,(0,2,None))
    got = None if actual is None else actual(fb, orders)
    assert got == ((14, [[(0,1,None)]]) if case == "eligible" else None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("docs,query_len", [(4,9), (8,64)])
def test_short_global_native_recurrence_keeps_layer_state_and_tails(monkeypatch, docs, query_len):
    from types import SimpleNamespace as NS
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
    from nebula.integrations.sglang.attention import gdn
    from nebula.integrations.sglang.execution.segment_forward import SegmentForward, SegmentWork

    torch.manual_seed(842)
    system_len, channels, tokens = 14, 8192, 14 + query_len
    algorithm = HYPICAlgorithm(HYPICSetting(position_correction=False, recompute_tokens=0))
    query_start, logical_end = 14 + 16 * docs, 14 + 16 * docs + query_len
    spans = [(14+16*i,30+16*i) for i in range(docs)]
    entries = {str(i).encode(): NS(mamba_state_slot=i+1) for i in range(docs)}
    req = NS(origin_input_ids=[0]*logical_end, uni_used_radix=False,
        pic_hit_seam_positions={}, pic_hit_segments=[(*span,key) for span,key in zip(spans,entries)],
        pic_segment_entries=entries, pic_miss_segments=[(0,14),(query_start,logical_end)],
        pic_miss_segment_slots={(0,14):(None,None,None),(query_start,logical_end):(None,None,None)})
    works = [SegmentWork(0,(0,14),"system",False,"link",0,0,14,tuple(range(14))),
             SegmentWork(0,(query_start,logical_end),"query",False,"link",14,14,tokens,
                         tuple(range(query_start,logical_end)))]
    plan = SegmentForward(torch.zeros(tokens,device="cuda",dtype=torch.long),
        torch.arange(tokens,device="cuda"), torch.arange(tokens,device="cuda"), [tokens], works)
    fb = NS(batch_size=1, pic_algorithm=algorithm, pic_segment_forward=plan, pic_reqs=[req])
    qkv = torch.randn(tokens,channels,device="cuda",dtype=torch.bfloat16)
    a = torch.randn(tokens,32,device="cuda",dtype=torch.bfloat16)*.25-2
    b = torch.randn_like(a)
    layer = NS(layer_id=0, activation="silu", A_log=torch.full((32,),-2.,device="cuda"),
        dt_bias=torch.zeros(32,device="cuda"), q_dim=2048,k_dim=2048,v_dim=4096,
        num_q_heads=16,num_k_heads=16,num_v_heads=32,
        head_q_dim=128,head_k_dim=128,head_v_dim=128,
        conv_weights=torch.randn(channels,4,device="cuda",dtype=torch.bfloat16)*.05,bias=None)
    temporal = torch.randn(docs+2,32,128,128,device="cuda")*.1
    transition = torch.randn_like(temporal)*.002 + torch.eye(128,device="cuda")*.98
    conv = torch.randn(docs+2,channels,3,device="cuda",dtype=torch.bfloat16)*.1
    tails = torch.randn_like(conv)*.1
    saved_input, saved_locations = qkv.clone(), plan.out_cache_loc.clone()
    native_recurrent, native_h = gdn._fla_recurrent, gdn._fla_fwd_h
    recurrent_calls, h_calls = [], []
    def recurrent(*args, **kw):
        recurrent_calls.append(args[0].shape[1])
        return native_recurrent(*args, **kw)
    def fwd_h(*args, **kw):
        h_calls.append(1)
        return native_h(*args, **kw)
    monkeypatch.setattr(gdn, "_fla_recurrent", recurrent)
    monkeypatch.setattr(gdn, "_fla_fwd_h", fwd_h)

    def run(reference):
        cache = NS(temporal=temporal.clone(), transition=transition.clone(),
                   conv=[conv.clone()], conv_tails=[tails.clone()])
        backend = gdn.GDNPICMixin()
        backend.req_to_token_pool = NS(mamba2_layer_cache=lambda _:cache)
        backend.forward_metadata = NS(mamba_cache_indices=torch.tensor([0],device="cuda"))
        backend.init_pic_metadata(fb)
        assert backend._pic_short_global is not None
        if reference: backend._pic_short_global=None
        output = torch.full((1,tokens+1,32,128), 13.,device="cuda",dtype=torch.bfloat16)
        recurrent_calls.clear(); h_calls.clear()
        actual = backend._forward_extend_composed(layer,fb,qkv,a,b,linear_attn_output=output[:,:tokens])
        assert actual.data_ptr()==output.data_ptr()
        assert recurrent_calls == ([] if reference else [14,query_len])
        assert len(h_calls)==(2 if reference else 0)  # No successful fallback can pass.
        assert torch.equal(output[:,tokens:], torch.full_like(output[:,tokens:],13.))
        return actual.clone(),cache

    expected, expected_cache = run(True)
    actual, actual_cache = run(False)
    # Same upstream native-GDN comparison standard as the TEMP prototype, not byte equality.
    out_error=(actual.float()-expected.float()).abs()
    state_error=(actual_cache.temporal[0]-expected_cache.temporal[0]).abs()
    assert out_error.max().item()<2e-3 and out_error.mean().item()<6e-5
    assert state_error.max().item()<2e-2 and state_error.mean().item()<6e-4
    assert torch.equal(actual_cache.temporal[1:],temporal[1:])
    assert torch.equal(actual_cache.transition,transition)
    assert torch.equal(actual_cache.conv[0],expected_cache.conv[0])
    assert torch.equal(actual_cache.conv[0][1:],conv[1:])
    assert torch.equal(actual_cache.conv_tails[0],expected_cache.conv_tails[0])
    assert torch.equal(actual_cache.conv_tails[0],tails)
    assert torch.equal(qkv,saved_input) and torch.equal(plan.out_cache_loc,saved_locations)


@pytest.mark.parametrize("case", ["eligible", "duplicate", "settled", "no_public", "no_slot", "nonint", "negative"])
def test_direct_cold_targets_require_fresh_allocation_receipts(case):
    import ast
    from pathlib import Path
    from types import SimpleNamespace as NS
    path=Path(__file__).resolve().parents[2]/"python/nebula/integrations/sglang/attention/gdn.py"
    tree=ast.parse(path.read_text())
    node=next((n for n in tree.body if getattr(n,"name",None)=="_direct_cold_targets"),None)
    reqs=[NS(pic_miss_segment_slots={(0,9):(None,object(),slot)},pic_settled_miss_segments=set())
          for slot in (5,8)]
    works=[NS(request=i,span=(0,9)) for i in range(2)]
    batch=NS(pic_reqs=reqs,pic_segment_forward=NS(works=works))
    if case=="duplicate": reqs[1].pic_miss_segment_slots[(0,9)]=(None,object(),5)
    elif case=="settled": reqs[0].pic_settled_miss_segments.add((0,9))
    elif case=="no_public": reqs[0].pic_miss_segment_slots[(0,9)]=(None,None,5)
    elif case=="no_slot": reqs[0].pic_miss_segment_slots[(0,9)]=(None,object(),None)
    elif case=="nonint": reqs[0].pic_miss_segment_slots[(0,9)]=(None,object(),object())
    elif case=="negative": reqs[0].pic_miss_segment_slots[(0,9)]=(None,object(),-1)
    got=None
    if node is not None:
        ns={};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),ns)
        got=ns["_direct_cold_targets"](batch)
    assert got==((5,8) if case=="eligible" else None)


def _make_direct_cold_case(lengths, strided):
    """Existing GDN layer helpers, with fresh nonconsecutive public state slots."""
    from types import SimpleNamespace as NS
    from nebula.algorithms.hypic import HYPICAlgorithm,HYPICSetting
    from nebula.integrations.sglang.attention import gdn
    from nebula.integrations.sglang.execution.segment_forward import SegmentForward,SegmentWork
    count,heads,width,channels=len(lengths),32,128,8192
    tokens=sum(lengths);pool_slots=3*count+3
    targets=[2*count+1,count+2,3*count+1][:count]
    assert len(set(targets))==count and min(targets)>=count
    algorithm=HYPICAlgorithm(HYPICSetting(position_correction=False,recompute_tokens=0))
    works=[];reqs=[];cursor=0
    for i,(length,slot) in enumerate(zip(lengths,targets)):
        span=(0,length)
        works.append(SegmentWork(i,span,"chunk",True,"compile",cursor,cursor,cursor+length,tuple(range(length))))
        reqs.append(NS(origin_input_ids=[0]*length,pic_scatter_single_seg=True,
            extend_end=length,inflight_middle_chunks=0,pending_bootstrap=False,
            pic_hit_segments=[],pic_segment_entries={},pic_miss_segments=[span],
            pic_miss_segment_slots={span:(None,torch.arange(length,device="cuda"),slot)},
            pic_settled_miss_segments=set(),uni_used_radix=False))
        cursor+=length
    plan=SegmentForward(torch.zeros(tokens,device="cuda",dtype=torch.long),torch.arange(tokens,device="cuda"),
                        torch.arange(tokens,device="cuda"),list(lengths),works)
    batch=NS(batch_size=count,pic_algorithm=algorithm,pic_segment_forward=plan,pic_reqs=reqs)
    qkv=torch.randn(tokens,channels,device="cuda",dtype=torch.bfloat16)
    a=torch.randn(tokens,heads,device="cuda",dtype=torch.bfloat16);b=torch.randn_like(a)
    layer=NS(layer_id=0,activation="silu",A_log=torch.zeros(heads,device="cuda"),
        dt_bias=torch.zeros(heads,device="cuda"),q_dim=2048,k_dim=2048,v_dim=4096,
        num_q_heads=16,num_k_heads=16,num_v_heads=heads,head_q_dim=width,head_k_dim=width,head_v_dim=width,
        conv_weights=torch.randn(channels,4,device="cuda",dtype=torch.bfloat16)*.05,bias=None)
    inner=heads*width*width
    s_storage=torch.randn(pool_slots,inner+(64 if strided else 0),device="cuda")
    t_storage=torch.randn(pool_slots,inner+(128 if strided else 0),device="cuda")
    s_storage[targets,:inner]=float("nan");t_storage[targets,:inner]=float("nan")
    conv=torch.randn(pool_slots,channels,3,device="cuda",dtype=torch.bfloat16)
    tails=torch.randn_like(conv)
    caches=[];backends=[];stores=[]
    for reference in (True,False):
        s,t=s_storage.clone(),t_storage.clone()
        cache=NS(temporal=s[:,:inner].view(pool_slots,heads,width,width),
            transition=t[:,:inner].view(pool_slots,heads,width,width),
            conv=[conv.clone()],conv_tails=[tails.clone()])
        backend=gdn.GDNPICMixin()
        backend.req_to_token_pool=NS(mamba2_layer_cache=lambda _,c=cache:c)
        backend.forward_metadata=NS(mamba_cache_indices=torch.arange(count,device="cuda"))
        backend._model_runner=NS(server_args=NS(disaggregation_mode="prefill"))
        backend.init_pic_metadata(batch)
        assert backend._pic_isolated_compile and backend._pic_terminal_scatter
        assert backend._pic_direct_cold_targets==tuple(targets)
        if reference:backend._pic_direct_cold_targets=None
        caches.append(cache);backends.append(backend);stores.append((s,t))
    def run(reference):
        backend=backends[0 if reference else 1]
        return backend._forward_extend_composed(layer,batch,qkv,a,b)
    return NS(run=run,gdn=gdn,targets=targets,caches=caches,backends=backends,stores=stores,
              saved=(s_storage,t_storage,conv,tails),inner=inner,count=count,batch=batch)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
@pytest.mark.parametrize("lengths,strided", [((5,64,79),True),((239,240,238),True),((16,),False)])
def test_direct_cold_state_matches_original_pool_copies_bitwise(monkeypatch,lengths,strided):
    torch.manual_seed(351)
    case=_make_direct_cold_case(lengths,strided)
    native=case.gdn._fla_fwd_h
    captured=[];destinations=[]
    def fwd_h(*args,**kw):
        destinations.append((kw["initial_state"],kw.get("transition_state"),kw["initial_state_indices"]))
        h,v=native(*args,**kw)
        captured.append((h.clone(),v.clone()))
        return h,v
    monkeypatch.setattr(case.gdn,"_fla_fwd_h",fwd_h)
    expected=case.run(True).clone();actual=case.run(False).clone()
    def byteeq(a,b):return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    assert len(captured)==2  # H1 remains skipped; no successful fallback can pass.
    assert destinations[0][0] is case.backends[0]._pic_recompute_temp_states
    assert destinations[1][0] is case.caches[1].temporal
    assert destinations[1][1] is case.caches[1].transition
    assert destinations[1][2] is case.backends[1]._pic_compute_persist_dst
    assert byteeq(expected,actual)
    for left,right in zip(captured[0],captured[1]):assert byteeq(left,right)
    for name in ("temporal","transition"):
        assert byteeq(getattr(case.caches[0],name),getattr(case.caches[1],name))
    for name in ("conv","conv_tails"):
        assert byteeq(getattr(case.caches[0],name)[0],getattr(case.caches[1],name)[0])
    untouched=[i for i in range(case.stores[0][0].shape[0]) if i not in case.targets]
    for s,t in case.stores:
        assert byteeq(s[untouched],case.saved[0][untouched])
        assert byteeq(t[untouched],case.saved[1][untouched])
        assert byteeq(s[:,case.inner:],case.saved[0][:,case.inner:])
        assert byteeq(t[:,case.inner:],case.saved[1][:,case.inner:])
    assert byteeq(case.caches[1].conv[0],case.saved[2])
    assert byteeq(case.caches[1].conv_tails[0][untouched],case.saved[3][untouched])


@pytest.mark.parametrize("case", ["strided", "alias", "dtype", "inner_stride", "bounds"])
def test_direct_cold_pool_guard_accepts_only_native_slot_layout(case):
    import ast
    from pathlib import Path
    from types import SimpleNamespace as NS
    path=Path(__file__).resolve().parents[2]/"python/nebula/integrations/sglang/attention/gdn.py"
    tree=ast.parse(path.read_text())
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=="direct" for t in n.targets))
    states=torch.empty_strided((12,2,128,128),(32832,16384,128,1))
    transitions=torch.empty_strided((12,2,128,128),(32960,16384,128,1))
    targets=(7,5,10)
    if case=="alias":transitions=states
    elif case=="dtype":transitions=transitions.bfloat16()
    elif case=="inner_stride":transitions=transitions.transpose(-1,-2)
    elif case=="bounds":targets=(12,)
    ns=dict(targets=targets,q_normed=NS(is_cuda=True),torch=torch,ssm_states=states,
        transition_pool=transitions,device=states.device,
        layer=NS(num_v_heads=2,head_v_dim=128,head_k_dim=128),inner=(16384,128,1))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),ns)
    assert ns["direct"]==(case=="strided")
