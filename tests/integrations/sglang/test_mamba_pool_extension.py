"""Persistent Mamba extensions share allocation, slot, snapshot, and RDMA rules."""

from contextlib import contextmanager
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch

from nebula.algorithms.interface import PICSetting
from nebula.integrations.sglang.cache.mamba_pool import NebulaMambaPool
from sglang.srt.mem_cache import memory_pool


@pytest.fixture
def pool_factory(monkeypatch):
    active = False

    @contextmanager
    def region(_):
        nonlocal active
        active = True
        try:
            yield
        finally:
            active = False

    monkeypatch.setattr(
        memory_pool.TorchMemorySaverAdapter,
        "create",
        lambda **_: SimpleNamespace(region=region),
    )
    monkeypatch.setattr(
        memory_pool, "maybe_init_custom_mem_pool", lambda **_: (False, None, None)
    )
    monkeypatch.setattr(memory_pool, "_is_cpu", False)
    monkeypatch.setattr(memory_pool, "_is_npu", False)
    zeros = torch.zeros

    def allocate(*args, **kwargs):
        assert active, "persistent buffers must be allocated in the native memory region"
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", allocate)
    params = SimpleNamespace(
        shape=SimpleNamespace(conv=[(3, 2)], temporal=(2, 3, 4)),
        dtype=SimpleNamespace(conv=torch.float32, temporal=torch.float32),
    )

    def build(cls, **kwargs):
        try:
            return cls(
                size=3,
                spec_state_size=0,
                cache_params=params,
                mamba_layer_ids=[0, 1],
                device="cpu",
                **kwargs,
            )
        finally:
            monkeypatch.setattr(torch, "zeros", zeros)

    return build


@pytest.mark.parametrize("mode", [None, "addition", "transition"])
def test_plugin_allocation_and_native_slot_lifecycle(pool_factory, mode):
    settings = PICSetting(
        needs_transition_state=mode == "transition", needs_conv_tails=mode is not None,
    )
    pool = pool_factory(
        NebulaMambaPool, **({"transition": settings.needs_transition_state, "conv_tails": settings.needs_conv_tails}
                            if mode is not None else {}),
    )
    state = pool.mamba_cache
    assert (state.transition is not None) == (mode == "transition")
    assert (state.conv_tails is not None) == (mode is not None)
    if state.transition is not None:
        assert state.transition.shape == (2, 4, 2, 4, 4)
        assert state.transition.dtype is torch.float32
    if state.conv_tails is not None:
        assert state.conv_tails[0].shape == (2, 4, 3, 2)
        layer = pool.mamba2_layer_cache(0)
        assert layer.conv_tails[0].data_ptr() == state.conv_tails[0][0].data_ptr()
    assert [field.name for field in fields(state)] == [
        *[field.name for field in fields(memory_pool.MambaPool.State)],
        "transition", "conv_tails",
    ]
    tensors = list(pool.iter_persistent_state())
    ptrs = [tensor.data_ptr() for _, tensor in tensors]
    for index, (_, tensor) in enumerate(tensors, start=1):
        tensor[:, 0] = index
    src, dst = torch.tensor([0]), torch.tensor([1])
    pool.copy_from(src, dst)
    snapshot = pool.get_cpu_copy(dst)
    assert len(snapshot) == (3 if mode is not None else 2)
    if mode is not None:
        assert len(snapshot[2]) == 1
        assert len(snapshot[2][0]) == (2 if mode == "transition" else 1)
    pool.clear_slots(dst)
    pool.load_cpu_copy(snapshot, dst)
    for index, (_, tensor) in enumerate(tensors, start=1):
        assert torch.all(tensor[:, dst] == index)
    assert [tensor.data_ptr() for _, tensor in pool.iter_persistent_state()] == ptrs
    assert pool.mem_usage == sum(tensor.nbytes for _, tensor in tensors) / memory_pool.GB
    entries = list(pool._iter_transfer_state_entries())
    pd_indices = pool.get_pic_mamba_pd_entry_indices()
    assert [entries[index][0] for index in pd_indices] == ["conv", "conv", "temporal", "temporal"]
    assert [entries[index][3] for index in pd_indices] == [0, 1, 0, 1]
    # Projection metadata does not remove PIC state from registration/scatter.
    assert len(entries) == 4 + (4 if mode == "transition" else 2 if mode else 0)
    (info,) = pool.get_device_pool_infos()
    assert [tensor.data_ptr() for tensor in info.buffer_info.extra_checkpoint_buffers] == [
        tensor[layer].data_ptr()
        for name, tensor in tensors if name in {"transition", "conv_tails"}
        for layer in range(pool.num_mamba_layers)
    ]

    from nebula.integrations.sglang.plugin import _extra_mamba_state_bytes

    config = SimpleNamespace(mamba2_cache_params=SimpleNamespace(
        shape=pool._pic_state_shape,
        dtype=SimpleNamespace(conv=pool._pic_conv_dtype, temporal=pool._pic_temporal_dtype),
        layers=range(pool._pic_shape_prefix[0]),
    ))
    extra = _extra_mamba_state_bytes(
        SimpleNamespace(mambaish_config=config), settings,
    )
    allocated = sum(t.nbytes for name, t in tensors if name in {"transition", "conv_tails"})
    assert extra * (pool.size + 1) == allocated


def test_native_state_and_snapshot_stay_upstream_shaped(pool_factory):
    pool = pool_factory(memory_pool.MambaPool)
    assert type(pool.mamba_cache) is memory_pool.MambaPool.State
    assert not hasattr(pool.mamba_cache, "transition")
    assert len(pool.get_cpu_copy(torch.tensor([0]))) == 2
    with pytest.raises(ValueError):
        pool.load_cpu_copy((), torch.tensor([0]))


def test_extensions_use_raw_config_shapes_and_dtypes(pool_factory):
    pool = pool_factory(NebulaMambaPool, transition=True, conv_tails=True)
    transformed = pool._make_state(
        conv=[pool.mamba_cache.conv[0].transpose(-1, -2).to(torch.float64)],
        temporal=pool.mamba_cache.temporal.transpose(-1, -2).to(torch.float64),
    )
    assert transformed.transition.shape == (2, 4, 2, 4, 4)
    assert transformed.transition.dtype is torch.float32
    assert transformed.conv_tails[0].shape == (2, 4, 3, 2)
    assert transformed.conv_tails[0].dtype is torch.float32


def test_speculative_state_keeps_type_order_and_only_persistent_rdma(pool_factory):
    pool = pool_factory(NebulaMambaPool, transition=True, conv_tails=True)
    pool.mamba_cache = pool.SpeculativeState(
        **vars(pool.mamba_cache),
        intermediate_ssm=torch.zeros((2, 1, 1, 2, 3, 4)),
        intermediate_conv_window=[torch.zeros((2, 1, 1, 3, 2))],
    )
    assert isinstance(pool.mamba_cache, memory_pool.MambaPool.SpeculativeState)
    assert set(field.name for field in fields(pool.mamba_cache)) == {
        *[field.name for field in fields(memory_pool.MambaPool.SpeculativeState)],
        "transition", "conv_tails",
    }
    names = [name for name, _ in pool.iter_persistent_state()]
    assert names == ["conv", "temporal", "transition", "conv_tails"]
    state = pool.mamba2_layer_cache(1)
    assert isinstance(state, pool.SpeculativeState)
    assert state.transition.data_ptr() == pool.mamba_cache.transition[1].data_ptr()
    ptrs, _, item_lens = pool.get_contiguous_buf_infos()
    assert len(pool.get_state_dim_per_tensor()) == len(ptrs) == len(item_lens) == 8


@pytest.mark.parametrize("layout", ["layer_first", "invalid"])
def test_host_pool_rejects_unreachable_layout_before_buffer_allocation(layout):
    from nebula.integrations.sglang.cache.mamba_host_pool import NebulaMambaPoolHost

    device_pool = SimpleNamespace(_persistent_state_fields=lambda: [])
    with pytest.raises(ValueError, match="Unsupported Mamba host layout"):
        NebulaMambaPoolHost(device_pool, 2, 0, layout=layout)


def test_packed_host_pages_and_registration_match_native_device_state(pool_factory, monkeypatch):
    from nebula.integrations.sglang.cache import mamba_host_pool

    pool = pool_factory(NebulaMambaPool, transition=True, conv_tails=True)
    monkeypatch.setitem(
        mamba_host_pool.ALLOC_MEMORY_FUNCS, "cpu",
        lambda dims, dtype, **_: torch.empty(dims, dtype=dtype),
    )
    host = mamba_host_pool.NebulaMambaPoolHost(
        pool, 2, 0, pin_memory=False, device="cpu", layout="page_first",
    )
    infos = host.host_state_buf_infos()
    _, _, device_item_lens = pool.get_contiguous_buf_infos()
    assert [item_len for _, item_len in infos] == device_item_lens
    buffers = host.get_hybrid_pool_buffer()
    assert all(buffer.is_contiguous() for buffer in buffers)
    assert sum(buffer.nbytes for buffer in buffers) == host.size * host.size_per_token
    for index, buffer in enumerate(buffers):
        buffer[1].fill_(index + 1)
        buffer[2].zero_()
    page = host.get_data_page(1)
    host.set_from_flat_data_page(2, page)
    for buffer in buffers:
        assert torch.equal(buffer[1], buffer[2])


@pytest.mark.parametrize("pic", [False, True])
def test_packed_draft_layers_require_matching_device_pointer_tables(pool_factory, monkeypatch, pic):
    from nebula.integrations.sglang.cache import mamba_host_pool

    pool = pool_factory(NebulaMambaPool, transition=pic, conv_tails=pic)
    (info,) = pool.get_device_pool_infos()
    target = info.buffer_info
    draft = type(target)(
        temporal=target.temporal[:1],
        conv=tuple(tensor[:1] for tensor in target.conv),
        extra_checkpoint_buffers=tuple(
            tensor[0] for name, tensor in pool.iter_persistent_state()
            if name in ("transition", "conv_tails")
        ),
    )
    monkeypatch.setitem(
        mamba_host_pool.ALLOC_MEMORY_FUNCS, "cpu",
        lambda dims, dtype, **_: torch.empty(dims, dtype=dtype),
    )
    kwargs = dict(layout="page_first", pin_memory=False, mtp_draft_buffer_infos=(draft,))
    if pic:
        # Counts agree, but target-only PIC pointer tables lack the draft row.
        with pytest.raises(ValueError, match="matching target checkpoint layers"):
            mamba_host_pool.NebulaMambaPoolHost(pool, 2, 0, **kwargs)
    else:
        host = mamba_host_pool.NebulaMambaPoolHost(pool, 2, 0, **kwargs)
        assert host.num_mamba_layers == pool.num_mamba_layers + 1
        assert host.temporal_device_layers[-1].data_ptr() == draft.temporal[0].data_ptr()


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires CUDA")),
])
@pytest.mark.parametrize("kind,values", [
    ("int64", [1, 4]), ("int32", [1, 1, -1]),
    ("scalar", 3), ("empty", []), ("list", [0, -1]),
])
def test_pic_sibling_reset_preserves_bytes_and_non_target_slots(device, kind, values):
    from nebula.integrations.sglang.cache.mamba_pool import _PICSlotState

    transition = torch.arange(1, 577, dtype=torch.float32, device=device).reshape(3, 6, 2, 4, 4)
    tails = torch.arange(1, 271, dtype=torch.float32, device=device).reshape(3, 6, 5, 3).to(torch.bfloat16)
    tensors = [transition, tails]
    before = [tensor.clone() for tensor in tensors]
    expected = [tensor.clone() for tensor in tensors]
    indices = values if kind == "list" else torch.tensor(
        values, dtype=torch.int32 if kind == "int32" else torch.int64, device=device,
    )
    for tensor in expected:
        tensor[:, indices] = 0
    pointers = [tensor.data_ptr() for tensor in tensors]
    sibling = _PICSlotState(SimpleNamespace(mamba_layer_ids=[0, 4, 9]),
                           SimpleNamespace(transition=transition, conv_tails=[tails]))

    sibling.reset_slots(indices)

    slots = values if isinstance(values, list) else [values]
    untouched = [i for i in range(6) if i not in {slot % 6 for slot in slots}]
    for actual, original, reference in zip(tensors, before, expected):
        assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
        assert torch.equal(actual[:, untouched].contiguous().view(torch.uint8),
                           original[:, untouched].contiguous().view(torch.uint8))
    assert [tensor.data_ptr() for tensor in tensors] == pointers
