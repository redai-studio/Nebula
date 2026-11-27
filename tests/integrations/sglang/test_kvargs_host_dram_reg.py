"""Offline self-check for Nebula host-tier NIXL DRAM registration (P1.3).

Both pieces are mock-based (no CUDA, no real NIXL backend):

1. ``setup_host_kv_args`` -- threads host KV/mamba pool pointers onto KVArgs
   when a host tier is present (Nebula HiCache-controller HostPoolGroup OR
   native ``*_pool_host`` attrs), leaves them EMPTY when off (inv-5). It must
   register the WHOLE contiguous buffer (all slots), not the per-layer/per-slot
   view, and must work for an MHA host pool that has NO get_contiguous_buf_infos.
2. The NIXL manager adapter registers host addrs as "DRAM"
   and sets ``host_kv_descs`` / ``host_state_descs`` ONLY when present; the OFF
   path issues NO extra register_memory calls and sets no host descs (inv-5).

Runs on QS at gate P1.8 (needs the full sglang + nixl stack). Locally we only
py_compile it.

Run: python tests/integrations/sglang/test_kvargs_host_dram_reg.py
"""

import types

from sglang.srt.disaggregation.base.conn import KVArgs
from nebula.integrations.sglang.transfer.transport import _whole_buffer_reg, setup_host_kv_args
from sglang.srt.mem_cache.hicache_storage import PoolName


class _FakeBuf:
    def __init__(self, ptr, nbytes):
        self._ptr = ptr
        self.nbytes = nbytes

    def data_ptr(self):
        return self._ptr


# Whole buffers are deliberately MUCH larger than any per-layer slot view, so a
# regression back to a per-layer/slot-0 accessor would change the asserted lens.
_MHA_WHOLE = _FakeBuf(0xA000, 1 << 20)  # single (2, layer, size, ...) tensor
_MHA_K_REFS = [_FakeBuf(0xA000, 512), _FakeBuf(0xA100, 512)]  # per-layer views
_MHA_V_REFS = [_FakeBuf(0xB000, 512), _FakeBuf(0xB100, 512)]


class _FakeMHAHost:
    """MHA host: NO get_contiguous_buf_infos (matches the real MHA host, so a
    revert to it -> AttributeError = bug 1 caught). Whole buffer covers all
    slots; per-layer refs are the addressing hint."""

    k_data_refs = _MHA_K_REFS
    v_data_refs = _MHA_V_REFS

    kv_buffer = _MHA_WHOLE


def _fake_mla_host():
    # MLA host: exposes get_contiguous_buf_infos (per-layer addressing) AND the
    # whole-buffer accessor.
    whole = _FakeBuf(0xC000, 1 << 20)
    return types.SimpleNamespace(
        get_contiguous_buf_infos=lambda: ([0xC000, 0xC800], [8, 8], [4, 4]),
        kv_buffer=whole,
    )


def _fake_mamba_host():
    return types.SimpleNamespace(
        host_state_buf_infos=lambda: [(111, 7), (222, 7)],
        get_hybrid_pool_buffer=lambda: [_FakeBuf(333, 4096), _FakeBuf(444, 4096)],
    )


def _pic_tree_cache(kv_host, mamba_host):
    entry_map = {
        PoolName.KV: types.SimpleNamespace(host_pool=kv_host),
        PoolName.MAMBA: types.SimpleNamespace(host_pool=mamba_host),
    }
    ctrl = types.SimpleNamespace(
        mem_pool_host=types.SimpleNamespace(entry_map=entry_map)
    )
    return types.SimpleNamespace(_hicache_controller=ctrl)


def _assert_mamba_filled(kv_args):
    # flat host_state_buf_infos ptrs (P1.4 addressing)
    assert kv_args.host_state_data_ptrs == [111, 222], kv_args.host_state_data_ptrs
    # whole subtensor buffers (registration coverage)
    assert kv_args.host_state_reg_ptrs == [333, 444], kv_args.host_state_reg_ptrs
    assert kv_args.host_state_reg_lens == [4096, 4096], kv_args.host_state_reg_lens


def test_setup_mha_host_pic_path():
    # MHA host has NO get_contiguous_buf_infos -> must not crash (bug 1) and must
    # register the WHOLE buffer (bug 2), with per-layer refs as addressing hint.
    kv_args = KVArgs()
    setup_host_kv_args(kv_args, _pic_tree_cache(_FakeMHAHost(), _fake_mamba_host()))
    # addressing hint = k_data_refs + v_data_refs, per layer
    assert kv_args.host_kv_data_ptrs == [0xA000, 0xA100, 0xB000, 0xB100], (
        kv_args.host_kv_data_ptrs
    )
    # registration = whole buffer, covering ALL slots (len == whole, not 512)
    assert kv_args.host_kv_reg_ptrs == [0xA000], kv_args.host_kv_reg_ptrs
    assert kv_args.host_kv_reg_lens == [1 << 20], kv_args.host_kv_reg_lens
    _assert_mamba_filled(kv_args)


def test_setup_mla_host_native_path():
    kv_args = KVArgs()
    tree_cache = types.SimpleNamespace(
        full_kv_pool_host=_fake_mla_host(),
        mamba_pool_host=_fake_mamba_host(),
    )
    setup_host_kv_args(kv_args, tree_cache)
    assert kv_args.host_kv_data_ptrs == [0xC000, 0xC800], kv_args.host_kv_data_ptrs
    assert kv_args.host_kv_reg_ptrs == [0xC000], kv_args.host_kv_reg_ptrs
    assert kv_args.host_kv_reg_lens == [1 << 20], kv_args.host_kv_reg_lens
    _assert_mamba_filled(kv_args)


def test_setup_host_kv_args_off_is_empty():
    # inv-5: no host tier -> every host field stays at its empty default.
    kv_args = KVArgs()
    setup_host_kv_args(kv_args, None)
    for name in (
        "host_kv_data_ptrs",
        "host_kv_reg_ptrs",
        "host_kv_reg_lens",
        "host_state_data_ptrs",
        "host_state_reg_ptrs",
        "host_state_reg_lens",
    ):
        assert getattr(kv_args, name) == [], name


def test_kvargs_defaults_not_shared():
    a, b = KVArgs(), KVArgs()
    setup_host_kv_args(a, None)
    setup_host_kv_args(b, None)
    a.host_kv_reg_ptrs.append(1)
    assert b.host_kv_reg_ptrs == [], b.host_kv_reg_ptrs


class _MockAgent:
    """Records every register_memory(addrs, mem_type) call; returns a truthy
    desc handle so the manager's `if not descs` guards pass."""

    def __init__(self):
        self.calls = []

    def register_memory(self, addrs, mem_type):
        self.calls.append((list(addrs), mem_type))
        return f"desc:{mem_type}:{len(addrs)}"


def _base_kv_args():
    kv_args = KVArgs()
    kv_args.gpu_id = 0
    kv_args.kv_data_ptrs = [0x1000]
    kv_args.kv_data_lens = [4096]
    kv_args.kv_data_mem_kinds = ["VRAM"]
    kv_args.aux_data_ptrs = [0x2000]
    kv_args.aux_data_lens = [256]
    kv_args.state_data_ptrs = []
    kv_args.state_data_lens = []
    return kv_args


def _run_register(kv_args):
    from nebula.integrations.sglang.transfer.nixl import NebulaNixlKVManager

    agent = _MockAgent()
    fake_self = object.__new__(NebulaNixlKVManager)
    fake_self.kv_args, fake_self.agent = kv_args, agent
    fake_self.register_buffer_to_engine()
    return fake_self, agent


def test_register_host_present_registers_dram():
    kv_args = _base_kv_args()
    kv_args.host_kv_reg_ptrs = [0x100, 0x200]
    kv_args.host_kv_reg_lens = [1 << 20, 1 << 20]
    kv_args.host_state_reg_ptrs = [0x300]
    kv_args.host_state_reg_lens = [4096]

    fake_self, agent = _run_register(kv_args)

    dram_calls = [addrs for addrs, mem in agent.calls if mem == "DRAM"]
    # aux (pre-existing) + host_kv + host_state
    assert len(dram_calls) == 3, agent.calls
    assert dram_calls[1] == [
        (0x100, 1 << 20, 0, ""),
        (0x200, 1 << 20, 0, ""),
    ], dram_calls[1]
    assert dram_calls[2] == [(0x300, 4096, 0, "")], dram_calls[2]
    assert fake_self.host_kv_descs, fake_self.host_kv_descs
    assert fake_self.host_state_descs, fake_self.host_state_descs


def test_register_host_absent_is_bit_identical():
    # inv-5: OFF path -> only the pre-existing kv(VRAM)+aux(DRAM) registrations,
    # no host descs attribute created at all.
    kv_args = _base_kv_args()  # host fields all empty defaults
    fake_self, agent = _run_register(kv_args)

    mem_types = [mem for _, mem in agent.calls]
    assert mem_types == ["VRAM", "DRAM"], mem_types  # kv, aux only -- no host
    assert not hasattr(fake_self, "host_kv_descs")
    assert not hasattr(fake_self, "host_state_descs")


def test_register_host_failure_is_not_swallowed():
    from nebula.integrations.sglang.transfer.transport import register_host_buffers

    args = _base_kv_args()
    args.host_kv_reg_ptrs = [0x100]
    args.host_kv_reg_lens = [4096]
    manager = types.SimpleNamespace(
        kv_args=args, agent=types.SimpleNamespace(register_memory=lambda *a: None)
    )
    try:
        register_host_buffers(manager)
    except RuntimeError as exc:
        assert "host kv" in str(exc)
    else:
        raise AssertionError("failed NIXL host registration must stop startup")


if __name__ == "__main__":
    test_setup_mha_host_pic_path()
    test_setup_mla_host_native_path()
    test_setup_host_kv_args_off_is_empty()
    test_kvargs_defaults_not_shared()
    test_register_host_present_registers_dram()
    test_register_host_absent_is_bit_identical()
    print(
        "OK: MHA/MLA host -> whole-buffer DRAM registration + per-layer "
        "addressing hint; off -> empty + no host registration (inv-5)"
    )


def test_whole_buffer_registration_uses_public_tensor_tuple_and_empty_buffers():
    first, second = _FakeBuf(11, 64), _FakeBuf(22, 128)
    assert _whole_buffer_reg(types.SimpleNamespace(kv_buffer=first)) == ([11], [64])
    assert _whole_buffer_reg(types.SimpleNamespace(kv_buffer=(first, second))) == (
        [11, 22], [64, 128]
    )
    assert _whole_buffer_reg(types.SimpleNamespace(kv_buffer=None)) == ([], [])


def test_pic_exposes_shared_host_pool_for_native_metrics():
    from nebula.integrations.sglang.cache.picache import PICache
    from nebula.integrations.sglang.cache.uni_cache import UniCache

    pool = types.SimpleNamespace(size=12, available_size=lambda: 5)
    pic = object.__new__(PICache)
    pic._hicache_controller = types.SimpleNamespace(mem_pool_host=pool)
    cache = object.__new__(UniCache)
    cache.pic = pic
    assert pic.full_kv_pool_host is pool
    assert cache.full_kv_pool_host is pool
    assert cache.full_kv_pool_host.size - cache.full_kv_pool_host.available_size() == 7


def test_host_state_layout_mismatch_is_rejected():
    from sglang.srt.disaggregation.base.conn import StateType

    args = KVArgs()
    args.state_types = [StateType.MAMBA]
    args.state_item_lens = [[7, 7, 9]]
    try:
        setup_host_kv_args(args, _pic_tree_cache(None, _fake_mamba_host()))
    except ValueError as exc:
        assert "state layouts differ" in str(exc)
    else:
        raise AssertionError("missing packed state must fail before registration")
