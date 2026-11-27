"""Offline self-check for Nebula ``src_mem_kind`` on the NIXL send paths (P1.4).

Host scatter uses the generic KV and unsliced Mamba helpers with DRAM
pointers. These helpers accept the source memory type; ordinary public,
staged, and TP-sliced sends remain device-only. Mock-based calls check source
and destination descriptor types without CUDA or a real NIXL transfer.

Runs on QS at gate P1.8 (needs the full sglang + nixl stack). Locally we only
py_compile it.

Run: python tests/integrations/sglang/test_send_src_mem_type.py
"""

import types

import numpy as np

from sglang.srt.disaggregation.base.conn import StateType


class _MockAgent:
    """Records every get_xfer_descs(addrs, mem_type) call in order; returns a
    truthy desc handle so `if not xfer_handle` guards pass."""

    def __init__(self):
        self.desc_calls = []  # list of (role, mem_type) where role is 'src'/'dst'
        self.desc_requests = []

    def get_xfer_descs(self, addrs, mem_type):
        # SRC desc is built first, DST second, at every site -> tag by order.
        role = "src" if len(self.desc_calls) % 2 == 0 else "dst"
        self.desc_calls.append((role, mem_type))
        self.desc_requests.append(np.asarray(addrs))
        return f"desc:{mem_type}"

    def initialize_xfer(self, *a, **k):
        return "xfer_handle"

    def make_prepped_xfer(self, *a, **k):
        return "prepped_handle"


def _fake_self(**extra):
    agent = _MockAgent()
    base = dict(
        agent=agent,
        pp_size=1,
        # kv_data_ptrs must exist (real KVArgs always has it): the prepped-path
        # guard evaluates `src_data_ptrs is self.kv_args.kv_data_ptrs` first. A
        # distinct sentinel makes `is` False -> non-prepped path (what these
        # tests exercise). ponytail: sentinel, not a real ptr list.
        kv_args=types.SimpleNamespace(gpu_id=0, engine_rank=0, kv_data_ptrs=object()),
        _post_xfer=lambda handle, msg: handle,
    )
    base.update(extra)
    return types.SimpleNamespace(**base), agent


def _src_dst(agent):
    """Return (src_mem_kind, dst_mem_type) of the single desc-build site hit."""
    srcs = [m for r, m in agent.desc_calls if r == "src"]
    dsts = [m for r, m in agent.desc_calls if r == "dst"]
    assert len(srcs) == 1 and len(dsts) == 1, agent.desc_calls
    return srcs[0], dsts[0]


# ---- _send_mamba_state (site :1574) --------------------------------------
def _call_mamba(src_mem_kind=None):
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager

    fs, agent = _fake_self()
    kw = {} if src_mem_kind is None else {"src_mem_kind": src_mem_kind}
    NixlKVManager._send_mamba_state(
        fs,
        "peer",
        [0],  # prefill_state_indices
        [0x1000],  # src_state_data_ptrs
        [64],  # src_state_item_lens
        [0x2000],  # dst_state_data_ptrs
        [0],  # dst_state_indices
        1,  # dst_gpu_id
        "notif",
        **kw,
    )
    return agent


def test_mamba_state_dram_src():
    assert _src_dst(_call_mamba("DRAM")) == ("DRAM", "VRAM")


def test_mamba_state_default_vram_src():  # inv-5
    assert _src_dst(_call_mamba()) == ("VRAM", "VRAM")


# ---- _send_mamba_state_slice (site :1676) ---------------------------------
def _call_mamba_slice():
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager

    fs, agent = _fake_self()
    fs.attn_tp_size = 2  # != decode_tp_size below -> real slice path (not fallback)
    fs.kv_args.engine_rank = 1
    NixlKVManager._send_mamba_state_slice(
        fs,
        "peer",
        [0],  # prefill_state_indices
        [0x1000],  # src_state_data_ptrs
        [64],  # src_state_item_lens
        [8],  # src_state_dim_per_tensor
        [0x2000],  # dst_state_data_ptrs
        [0],  # dst_state_indices
        [128],  # dst_state_item_lens: decode holds both prefill TP shards
        [16],  # dst_state_dim_per_tensor
        1,  # dst_gpu_id
        "notif",
        1,  # decode_tp_size
        0,  # decode_tp_rank
    )
    return agent


def test_mamba_slice_default_vram_src():  # inv-5
    agent = _call_mamba_slice()
    assert _src_dst(agent) == ("VRAM", "VRAM")
    source, destination = agent.desc_requests
    assert source.tolist() == [[0x1000, 64, 0]]
    assert destination.tolist() == [[0x2000 + 64, 64, 1]]


# ---- _send_kvcache_generic (site :1236, non-prepped MLA path) -------------
def _call_generic(src_mem_kind=None, *, src_indices=(0, 1, 2), dst_indices=(10, 11, 12), stride=1):
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager

    fs, agent = _fake_self()
    fs.prep_handles = {}  # "" not in prep_handles -> non-prepped path
    fs.is_mla_backend = True
    fs.get_mla_kv_ptrs_with_pp = lambda src, dst, state_type: (src, dst, 1)
    kw = {} if src_mem_kind is None else {"src_mem_kind": src_mem_kind}
    NixlKVManager._send_kvcache_generic(
        fs,
        peer_name="peer",
        src_data_ptrs=[0x8000000000001000],  # include bit-63 addresses
        dst_data_ptrs=[0x2000],
        item_lens=[64],
        prefill_data_indices=np.array(src_indices, dtype=np.int32),
        dst_data_indices=np.array(dst_indices, dtype=np.int32),
        dst_gpu_id=1,
        notif="notif",
        src_slot_stride_mult=stride,
        **kw,
    )
    return agent


def test_generic_dram_src():
    assert _src_dst(_call_generic("DRAM")) == ("DRAM", "VRAM")


def test_generic_default_vram_src():  # inv-5
    assert _src_dst(_call_generic()) == ("VRAM", "VRAM")


def test_generic_descriptors_preserve_grouping_strides_empty_and_uint64_addresses():
    for stride, src, dst, src_starts, dst_starts, lengths in (
        (1, [0, 1, 5, 6, 7], [10, 11, 12, 13, 15], [0, 5, 7], [10, 12, 15], [2, 2, 1]),
        (3, [0, 1, 5, 6, 7], [10, 11, 12, 13, 15], [0, 3, 15, 18, 21], [10, 11, 12, 13, 15], [1] * 5),
        (1, [], [], [], [], []),
        (3, [], [], [], [], []),
    ):
        agent = _call_generic('DRAM', src_indices=src, dst_indices=dst, stride=stride)
        source, destination = agent.desc_requests
        assert source.dtype == destination.dtype == np.uint64
        assert source.shape == destination.shape == (len(lengths), 3)
        assert source[:, 0].tolist() == [0x8000000000001000 + index * 64 for index in src_starts]
        assert destination[:, 0].tolist() == [0x2000 + index * 64 for index in dst_starts]
        assert source[:, 1].tolist() == destination[:, 1].tolist() == [length * 64 for length in lengths]
        assert source[:, 2].tolist() == [0] * len(lengths)
        assert destination[:, 2].tolist() == [1] * len(lengths)
        assert _src_dst(agent) == ('DRAM', 'VRAM')


# ---- send_kvcache delegation --------------------------------------------
def test_send_kvcache_keeps_device_source():
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager

    captured = {}
    fs = types.SimpleNamespace(
        src_mem_kind="VRAM",
        kv_args=types.SimpleNamespace(kv_data_ptrs=[0x1], kv_item_lens=[64]),
        _send_kvcache_generic=lambda **kw: captured.update(kw),
    )
    NixlKVManager.send_kvcache(
        fs, "peer", np.array([0], dtype=np.int32), [0x2], np.array([0], dtype=np.int32),
        1, "notif",
    )
    assert captured["src_mem_kind"] == "VRAM", captured


# ---- maybe_send_extra device dispatcher --------------------------
def test_maybe_send_extra_keeps_device_source():
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager

    captured = {}
    fs = types.SimpleNamespace(
        attn_tp_size=1,
        kv_args=types.SimpleNamespace(
            state_types=[StateType.MAMBA],
            state_data_ptrs=[[0x1000]],
            state_item_lens=[[64]],
            state_dim_per_tensor=[[8]],
            state_layer_ids=[[3]],
        ),
        _send_mamba_state=lambda *a, **kw: captured.update(kw) or "h",
    )
    handles = NixlKVManager.maybe_send_extra(
        fs,
        "peer",
        [[0]],  # prefill_state_indices
        [[0x2000]],  # dst_state_data_ptrs
        [[0]],  # dst_state_indices
        1,  # dst_gpu_id
        "notif",
        1,  # decode_tp_size (== attn_tp_size -> non-slice mamba send)
        0,  # decode_tp_rank
        dst_state_item_lens=[[64]],
        dst_state_dim_per_tensor=[[8]],
        dst_state_layer_ids=[[3]],
    )
    assert captured.get("src_mem_kind", "VRAM") == "VRAM", captured
    assert captured["src_layer_ids"] == captured["dst_layer_ids"] == [3]
    assert handles == ["h"]


if __name__ == "__main__":
    test_mamba_state_dram_src()
    test_mamba_state_default_vram_src()
    test_mamba_slice_default_vram_src()
    test_generic_dram_src()
    test_generic_default_vram_src()
    test_generic_descriptors_preserve_grouping_strides_empty_and_uint64_addresses()
    test_send_kvcache_keeps_device_source()
    test_maybe_send_extra_keeps_device_source()
    print(
        "OK: host KV/Mamba helpers honor DRAM; ordinary and sliced sends "
        "and every destination remain VRAM"
    )


def test_pic_prefill_to_native_decode_projects_only_named_recurrent_entries():
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager

    fs, agent = _fake_self()
    fs.attn_tp_size = 1
    fs.kv_args.state_types = [StateType.MAMBA]
    fs.kv_args.state_data_ptrs = [[0x1000, 0x2000, 0x3000, 0x4000]]
    fs.kv_args.state_item_lens = [[64, 128, 256, 64]]
    fs.kv_args.state_dim_per_tensor = [[8, 8, 8, 8]]
    fs.kv_args.state_layer_ids = [[0, 0, 0, 0]]
    fs._send_mamba_state = types.MethodType(NixlKVManager._send_mamba_state, fs)
    handles = NixlKVManager.maybe_send_extra(
        fs, "native-decode", [[1]], [[0x5000, 0x6000]], [[2]], 1, "notif", 1,
        dst_state_item_lens=[[64, 128]],
        dst_state_dim_per_tensor=[[8, 8]],
        dst_state_layer_ids=[[0, 0]],
        src_mamba_entry_indices=[0, 1],
    )
    assert handles == ["xfer_handle"]
    source, destination = agent.desc_requests
    assert source.tolist() == [[0x1000 + 64, 64, 0], [0x2000 + 128, 128, 0]]
    assert destination.tolist() == [[0x5000 + 128, 64, 1], [0x6000 + 256, 128, 1]]

    # The scatter caller supplies no PD projection and retains every PIC checkpoint.
    agent.desc_calls.clear()
    agent.desc_requests.clear()
    NixlKVManager.maybe_send_extra(
        fs, "pic-prefill", [[1]], [[0x5000, 0x6000, 0x7000, 0x8000]], [[2]],
        1, "notif", 1,
        dst_state_item_lens=[[64, 128, 256, 64]],
        dst_state_dim_per_tensor=[[8, 8, 8, 8]],
        dst_state_layer_ids=[[0, 0, 0, 0]],
    )
    assert len(agent.desc_requests[0]) == len(agent.desc_requests[1]) == 4
    assert agent.desc_requests[0][:, 0].tolist() == [
        0x1000 + 64, 0x2000 + 128, 0x3000 + 256, 0x4000 + 64
    ]

    # Projection cannot hide a genuinely missing native layer.
    import pytest
    with pytest.raises(RuntimeError, match="missing a transfer entry for model layer 0"):
        NixlKVManager.maybe_send_extra(
            fs, "bad-decode", [[1]], [[0x5000, 0x6000]], [[2]], 1, "notif", 1,
            dst_state_item_lens=[[64, 128]],
            dst_state_dim_per_tensor=[[8, 8]],
            dst_state_layer_ids=[[1, 1]],
            src_mamba_entry_indices=[0, 1],
        )
