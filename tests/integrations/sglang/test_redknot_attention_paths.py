"""Exercise RedKnot's real dispatch with small, deterministic attention tensors."""
from types import SimpleNamespace

import pytest
import torch

from nebula.algorithms.redknot import RedKnotAlgorithm, RedKnotSetting
from nebula.algorithms.redknot.head_config import HeadClassConfig
from nebula.algorithms.redknot.head_profiler import HeadStatsCollector
from nebula.integrations.sglang.attention import flashattention, redknot
from nebula.integrations.sglang.execution import redknot_profile


def _attention(q, k, v, scaling, window=None, sink=0):
    rows = torch.arange(k.shape[0] - q.shape[0], k.shape[0])[:, None]
    keys = torch.arange(k.shape[0])[None, :]
    visible = keys <= rows
    if window is not None:
        visible &= (keys < sink) | (keys >= rows - window)
    scores = torch.einsum('qhd,khd->hqk', q, k) * scaling
    return torch.einsum('hqk,khd->qhd', scores.masked_fill(~visible, -torch.inf).softmax(-1), v)


def _config():
    return HeadClassConfig([['global', 'local', 'local', 'global']],
                           [[-1, 1, 1, -1]], 1, 4, sink_size=1)


@pytest.mark.parametrize('rank,size', [(0, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize('prefix', [0, 3])
def test_manual_layer_uses_full_cached_context(monkeypatch, rank, size, prefix):
    count, fresh = 4 // size, 2
    torch.manual_seed(7)
    q = torch.randn(fresh, count, 2)
    k = torch.randn(prefix + fresh, count, 2)
    v = torch.randn_like(k)
    # Noncontiguous slots ensure the request mapping, not allocation order, is read.
    slots = torch.tensor([7, 2, 9, 4, 1])[:prefix + fresh]
    kv_buffer = torch.zeros(10, 1, count * 4)
    compressed = torch.cat((k, v), dim=-1).reshape(prefix + fresh, -1)
    kv_buffer[slots[:prefix], 0] = compressed[:prefix]
    pe = torch.zeros(prefix + fresh, 1, 1)
    reads = []

    def write(layer, target, kv, k_pe):
        kv_buffer[target] = kv

    def read(layer, target, dtype=None):
        reads.append(target.clone())
        return kv_buffer[target], torch.zeros(len(target), 1, 1)

    pool = SimpleNamespace(set_mla_kv_buffer=write, get_mla_kv_buffer=read)
    batch = SimpleNamespace(positions=torch.arange(prefix, prefix + fresh),
                            out_cache_loc=slots[prefix:], req_pool_indices=torch.tensor([0]),
                            extend_prefix_lens_cpu=[prefix])
    attn = SimpleNamespace(q_lora_rank=None, attn_mha=object(), v_head_dim=2,
                           scaling=0.5, o_proj=lambda x: (x, None))
    layer = SimpleNamespace(self_attn=attn)
    monkeypatch.setattr(redknot_profile, 'get_parallel', lambda: SimpleNamespace(attn_tp_rank=rank, attn_tp_size=size), raising=False)
    monkeypatch.setattr(redknot_profile, 'get_token_to_kv_pool', lambda: pool)
    monkeypatch.setattr(redknot_profile, 'get_req_to_token_pool', lambda: SimpleNamespace(req_to_token=slots[None]), raising=False)
    monkeypatch.setattr(redknot_profile, 'prepare_attention', lambda layer, hidden, residual, batch: (hidden, residual))
    monkeypatch.setattr(redknot_profile, 'compute_fresh_qk_compressed', lambda *args: (q, compressed[prefix:], pe[prefix:]))
    monkeypatch.setattr(redknot_profile, 'decompress_kv', lambda attn, kv, pe: tuple(kv.reshape(-1, count, 4).split(2, dim=-1)))
    monkeypatch.setattr(redknot_profile, 'causal_attention', _attention)
    monkeypatch.setattr(redknot_profile, 'windowed_attention_with_sink', _attention)
    monkeypatch.setattr(redknot_profile, 'finish_attention_and_ffn', lambda layer, out, batch, mlp: out)
    collector = HeadStatsCollector()
    actual = redknot_profile._run_manual_layer(layer, 0, _config(), RedKnotSetting(), collector,
                                       batch, torch.zeros(fresh, 1), None).view_as(q)
    assert collector.max_seq_len == fresh
    expected = torch.empty_like(q)
    for head in range(count):
        local = _config().get_strategy(0, rank * count + head).is_local()
        expected[:, head:head + 1] = _attention(q[:, head:head + 1], k[:, head:head + 1],
                                               v[:, head:head + 1], 0.5, 1 if local else None, 1)
    torch.testing.assert_close(actual, expected)
    if prefix:
        assert len(reads) == 1
        torch.testing.assert_close(reads[0], slots)
    else:
        assert not reads


@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('capture', [False, True])
@pytest.mark.parametrize('has_zoff', [False, True])
def test_pic_head_split_uses_rank_local_indices(monkeypatch, rank, capture, has_zoff):
    torch.manual_seed(9)
    q, k, v = (torch.randn(3, 2, 2) for _ in range(3))
    monkeypatch.setattr(flashattention, 'get_parallel', lambda: SimpleNamespace(attn_tp_rank=rank, attn_tp_size=2), raising=False)
    monkeypatch.setattr(redknot, 'causal_attention', _attention)
    monkeypatch.setattr(redknot, 'windowed_attention_with_sink', _attention)
    metadata = flashattention.FlashAttentionPICMetadata(
        pic_cu_seqlens_q=torch.tensor([0, 3]), pic_cu_seqlens_k=torch.tensor([0, 3]),
        pic_redknot_cu_seqlens=([0, 3], [0, 3]),
        pic_redknot_runs=((((0, 3, int(capture)),),),) * 2)
    batch = SimpleNamespace(pic_algorithm=RedKnotAlgorithm(RedKnotSetting(head_config=_config())), pic_reqs=None)
    if capture:
        metadata.pic_redknot_dense_row_idx = torch.arange(3)
        req = SimpleNamespace(get_fill_ids=lambda: range(4))
        batch.pic_reqs = [req]
        batch.pic_segment_forward = SimpleNamespace(works=[
            SimpleNamespace(request=0, kind="compile", span=(2, 4), real_row_start=1, row_end=3),
        ])
    if has_zoff:
        metadata.pic_redknot_zoff_row_idx = torch.tensor([1])
        metadata.pic_redknot_zoff = {0: torch.full((1, 1, 2), 7.0)}
        runs = ((0, 1, int(capture)), (1, 2, 2), (2, 3, int(capture)))
        metadata.pic_redknot_runs = (metadata.pic_redknot_runs[0], (runs,))
    # The layer must not read GPU boundary values back to the CPU.
    metadata.pic_cu_seqlens_q = metadata.pic_cu_seqlens_k = object()
    layer = SimpleNamespace(layer_id=0, v_head_dim=2, scaling=0.5)
    backend = flashattention.FlashAttentionPICBackend.__new__(flashattention.FlashAttentionPICBackend)
    actual = backend._forward_extend_pic_redknot_head_split(q, k, v, layer, metadata, batch)
    expected = torch.empty_like(q)
    local_heads = []
    for head in range(2):
        local = _config().get_strategy(0, rank * 2 + head).is_local()
        if local:
            local_heads.append(head)
        expected[:, head:head + 1] = _attention(q[:, head:head + 1], k[:, head:head + 1],
                                               v[:, head:head + 1], 0.5, 1 if local and not capture else None, 1)
    if has_zoff:
        expected[1, local_heads] = 7.0
    torch.testing.assert_close(actual, expected)
    if capture:
        torch.testing.assert_close(req.pic_zoff_cap[0][2:4], expected[1:3, local_heads])
