"""Compare FlashInfer attention with an eager reference, including sink overlap."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _qkv(length, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    return [torch.randn(length, 4, 128, device='cuda', dtype=torch.float16,
                        generator=g) * 0.1 for _ in range(3)]


def _reference(q, k, v, window, sink):
    # Bound reference memory for long sequences without changing the visible key set.
    output = v.new_empty(q.shape[0], v.shape[1], v.shape[2])
    keys = torch.arange(k.shape[0], device=k.device)[None, :]
    for start in range(0, q.shape[0], 256):
        end = min(start + 256, q.shape[0])
        rows = torch.arange(start, end, device=q.device)[:, None] + k.shape[0] - q.shape[0]
        visible = keys <= rows
        if window is not None:
            visible &= (keys < sink) | (keys >= rows - window)
        scores = torch.einsum('qhd,khd->hqk', q[start:end].float(), k.float()) * 128**-0.5
        weights = scores.masked_fill(~visible[None], -torch.inf).softmax(-1).to(v.dtype)
        output[start:end] = torch.einsum('hqk,khd->qhd', weights, v)
    return output


@pytest.mark.parametrize('length,window,sink', [
    (17, None, 0), (300, None, 0), (4096, None, 0),
    (64, 8, 4), (64, 1000, 4), (300, 32, 0), (300, 32, 4),
    (4096, 128, 4), (4096, 512, 16), (8192, 1024, 4),
])
def test_attention_matches_reference(length, window, sink):
    from nebula.integrations.sglang.attention.redknot import (
        windowed_attention_with_sink, causal_attention,
    )
    q, k, v = _qkv(length, length)
    expected = _reference(q, k, v, window, sink)
    actual = (causal_attention(q, k, v, 128**-0.5) if window is None else
              windowed_attention_with_sink(q, k, v, 128**-0.5, window, sink))
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


def test_sink_changes_local_attention():
    from nebula.integrations.sglang.attention.redknot import windowed_attention_with_sink
    q, k, v = _qkv(300, 999)
    with_sink = windowed_attention_with_sink(q, k, v, 128**-0.5, 32, 4)
    without = windowed_attention_with_sink(q, k, v, 128**-0.5, 32, 0)
    assert not torch.allclose(with_sink.float(), without.float(), atol=1e-4)


@pytest.mark.parametrize('window,sink', [(None, 0), (8, 4), (128, 4)])
def test_cached_prefix_attention_matches_reference(window, sink):
    from nebula.integrations.sglang.attention.redknot import (
        windowed_attention_with_sink, causal_attention,
    )
    q, k, v = _qkv(64, 88)
    q = q[-13:]
    expected = _reference(q, k, v, window, sink)
    actual = (causal_attention(q, k, v, 128**-0.5) if window is None else
              windowed_attention_with_sink(q, k, v, 128**-0.5, window, sink))
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)
