"""Content selectors bind the same native range plan as fixed-prefix PIC."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize('major,name', [(9, 'fa3'), (10, 'fa4')])
def test_sparse_suffix_borrows_one_pic_backend_without_replacing_native_backend(monkeypatch, major, name):
    from nebula.integrations.sglang.attention import flashattention
    from sglang.srt.layers.attention import attention_registry

    native, pic = object(), object()
    factory = Mock(return_value=pic)
    monkeypatch.setattr(attention_registry, 'get_device_capability', lambda: (major, 0))
    monkeypatch.setitem(attention_registry.ATTENTION_BACKENDS, name, factory)
    runner = SimpleNamespace(attn_backend=native)
    assert flashattention.get_native_pic_backend(runner) is pic
    assert flashattention.get_native_pic_backend(runner) is pic
    assert runner.attn_backend is native
    factory.assert_called_once_with(runner, backend_cls=flashattention.FlashAttentionPICBackend)


def test_sparse_suffix_keeps_an_existing_pic_backend(monkeypatch):
    from nebula.integrations.sglang.attention import flashattention

    backend = flashattention.FlashAttentionPICBackend.__new__(flashattention.FlashAttentionPICBackend)
    construct = Mock(side_effect=AssertionError('PIC backend already exists'))
    monkeypatch.setattr(flashattention, 'FlashAttentionPICBackend', construct)
    runner = SimpleNamespace(attn_backend=backend)
    assert flashattention.get_native_pic_backend(runner) is backend
    construct.assert_not_called()


def test_sparse_suffix_unwraps_native_prefill_decode_split(monkeypatch):
    from nebula.integrations.sglang.attention import flashattention

    prefill = flashattention.FlashAttentionPICBackend.__new__(flashattention.FlashAttentionPICBackend)
    native = SimpleNamespace(prefill_backend=prefill, decode_backend=object())
    construct = Mock(side_effect=AssertionError('PIC prefill backend already exists'))
    monkeypatch.setattr(flashattention, 'FlashAttentionPICBackend', construct)
    runner = SimpleNamespace(attn_backend=native)
    assert flashattention.get_native_pic_backend(runner) is prefill
    assert runner.attn_backend is native
    construct.assert_not_called()
