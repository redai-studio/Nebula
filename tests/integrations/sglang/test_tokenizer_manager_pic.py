import pytest
from sglang.srt.managers.io_struct import GenerateReqInput


def test_pic_segments_field_default_none():
    req = GenerateReqInput(text="hi")
    assert req.pic_segments is None


def test_pic_segments_field_accepts_list_of_pairs():
    req = GenerateReqInput(text="hi", pic_segments=[(0, 2), (2, 4)])
    assert req.pic_segments == [(0, 2), (2, 4)]


def test_async_control_dispatch_preserves_native_transport(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from sglang.srt.managers import tokenizer_manager as module
    from nebula.integrations.sglang.serving.tokenizer_manager import PicTokenizerControlMixin
    from sglang.srt.managers.io_struct import PicScatterHandleReq

    manager = module.TokenizerManager.__new__(module.TokenizerManager)
    manager.tokenizer_ipc_name = None
    manager.send_to_scheduler = object()
    manager.auto_create_handle_loop = lambda: None
    send = AsyncMock()
    monkeypatch.setattr(module, "async_sock_send", send)
    request = PicScatterHandleReq(room=7, seg_index=2)
    result = asyncio.run(PicTokenizerControlMixin.pic_scatter_handle(manager, request))
    assert result.ok
    send.assert_awaited_once_with(manager.send_to_scheduler, request)


def test_tokenize_request_preserves_ranges_and_rejects_batches():
    from types import SimpleNamespace


    from nebula.integrations.sglang.serving.tokenizer_manager import tokenize_request

    from nebula.integrations.sglang.serving.segments import split_and_tokenize
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(range(len(text.split()))))
    for text, flags in (("a", [False]), ("<pic>a</pic>b", [True, False]), ("", [])):
        request = SimpleNamespace()
        expected_ids, expected_ranges, _ = split_and_tokenize(text, tokenizer)
        assert tokenize_request(request, text, tokenizer) == expected_ids
        assert request.input_ids == expected_ids
        assert request.pic_segments == expected_ranges
        assert request.pic_segment_cacheable == flags
    request = SimpleNamespace()
    with pytest.raises(NotImplementedError, match="batched text"):
        tokenize_request(request, ["a", "b"], tokenizer)
    assert vars(request) == {}
