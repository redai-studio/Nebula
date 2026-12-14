"""PIC fields preserve native constructors and pickle/IPC request identities."""

import inspect
import pickle
from dataclasses import dataclass, field, fields

from typing import get_type_hints

from nebula.integrations.sglang.serving.messages import pic_request_fields, pic_request_values
from sglang.srt.managers.io_struct import (
    BaseReq,
    GenerateReqInput,
    PicScatterHandleReq,
    TokenizedGenerateReqInput,
)


def test_extension_appends_fields_without_changing_native_parameters():
    @dataclass
    @pic_request_fields
    class Request:
        rid: str | None = field(default=None, kw_only=True)
        http_worker_ipc: str | None = field(default=None, kw_only=True)
        required: int
        native_default: int = 7

    names = [f.name for f in fields(Request)]
    assert names[:4] == ["rid", "http_worker_ipc", "required", "native_default"]
    assert names[4:] == list(pic_request_values(object()))
    request = Request(3, 9, [(0, 4)], [True], ["chunk"], True, {"seg_index": 2}, [], {"room": 7})
    assert request.required == 3 and request.native_default == 9
    assert request.pic_load_meta == {"room": 7}
    assert inspect.signature(Request).parameters["rid"].kind is inspect.Parameter.KEYWORD_ONLY


def test_request_types_retain_fields_annotations_and_pickle_identity():
    for cls in (GenerateReqInput, TokenizedGenerateReqInput):
        names = ([f.name for f in fields(cls)] if cls is GenerateReqInput
                 else list(cls.__struct_fields__))
        pic_fields = list(pic_request_values(object()))
        if cls is TokenizedGenerateReqInput:
            assert names.pop() == "pic_retire_only"
        assert names[-len(pic_fields):] == pic_fields
        assert set(pic_fields) <= get_type_hints(cls).keys()
    request = GenerateReqInput(
        "prompt", rid="req", pic_segments=[(0, 3)], pic_segment_cacheable=[True],
        pic_load_meta={"reservation_id": 4},
    )
    restored = pickle.loads(pickle.dumps(request))
    assert type(restored) is GenerateReqInput
    assert restored.text == "prompt" and restored.rid == "req"
    assert pic_request_values(restored) == pic_request_values(request)
    first, second = PicScatterHandleReq(room=7, seg_index=2), PicScatterHandleReq(room=8, seg_index=3)
    first.dst_kv_ptrs.append(123)
    assert second.dst_kv_ptrs == []
    assert isinstance(first, BaseReq)
    assert type(pickle.loads(pickle.dumps(first))) is PicScatterHandleReq


def test_tagged_control_batch_preserves_nested_message_types_on_native_ipc():
    from nebula.integrations.sglang.serving.messages import (
        PicControlBatchOut, PicLoadEventOut, PicResidencyDeltaOut, PicScatterEnvelopeOut,
    )
    from sglang.srt.managers import io_struct

    control = PicControlBatchOut([
        PicScatterEnvelopeOut(7, [{"room": 3}]),
        PicResidencyDeltaOut(8, "store"), PicLoadEventOut({"rid": "test"}),
    ])
    result = io_struct._msgpack_decoder.decode(io_struct._msgpack_encoder.encode(control))
    assert result == control
    assert [type(item) for item in result.items] == [type(item) for item in control.items]


def test_cache_partition_control_survives_native_typed_ipc():
    from sglang.srt.managers import io_struct

    request = io_struct.SetInternalStateReq(
        server_args={"pic_cache_partition": {"p": 0.3, "version": 2}}
    )
    encoded = io_struct._msgpack_encoder.encode(request)
    assert io_struct._msgpack_decoder.decode(encoded) == request
