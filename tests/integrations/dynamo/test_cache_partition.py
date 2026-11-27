from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from dynamo.sglang.request_handlers.handler_base import BaseWorkerHandler

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@pytest.mark.asyncio
async def test_cache_partition_reuses_internal_state_and_validates_scope():
    apply = AsyncMock(return_value=[True, True])
    handler = SimpleNamespace(
        engine=SimpleNamespace(
            tokenizer_manager=SimpleNamespace(set_internal_state=apply)
        ),
        config=SimpleNamespace(
            server_args=SimpleNamespace(served_model_name="model", model_path="path"),
            dynamo_args=SimpleNamespace(namespace="ns"),
        ),
    )
    payload = dict(
        op="cache_partition", model="model", namespace="ns", p=0.4, version=8
    )
    replies = [r async for r in BaseWorkerHandler.pic_scatter_handle(handler, payload)]
    assert replies == [{"success": True}]
    assert apply.await_args.args[0].server_args == {
        "pic_cache_partition": {"p": 0.4, "version": 8}
    }
    for invalid in (dict(payload, model="other"), dict(payload, namespace="other")):
        replies = [
            r async for r in BaseWorkerHandler.pic_scatter_handle(handler, invalid)
        ]
        assert replies[0]["success"] is False
    assert apply.await_count == 1
    apply.return_value = [True, False]
    assert not (await anext(BaseWorkerHandler.pic_scatter_handle(handler, payload)))[
        "success"
    ]
