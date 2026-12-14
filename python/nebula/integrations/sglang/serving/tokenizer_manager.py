"""TokenizerManager hooks for PIC tokenization and scheduler IPC handoff."""

import asyncio
from types import SimpleNamespace

from nebula.integrations.sglang.serving.segments import resolve_segment_roles, split_and_tokenize

from nebula.integrations.sglang.serving.messages import (
    PicControlBatchOut, PicLoadEventOut, PicResidencyDeltaOut, PicScatterEnvelopeOut,
)

PIC_LOAD_HANDOFF = object()


async def dispatch_generate(manager, request, *, dispatch_only=False):
    combine = request.pic_load_meta is not None and request.pic_combine is not None
    if combine:
        request._pic_load_handoff_requested = True
    if dispatch_only:
        async for _ in manager.generate_request(request, None, dispatch_only=True):
            raise RuntimeError("dispatch-only request produced a response")
        return None
    stream = manager.generate_request(request, None)
    if combine and await anext(stream) is not PIC_LOAD_HANDOFF:
        raise RuntimeError("PIC combine did not reach scheduler handoff")
    return stream


def tokenize_request(obj, input_text, tokenizer):
    """Populate tag-defined local/global ranges before scheduler admission."""
    if isinstance(input_text, list):
        raise NotImplementedError(
            "PIC v1 does not support batched text input. "
            "Submit single-prompt requests when pic_enable=True."
        )
    input_ids, pic_segments, cacheable = split_and_tokenize(input_text, tokenizer)
    obj.input_ids = input_ids
    obj.pic_segments = pic_segments
    obj.pic_segment_cacheable = cacheable
    obj.pic_segment_roles = None
    obj.pic_segment_roles = resolve_segment_roles(obj)
    return input_ids


def validate_pic_load(obj):
    from sglang.srt.managers.io_struct import GenerateReqInput

    if isinstance(obj, GenerateReqInput) and obj.pic_load_meta is not None:
        if not obj.is_single:
            raise ValueError("pic_load_meta does not support batched requests")
        if obj.session_params is not None:
            raise ValueError("pic_load_meta does not support session requests")


class PicIPCHandoff:
    @classmethod
    def for_request(cls, obj, dispatch_only):
        from sglang.srt.managers.io_struct import GenerateReqInput

        if dispatch_only and (
            not obj.is_single or not getattr(obj, "pic_scatter_single_seg", False)
        ):
            raise ValueError("dispatch_only requires one PIC scatter segment request")
        load = (
            isinstance(obj, GenerateReqInput)
            and obj.pic_load_meta is not None
            and obj.pic_combine is not None
            and getattr(obj, "_pic_load_handoff_requested", False)
        )
        if not dispatch_only and not load:
            return None
        return cls(dispatch_only)

    def __init__(self, dispatch_only):
        self.dispatch_only = dispatch_only
        self.admitted = False

    async def send(self, manager, tokenized_obj):
        async def handoff():
            ingress = getattr(manager, "_pic_hit_ingress", None)
            if self.dispatch_only and ingress is not None:
                if await ingress.try_submit(tokenized_obj):
                    return
                if (getattr(tokenized_obj, "pic_load_meta", None) and manager._pic_out_cb
                        and "cache_feedback" not in tokenized_obj.pic_load_meta
                        and manager.tokenizer_ipc_name is None
                        and not manager.enable_trace and not manager.dump_requests_folder
                        and not manager.crash_dump_folder and tokenized_obj.http_worker_ipc is None):
                    tokenized_obj.pic_retire_only = True
            await manager._send_one_request(tokenized_obj)

        send_future = asyncio.ensure_future(handoff())
        while not send_future.done():
            try:
                await asyncio.shield(send_future)
            except asyncio.CancelledError:
                # IPC ownership must resolve even under repeated cancellation.
                pass
        send_future.result()
        self.admitted = True

    def cancelled(self, manager, request_states):
        if self.dispatch_only and self.admitted:
            return True
        manager._release_req_states_on_failure(request_states)
        return False

    def failed(self, manager, logger, request_states):
        if self.dispatch_only and self.admitted:
            # A no-DMA failure after IPC acceptance would race scheduler-owned DMA.
            logger.exception(
                "PIC scatter admission failed after scheduler IPC handoff; "
                "treating the request as admitted"
            )
            return True
        manager._release_req_states_on_failure(request_states)
        return False


class PicTokenizerMixin:
    _pic_out_cb = None

    def register_pic_out_callback(self, cb):
        """Set a nonblocking callback invoked synchronously on the receive loop."""
        self._pic_out_cb = cb

    def _pic_handle_control(self, recv_obj):
        if not isinstance(recv_obj, (
            PicControlBatchOut, PicScatterEnvelopeOut, PicResidencyDeltaOut, PicLoadEventOut,
        )):
            return False
        for item in recv_obj.items if isinstance(recv_obj, PicControlBatchOut) else (recv_obj,):
            if not isinstance(item, PicLoadEventOut) or item.retired is None:
                continue
            rid, prompt, completion, cached, details = item.retired
            state = self.rid_to_state.get(rid)
            if state is None or getattr(state.obj, "pic_load_meta", None) != item.pic_load_meta:
                continue
            del self.rid_to_state[rid]
            state.finished = True
            state.time_stats.set_finished_time()
            self._release_lora_once(state)
            if self.enable_metrics and state.obj.log_metrics:
                self.collect_metrics(state, SimpleNamespace(
                    prompt_tokens=[prompt], completion_tokens=[completion],
                    cached_tokens=[cached], cached_tokens_details=[details],
                    finished_reasons=[{"type": "length"}],
                ), 0)
        self._pic_out_cb and self._pic_out_cb(recv_obj)
        return True


class PicTokenizerControlMixin:
    async def pic_scatter_handle(
        self, obj
    ):
        # The peer ACK follows local IPC acceptance, not a scheduler response.
        from sglang.srt.managers.io_struct import PicScatterHandleOutput
        self.auto_create_handle_loop()
        ingress = getattr(self, "_pic_hit_ingress", None)
        if ingress is None or not await ingress.send_handle(obj):
            await self._async_dispatch_to_scheduler(obj)
        return PicScatterHandleOutput(ok=True)
