"""Queue scatter envelopes and completed-request feedback for Dynamo."""

from nebula.integrations.sglang.diagnostics.pic_perf import log_pic_perf
from nebula.integrations.sglang.serving.messages import PicLoadEventOut, PicScatterEnvelopeOut


def dispatch_handle_envelope(scheduler, target_instance_id, handles):
    """Queue one peer envelope for the worker main process to send over RPC."""
    if not handles:
        return

    scheduler.__dict__.setdefault("_pic_out_queue", []).append(
        PicScatterEnvelopeOut(
            target_instance_id=target_instance_id, handles=handles
        )
    )
    log_pic_perf("envelope_post", handles[0].get("room", ""), n=len(handles), sync=0)


def mark_remote_handles(scheduler, messages):
    pending = getattr(scheduler, "_pic_scatter_pending", {})
    for message in messages:
        if isinstance(message, PicScatterEnvelopeOut):
            for handle in message.handles:
                if "dst_kv_indices" in handle and not handle.get("skip_transfer"):
                    info = pending.get((handle["room"], handle["seg_index"]))
                    if info is not None:
                        info["_pic_sent_to_rpc"] = True


def emit_pic_compute_done_once(scheduler, req):
    # An exact home-takeover fence can own source wire metadata before its Req arrives.
    if isinstance(req, dict):
        meta = req.get("pic_load_meta")
        if not meta or req.get("_pic_compute_done_emitted", False):
            return False
        req["_pic_compute_done_emitted"] = True
        scheduler.__dict__.setdefault("_pic_out_queue", []).append(
            PicLoadEventOut(pic_load_meta={**meta, "home_takeover_source": True})
        )
        return True
    meta = getattr(req, "pic_load_meta", None)
    if (
        not meta
        or getattr(req, "_pic_compute_done_emitted", False)
        or getattr(req, "_pic_compute_done_deferred", False)
    ):
        return False
    if getattr(req, "inflight_middle_chunks", 0) > 0:
        req._pic_compute_done_deferred = True
        return False

    req._pic_compute_done_emitted = True
    meta = dict(meta)
    feedback = meta.pop("cache_feedback", None)
    if getattr(req, "_pic_cache_feedback_ready", False) and isinstance(feedback, dict):
        prefix_limit = req._compute_max_prefix_len(len(req.origin_input_ids))
        meta["cache_feedback"] = {
            **feedback,
            # A retained checkpoint beyond native lookup's cap is not an eviction miss.
            "prefixes": [pair for pair in feedback["prefixes"] if pair[1] <= prefix_limit],
            "pc_end": int(getattr(req, "uni_radix_prefix_len", 0))
            if getattr(req, "uni_used_radix", False) else 0,
        }
    event = PicLoadEventOut(pic_load_meta=meta)
    scheduler.__dict__.setdefault("_pic_out_queue", []).append(event)
    return event


def emit_deferred_pic_compute_done_once(scheduler, req):
    if (
        not getattr(req, "_pic_compute_done_deferred", False)
        or req.inflight_middle_chunks > 0
    ):
        return False
    del req._pic_compute_done_deferred
    return emit_pic_compute_done_once(scheduler, req)
