"""Optional PIC transfer markers and prefill GPU-window timing."""

import logging
import os
import time
from collections import deque

# Preserve the logger category used by PIC_PERF logging filters.
logger = logging.getLogger("nebula.integrations.sglang.transfer.scatter_xfer")

PIC_PERF_ENABLED = os.environ.get("PIC_PERF", "0") == "1"


def log_pic_perf(tag, room, **kw):
    if PIC_PERF_ENABLED:
        extra = " ".join(f"{k}={v}" for k, v in kw.items())
        logger.info("PICPERF %s room=%s t=%.1f %s", tag, room, time.time() * 1000, extra)


def drain_fwd_pending(q, anchor, stamp_now_ms):
    """Non-blocking FIFO drain of the batch_fwd pending deque; emits one
    `batch_fwd` marker per PIC req in each ready batch. `q` holds tuples of
    (start_event, end_event, forward_iter, cobatch_size, kwargs_list) where
    each event exposes CUDA-event `.query()` (ready?) + `.elapsed_time(other)`
    (ms). `stamp_now_ms()` returns the current wall-clock in ms.

    `anchor` is a caller-owned mutable dict holding the shared GPU-timeline
    origin (`t0_ev` = first batch's start event, `t0_wall` = its wall-clock).
    Every batch's [s,e] is `t0_wall + t0_ev.elapsed_time(ev)`, so GPU-serial
    batches stay non-overlapping. (Anchoring each batch to its own stamp_now and
    subtracting its elapsed pushed long batches' start backwards → false
    overlap; that was the bug.) Pure: no torch/scheduler deps, self-checkable
    with stub events."""
    while q and q[0][1].query():  # end_event ready (non-blocking)
        s_ev, e_ev, fwd_iter, ncobatch, kws = q.popleft()
        if "t0_ev" not in anchor:
            # first batch defines the origin: its start event = t0, and
            # t0_wall = now - (t0..end) so the origin lands at this batch's start
            anchor["t0_ev"] = s_ev
            anchor["t0_wall"] = stamp_now_ms() - s_ev.elapsed_time(e_ev)
        t0 = anchor["t0_ev"]
        start_wall_ms = anchor["t0_wall"] + t0.elapsed_time(s_ev)
        end_wall_ms = anchor["t0_wall"] + t0.elapsed_time(e_ev)
        for kw in kws:
            log_pic_perf(
                "batch_fwd",
                kw.pop("room"),
                iter=fwd_iter,
                n=ncobatch,
                s=start_wall_ms,
                e=end_wall_ms,
                **kw,
            )


def start_forward_timing(forward_batch):
    if PIC_PERF_ENABLED and forward_batch.forward_mode.is_extend():
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event
    return None


def finish_forward_timing(result, start_event):
    if start_event is not None:
        import torch

        end_event = torch.cuda.Event(enable_timing=True)
        end_event.record()
        result.fpm_start_event = start_event
        result.fpm_end_event = end_event


def record_forward_metadata(req, pic_fwd_kwargs):
    from nebula.integrations.sglang.serving.segments import segment_hash

    if getattr(req, "pic_scatter_meta", None):
        m = req.pic_scatter_meta
        pic_fwd_kwargs.append(
            dict(
                type="scatter",
                room=m["scatter_room"],
                seg=m["seg_index"],
                segh=segment_hash(list(req.origin_input_ids)).hex(),
                rid=req.rid,
            )
        )
    elif getattr(req, "is_pic_combine", False):
        pic_fwd_kwargs.append(
            dict(
                type="combine",
                room=req.bootstrap_room,
                seg="-",
                segh=",".join(h.hex() for h in req._pic_combine_hashes),
                rid=req.rid,
            )
        )


def queue_forward_events(scheduler, batch, result, pic_fwd_kwargs):
    # PIC perf: enqueue this batch's GPU-window events + per-req marker meta;
    # _pic_drain reaps them once fpm_end_event is ready (non-blocking). Only
    # PIC batches enter the deque, so non-PIC events GC with `result`.
    if pic_fwd_kwargs and result.fpm_start_event is not None:
        scheduler.__dict__.setdefault("_pic_fwd_pending", deque()).append(
            (
                result.fpm_start_event,
                result.fpm_end_event,
                batch.forward_iter,
                len(batch.reqs),
                pic_fwd_kwargs,
            )
        )


def drain_forward_events(scheduler):
    # PIC perf: reap ready batch_fwd GPU-window events (non-blocking) and emit
    # markers on a shared GPU timeline (first batch's start = origin) so
    # GPU-serial batches stay non-overlapping. Absolute origin anchored to
    # this tick's wall clock → ≤1-tick jitter, accepted (same-host converter).
    q = scheduler.__dict__.get("_pic_fwd_pending")
    if q:
        from sglang.srt.observability.req_time_stats import convert_time_to_realtime

        anchor = scheduler.__dict__.setdefault("_pic_fwd_anchor", {})
        drain_fwd_pending(
            q,
            anchor,
            lambda: convert_time_to_realtime(time.perf_counter()) * 1000,
        )
