"""Env-gated per-layer fingerprint dump for PIC ↔ baseline divergence bisect.

Set PIC_DIAG_DUMP=/abs/path/to/file before launching the engine. Every
decoder layer's last-token hidden state (after the layer's full forward,
i.e. residual stream) is appended as one JSONL line:

  {"layer": 0, "kind": "linear", "rank": 0, "norm": 12.34, "head": [...8 vals...]}

Residual captures use TP rank 0; GDN state/tensor captures can
also preserve per-rank files when PIC_DIAG_STATE_ALL_RANKS is enabled.
"""

from __future__ import annotations

import json
import os
import threading

import torch

_PATH = os.environ.get("PIC_DIAG_DUMP", "")
_GDN_PATH = os.environ.get("PIC_DIAG_GDN", "")
_LOCK = threading.Lock()
_ENABLED = bool(_PATH)
_GDN_ENABLED = bool(_GDN_PATH)
_STATE_ONLY = os.environ.get("PIC_DIAG_STATE_ONLY") == "1"
_STATE_ALL_RANKS = os.environ.get("PIC_DIAG_STATE_ALL_RANKS") == "1"
_CAPTURE_READY = os.environ.get("PIC_DIAG_CAPTURE_READY", "")
_LAYER_TENSOR_DIR = os.environ.get("PIC_DIAG_LAYER_TENSOR_DIR", "")
_TOKEN_TENSORS = os.environ.get("PIC_DIAG_TOKEN_TENSORS") == "1"
def _parse_layer_filter(raw: str):
    raw = (raw or "").strip()
    if not raw:
        return {0}
    if raw == "-1":
        return None  # None == all layers
    out = set()
    for part in raw.split(","):
        part = part.strip()
        if part:
            out.add(int(part))
    return out


_GDN_LAYERS = _parse_layer_filter(os.environ.get("PIC_DIAG_GDN_LAYER", "0"))
_TENSOR_DIR = os.environ.get("PIC_DIAG_TENSOR_DIR", "")
_TENSOR_COUNTS: dict[tuple[int, str, int], int] = {}


def enabled() -> bool:
    return _ENABLED


def gdn_enabled(layer_id: int) -> bool:
    if not _GDN_ENABLED:
        return False
    if _CAPTURE_READY and not os.path.exists(_CAPTURE_READY):
        return False
    if _GDN_LAYERS is None:
        return True
    return int(layer_id) in _GDN_LAYERS


def _rank() -> int:
    try:
        from sglang.srt.runtime_context import get_parallel
        return get_parallel().tp_rank
    except Exception:
        return 0


def _append_jsonl(path: str, rec: dict) -> None:
    line = json.dumps(rec)
    with _LOCK:
        with open(path, "a") as f:
            f.write(line + "\n")


def dump_gdn_tokens(layer_id: int, tag: str, x: torch.Tensor,
                    abs_pos=None) -> None:
    """Dump per-token L2 norm of a tensor, shape [T, ...]. Reduces over all
    but the first dim. Used to compare post-conv1d / post-gating tensors
    token-by-token between baseline and PIC.

    `abs_pos` (optional): per-token abs position in the full sequence.
    When provided, the comparator can reindex BASE[abs_pos] to align with
    PIC's batch-order norms (needed when PIC's batch ≠ BASE's tail, e.g.
    recompute mode with seam>0 puts hit-seg sink tokens in batch)."""
    if _STATE_ONLY or not gdn_enabled(layer_id):
        return
    rank = _rank()
    if rank != 0 and not (_TOKEN_TENSORS and _STATE_ALL_RANKS):
        return
    t = x.detach().reshape(x.shape[0], -1).to(torch.float32)
    norms = t.norm(dim=-1).cpu().tolist()
    rec = {
        "layer": int(layer_id), "tag": tag, "T": int(x.shape[0]),
        "rank": _rank(),
        "norms": [float(n) for n in norms],
    }
    if abs_pos is not None:
        rec["abs_pos"] = [int(p) for p in abs_pos]
    if _TOKEN_TENSORS and _TENSOR_DIR:
        os.makedirs(_TENSOR_DIR, exist_ok=True)
        key = (int(layer_id), str(tag), rank)
        with _LOCK:
            idx = _TENSOR_COUNTS.get(key, 0)
            _TENSOR_COUNTS[key] = idx + 1
        path = os.path.join(_TENSOR_DIR, f"L{int(layer_id):03d}_{tag}_r{rank}_{idx}.pt")
        torch.save(x.detach().to(torch.float32).cpu(), path)
        rec.update(tensor_path=path, dtype=str(x.dtype), shape=list(x.shape))
    _append_jsonl(_GDN_PATH if rank == 0 else f"{_GDN_PATH}.rank{rank}", rec)


def dump_compose_intermediate(layer_id: int, tag: str, seg_i: int,
                              tensor: torch.Tensor) -> None:
    """Dump a per-segment compose intermediate. Stores fp32 norm + first-8
    flat values, plus checksum samples from later regions to detect layout
    drift (head[:8] alone could miss differences in tail). When
    PIC_DIAG_TENSOR_DIR is set, also persists the full flat tensor for
    offline element-wise diff."""
    if _STATE_ONLY or not gdn_enabled(layer_id) or _rank() != 0:
        return
    f = tensor.detach().to(torch.float32).flatten()
    n = int(f.numel())
    rec = {
        "layer": int(layer_id), "tag": tag, "seg_i": int(seg_i),
        "rank": _rank(),
        "numel": n,
        "norm": float(f.norm().item()),
        "head": [float(v) for v in f[:8].cpu().tolist()],
    }
    if n >= 128:
        rec["sample_64_72"] = [float(v) for v in f[64:72].cpu().tolist()]
        rec["sample_mid"] = [float(v) for v in f[n // 2 : n // 2 + 8].cpu().tolist()]
        rec["sample_tail"] = [float(v) for v in f[-8:].cpu().tolist()]
    if _TENSOR_DIR:
        os.makedirs(_TENSOR_DIR, exist_ok=True)
        key = (int(layer_id), str(tag), int(seg_i), _rank())
        with _LOCK:
            idx = _TENSOR_COUNTS.get(key, 0)
            _TENSOR_COUNTS[key] = idx + 1
        safe_tag = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(tag))
        path = os.path.join(
            _TENSOR_DIR,
            f"L{int(layer_id):03d}_S{int(seg_i):02d}_{safe_tag}_r{_rank()}_{idx}.pt",
        )
        torch.save(f.cpu(), path)
        rec["tensor_path"] = path
    _append_jsonl(_GDN_PATH, rec)


def capture_ssm_state(layer_id, tag, states, cache_indices) -> None:
    if gdn_enabled(layer_id):
        dump_ssm_state(layer_id, tag, states[cache_indices[0].item()])


def dump_ssm_state(layer_id: int, tag: str, state: torch.Tensor) -> None:
    """Dump final SSM state; optional all-rank capture uses separate files."""
    if not gdn_enabled(layer_id):
        return
    rank = _rank()
    if rank != 0 and not _STATE_ALL_RANKS:
        return
    f = state.detach().to(torch.float32)
    rec = {
        "layer": int(layer_id), "tag": tag, "rank": rank,
        "norm": float(f.norm().item()),
        "shape": [int(x) for x in f.shape],
        "head": [float(v) for v in f.flatten()[:8].cpu().tolist()],
    }
    if _TENSOR_DIR:
        os.makedirs(_TENSOR_DIR, exist_ok=True)
        key = (int(layer_id), str(tag), _rank())
        with _LOCK:
            idx = _TENSOR_COUNTS.get(key, 0)
            _TENSOR_COUNTS[key] = idx + 1
        safe_tag = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(tag))
        path = os.path.join(
            _TENSOR_DIR, f"layer{int(layer_id):03d}_{safe_tag}_rank{_rank()}_{idx}.pt"
        )
        torch.save(f.cpu(), path)
        rec["tensor_path"] = path
    path = _GDN_PATH if rank == 0 else f"{_GDN_PATH}.rank{rank}"
    _append_jsonl(path, rec)


# ---------------------------------------------------------------------------
# Shared bundle emitters
#
# Same shape on BASE and PIC, only the `prefix` differs ("base" vs "pic").
# Every helper is env-gated internally via the underlying primitives — calls
# are cheap no-ops when PIC_DIAG_GDN is unset.
# ---------------------------------------------------------------------------


def dump_qkvgb(layer_id, prefix, q, k, v, g, beta, abs_pos=None):
    for name, t in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)):
        if t is None:
            continue
        dump_gdn_tokens(layer_id, f"{prefix}_{name}", t, abs_pos=abs_pos)


def dump_o(layer_id, prefix, core_attn_out, abs_pos=None):
    o = core_attn_out if core_attn_out.dim() != 4 else core_attn_out[0]
    dump_gdn_tokens(layer_id, f"{prefix}_o", o, abs_pos=abs_pos)


def dump_ssm_finals(layer_id, h_accum_buf, batch_size):
    """Per-req SSM final state dump for the PIC path. BASE writes a single
    `base_ssm_final` via dump_ssm_state directly."""
    for req_idx in range(batch_size):
        dump_ssm_state(layer_id, "pic_ssm_final", h_accum_buf[req_idx])


def dump(layer_id: int, kind: str, hidden: torch.Tensor) -> None:
    """Append a fingerprint line. `hidden` shape: [T, H] or [..., H]."""
    if not _ENABLED:
        return
    try:
        from sglang.srt.runtime_context import get_parallel

        rank = get_parallel().tp_rank
    except Exception:
        rank = 0
    if rank != 0:
        return

    h = hidden
    if h.dim() >= 2:
        h = h.reshape(-1, h.shape[-1])[-1]  # last token
    h32 = h.detach().to(torch.float32).cpu()
    rec = {
        "layer": int(layer_id),
        "kind": kind,
        "rank": int(rank),
        "T": int(hidden.reshape(-1, hidden.shape[-1]).shape[0])
        if hidden.dim() >= 2
        else 1,
        "norm": float(h32.norm().item()),
        "head": [float(x) for x in h32[:8].tolist()],
    }
    # Workers inherit the path at boot; the ready file excludes warmups.
    tensor_dir = _LAYER_TENSOR_DIR
    ready = not _CAPTURE_READY or os.path.exists(_CAPTURE_READY)
    if tensor_dir and ready and kind == "linear" and rec["T"] > 1:
        os.makedirs(tensor_dir, exist_ok=True)
        tensor_path = os.path.join(tensor_dir, f"layer_{int(layer_id):03d}.pt")
        with _LOCK:
            if os.path.exists(tensor_path):
                raise RuntimeError(f"Duplicate prefill residual for layer {layer_id}")
            torch.save(h32, tensor_path)
        rec["tensor_path"] = tensor_path
    line = json.dumps(rec)
    with _LOCK:
        with open(_PATH, "a") as f:
            f.write(line + "\n")


def capture_layer(layer_id, kind, hidden_states, forward_batch):
    if enabled():
        from sglang.srt.layers.layer_boundary.residual import batch

        dump(layer_id, kind, batch.snapshot(hidden_states, forward_batch))
