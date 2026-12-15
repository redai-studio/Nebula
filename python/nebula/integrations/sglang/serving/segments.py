"""Application-defined local PIC spans and contextual, global text spans."""
from __future__ import annotations

import hashlib
from typing import Iterable, List, Tuple, Union

import torch

TokenIdsLike = Union[Iterable[int], torch.Tensor]


def split_and_tokenize(
    text: str,
    tokenizer,
) -> Tuple[List[int], List[Tuple[int, int]], List[bool]]:
    """Remove flat <pic> tags before encoding; only enclosed text is local."""
    ids: List[int] = []
    offsets: List[Tuple[int, int]] = []
    cacheable: List[bool] = []

    def append(part, local):
        seg_ids = tokenizer.encode(part, add_special_tokens=False)
        if not seg_ids:
            return
        start = len(ids)
        ids.extend(seg_ids)
        offsets.append((start, len(ids)))
        cacheable.append(local)

    while text:
        regular, opening, rest = text.partition("<pic>")
        if "</pic>" in regular:
            raise ValueError("PIC closing tag has no opening tag")
        append(regular, False)
        if not opening:
            break
        local, closing, text = rest.partition("</pic>")
        if not closing or "<pic>" in local:
            raise ValueError("PIC tags must be balanced and cannot nest")
        append(local, True)
    return ids, offsets, cacheable


def seg_is_cacheable(req, idx: int) -> bool:
    """Read the aligned local/PIC flag; contextual global spans never publish."""
    flags = req.pic_segment_cacheable
    assert flags is not None and 0 <= idx < len(flags), (
        f"pic_segment_cacheable missing/out-of-range: idx={idx} flags={flags}"
    )
    return bool(flags[idx])


def resolve_segment_roles(req) -> List[str]:
    """Resolve semantic roles independently of whether a segment is stored."""
    segments = req.pic_segments or []
    roles = getattr(req, "pic_segment_roles", None)
    if roles is None:
        roles = ["chunk" if seg_is_cacheable(req, i) else "global" for i in range(len(segments))]
        if roles and roles[0] == "global":
            roles[0] = "system"
        if roles and roles[-1] != "chunk":
            roles[-1] = "query"
        if len(roles) == 1 and roles[0] == "chunk":
            meta = getattr(req, "pic_scatter_meta", None) or {}
            if meta.get("segment_role") is not None:
                roles[0] = meta["segment_role"]
    else:
        roles = list(roles)
    if len(roles) != len(segments):
        raise ValueError("pic_segment_roles must match segments and contain system, chunk, global or query")
    for i, role in enumerate(roles):
        if role == "chunk":
            continue
        if role not in ("system", "global", "query"):
            raise ValueError("pic_segment_roles must match segments and contain system, chunk, global or query")
        if role == "system" and i != 0 or role == "query" and i != len(roles) - 1:
            raise ValueError("system must be first and query must be last")
        if role in ("global", "query") and seg_is_cacheable(req, i):
            raise ValueError("global/query segments cannot be cacheable")
    return roles


def segment_dummy_ids(dummy_ids: Tuple[int, ...], role: str, *, local: bool) -> Tuple[int, ...]:
    return dummy_ids if local and role == "chunk" else ()


def segment_hash(token_ids: TokenIdsLike, *, context: bytes = b"") -> bytes:
    """sha256(token_ids_as_int32_little_endian)[:16].

    Hash collisions are extremely unlikely with 128 bits; PICache falls back to
    full token_ids equality on the rare collision path (see design §1 decision 11).
    Nonempty context separates incompatible compilation recipes.
    """
    if isinstance(token_ids, torch.Tensor):
        arr = token_ids.detach().to(torch.int32).cpu().contiguous().numpy().tobytes()
    elif isinstance(token_ids, memoryview) and token_ids.format == "i" and token_ids.ndim == 1:
        arr = token_ids.tobytes()
    else:
        import array

        arr = array.array("i", list(token_ids)).tobytes()
    if context:
        arr = b"Nebula\0" + len(context).to_bytes(4, "little") + context + arr
    return hashlib.sha256(arr).digest()[:16]


def get_pic_prefix_dummy_ids(tokenizer, count: int, *, bos_token_id=None, content=None) -> List[int]:
    """Return complete custom-text tokens, otherwise count configured BOS IDs."""
    if type(count) is not int or count < 0:
        raise ValueError("dummy token count must be a nonnegative integer")
    if content is not None:
        if not isinstance(content, str) or not content:
            raise ValueError("dummy content must be nonempty text")
        if tokenizer is None:
            raise ValueError("custom dummy content requires a tokenizer")
        ids = tokenizer.encode(content, add_special_tokens=False)
        if not ids:
            raise ValueError("dummy content encodes to no tokens")
        return ids
    if count == 0:
        return []
    token_id = getattr(tokenizer, "bos_token_id", None)
    if token_id is None:
        token_id = bos_token_id
    if type(token_id) is not int or token_id < 0:
        raise ValueError("dummy warmup requires a BOS token ID from the tokenizer or model config")
    return [token_id] * count
