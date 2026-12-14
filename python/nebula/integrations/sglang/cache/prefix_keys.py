"""Real token buffers with prefix-local cache identity for PIC compilation scopes."""
from array import array
import struct

import numpy as np

from nebula.integrations.sglang.serving.segments import (
    resolve_segment_roles, seg_is_cacheable, segment_dummy_ids, segment_hash,
)


RADIX_PREFIX_SEG0_HASH = b"__radix_prefix_seg0__"


class ScopedTokens(array):
    """Keep model IDs unchanged; only radix comparison and hashing read scopes."""
    def __new__(cls, values=(), scopes=None):
        result = super().__new__(cls, 'q', values)
        scopes = getattr(values, 'scopes', ()) if scopes is None else scopes
        normalized = []
        for start, end, identity in scopes:
            if not 0 <= start <= end or len(identity) != 16:
                raise ValueError('invalid prefix-cache scope')
            end = min(end, len(result))
            if start >= end:
                continue
            if normalized and normalized[-1][1] > start:
                raise ValueError('overlapping prefix-cache scopes')
            if normalized and normalized[-1][1] == start and normalized[-1][2] == identity:
                normalized[-1] = (normalized[-1][0], end, identity)
            else:
                normalized.append((start, end, identity))
        result.scopes = tuple(normalized)
        return result

    def __getitem__(self, key):
        values = super().__getitem__(key)
        if not isinstance(key, slice):
            return values
        start, stop, step = key.indices(len(self))
        if step != 1:
            scopes = [(i, i+1, identity) for i, p in enumerate(range(start, stop, step))
                      if (identity := self._scope_at(p)) is not None]
        else:
            scopes = [(max(s,start)-start, min(e,stop)-start, identity)
                      for s,e,identity in self.scopes if s < stop and e > start]
        return type(self)(values, scopes)

    def __eq__(self, other):
        equal = array.__eq__(self, other)
        return equal if equal is NotImplemented else equal and self.scopes == getattr(other, 'scopes', ())

    def __ne__(self, other):
        return not self == other

    def _scope_at(self, offset):
        return next((identity for s,e,identity in self.scopes if s <= offset < e), None)

    def cache_key_copy(self):
        return self[:]

    __copy__ = cache_key_copy

    def extend(self, values):
        offset = len(self)
        scopes = getattr(values, 'scopes', ())
        super().extend(values)
        if scopes:
            merged = list(self.scopes)
            for start,end,identity in scopes:
                start,end = start+offset,end+offset
                if merged and merged[-1][1] == start and merged[-1][2] == identity:
                    merged[-1] = (merged[-1][0],end,identity)
                else:
                    merged.append((start,end,identity))
            self.scopes = tuple(merged)

    def cache_concat(self, values):
        result = self[:]
        result.extend(values)
        return result

    def cache_prepend(self, values):
        return type(self)(values).cache_concat(self)

    __add__ = cache_concat
    __radd__ = cache_prepend

    def cache_child_key(self, offset, page_size, is_bigram):
        end = offset + page_size + int(is_bigram)
        plain = ([(self[i], self[i+1]) for i in range(offset, offset+page_size)]
                 if is_bigram else list(array.__getitem__(self, slice(offset, end))))
        plain = plain[0] if page_size == 1 else tuple(plain)
        scopes = tuple(self._scope_at(i) for i in range(offset, end))
        return (plain, scopes) if any(scopes) else plain

    def cache_hash(self, prior_digest, page_size, is_bigram=False):
        # Hash pages in native C++; fully global pages keep native byte identity.
        from sglang.srt.mem_cache.cpp_utils.native_hash import get_native_hash, _load_native_hash_module
        from sglang.srt.mem_cache.radix_cache import RadixKey

        raw = np.frombuffer(self, dtype=np.int64)
        n = max(0, len(self)-int(is_bigram))
        if not self.scopes or n == 0:
            return get_native_hash(RadixKey(array('q', self), is_bigram=is_bigram), prior_digest, page_size)
        if page_size is not None and page_size <= 0:
            raise ValueError('page_size must be positive')
        size = page_size or n
        dirty = np.zeros(n, dtype=bool)
        for start,end,_ in self.scopes:
            dirty[max(0,start-int(is_bigram)):min(end,n)] = True
        pages = np.logical_or.reduceat(dirty, np.arange(0,n,size))
        boundaries = [0, *(np.flatnonzero(pages[1:] != pages[:-1])+1).tolist(), len(pages)]
        result = []
        for first,last in zip(boundaries,boundaries[1:]):
            start,end = first*size, min(last*size,n)
            if not pages[first]:
                key = RadixKey(array('q', array.__getitem__(self, slice(start,end+int(is_bigram)))), is_bigram=is_bigram)
                hashes = get_native_hash(key, prior_digest, page_size)
            else:
                values = raw[start:end+int(is_bigram)]
                if np.any(values < 0) or np.any(values > np.iinfo(np.uint32).max):
                    raise ValueError('token id does not fit in uint32')
                words = np.zeros((end-start, 6*(1+int(is_bigram))), dtype=np.uint32)
                for shift in range(1+int(is_bigram)):
                    base = shift*6
                    words[:,base+1] = raw[start+shift:end+shift]
                    for s,e,identity in self.scopes:
                        a,b = max(s,start+shift), min(e,end+shift)
                        if a < b:
                            words[a-start-shift:b-start-shift,base] = 1
                            words[a-start-shift:b-start-shift,base+2:base+6] = np.frombuffer(identity,dtype='<u4')
                hashes = _load_native_hash_module().get_hash(words.reshape(-1),end-start,words.shape[1],False,prior_digest,page_size)
            if page_size is None:
                return hashes
            result.extend(hashes)
            if hashes:
                prior_digest = bytes.fromhex(hashes[-1])
        return result


def _digest_ids(ids):
    # A single pass only. Never retain this int32 snapshot on a mutable request.
    if (type(ids) in (array, ScopedTokens) and ids and ids.typecode == "q"
            and ids.itemsize == 8 and array("i").itemsize == 4):
        values = np.frombuffer(ids, dtype=np.int64)
        # Fall back to per-span conversion for out-of-range tokens. They may
        # belong to global spans which never contribute to a PIC digest.
        if values.min() >= -(1 << 31) and values.max() < (1 << 31):
            return memoryview(values.astype(np.int32)).toreadonly()
    return None


def segment_role_index(req, *, original=False, roles=None, pack_ids=False):
    """Index one lookup pass. A radix rebase changes the segment layout."""
    segments = getattr(req, "pic_prebase_segments", None) if original else None
    if original:
        roles = getattr(req, "pic_prebase_roles", None)
    if roles is None:
        roles = resolve_segment_roles(req)
    indices = {}
    for i, span in enumerate(segments if segments is not None else req.pic_segments):
        indices.setdefault(tuple(span), i)  # Preserve list.index on repeated spans.
    packed = None
    if pack_ids and len(indices) > 1:
        packed = _digest_ids(getattr(req, "origin_input_ids", None))
    return indices, roles, packed


def segment_cache_key(
    req, span, *, dummy_ids=(), recurrent_prefix=0, position_correction=True,
    recurrent_transition=None, original=False, role_index=None,
) -> bytes:
    """Compilation recipe is part of identity; placement is deliberately absent."""
    indices, roles, packed = role_index or segment_role_index(req, original=original)
    try:
        index = indices[tuple(span)]
    except KeyError:
        raise ValueError(f"{tuple(span)!r} is not in list") from None
    context = b""
    if roles[index] == "chunk":
        flags = getattr(req, "pic_prebase_cacheable", None) if original else None
        local = flags[index] if flags is not None else seg_is_cacheable(req, index)
        dummy = segment_dummy_ids(dummy_ids, roles[index], local=local)
        if dummy or recurrent_prefix:
            context = struct.pack("<II?", recurrent_prefix, len(dummy), bool(dummy) and position_correction)
            context += b"".join(struct.pack("<I", token) for token in dummy)
    if recurrent_transition:
        context += b"transition-state\0"
    # The PIC digest reads IDs and the recipe above. Scoped slices would
    # rescan every radix scope for each segment, only to discard the scopes.
    if packed is not None:
        return segment_hash(packed[span[0]:span[1]], context=context)
    ids = req.origin_input_ids
    if (getattr(req, "pic_scatter_single_seg", False) and len(indices) == 1
            and type(ids) in (array, ScopedTokens) and ids.typecode == "q"
            and span[0] == 0 and span[1] == len(ids)):
        # Queue checks, admission and retirement revisit the same scatter.
        # Compare owned bytes: even an in-place token edit invalidates the key.
        raw = ids.tobytes()
        cached = getattr(req, "_pic_scatter_digest", None)
        if cached is not None and cached[0] == context and cached[1] == raw:
            return cached[2]
        key = segment_hash(ids, context=context)
        req._pic_scatter_digest = (context, raw, key)
        return key
    if type(ids) is ScopedTokens:
        return segment_hash(array.__getitem__(ids, slice(span[0], span[1])), context=context)
    return segment_hash(ids[span[0]:span[1]], context=context)


def scope_request_tokens(req, algorithm, *, dummy_ids=(), contextual_only=False):
    """Freeze identity from the original plan, before radix rebasing or decode."""

    origin = req.origin_input_ids
    if isinstance(origin, ScopedTokens):
        return
    scopes = []
    if not contextual_only:
        hash_ids = (_digest_ids(origin) if len(req.pic_segments) > 1 else None) or origin
        recipe = repr((algorithm.name, algorithm.settings)).encode()
        # Older selector checkpoints could publish independently compiled KV.
        namespace = (b'Nebula-prefix-v2\0' if getattr(algorithm, "requires_global_scoring_prefix", False)
                     else b'Nebula-prefix-v1\0')
        roles = resolve_segment_roles(req)
        for i, (start,end) in enumerate(req.pic_segments):
            if not req.pic_segment_cacheable[i]:
                continue
            if not 0 <= start < end <= len(origin):
                raise ValueError('local span is outside the request')
            dummy = segment_dummy_ids(dummy_ids, roles[i], local=True)
            context = (namespace + recipe + roles[i].encode()
                       + bytes([i == len(req.pic_segments)-1]) + array('q',dummy).tobytes())
            scopes.append((start,end,segment_hash(hash_ids[start:end],context=context)))
    req.origin_input_ids = ScopedTokens(origin, scopes)
    req.full_untruncated_fill_ids = ScopedTokens(getattr(req,'full_untruncated_fill_ids',origin), scopes)


def selector_radix_end(req, up_to, settings, dummy_ids):
    """Stop before the first independently compiled document lacking selector correction."""
    borrowed = getattr(req, "uni_radix_prefix_len", 0)
    if up_to <= borrowed:
        return up_to
    scored = getattr(req, "pic_global_scoring_len", 0)
    hits = {(start, end) for start, end, key in req.pic_hit_segments
            if key != RADIX_PREFIX_SEG0_HASH}
    for index, ((start, end), local) in enumerate(zip(req.pic_segments, req.pic_segment_cacheable, strict=True)):
        if start >= up_to:
            break
        if not local or end <= borrowed or start == end:
            continue
        # At position zero, a cold segment without dummy tokens has its full causal context.
        if start == 0 and (start, end) in req.pic_miss_segments and (
            not dummy_ids or not segment_dummy_ids(dummy_ids, resolve_segment_roles(req)[index], local=True)
        ):
            continue
        if (start, end) not in hits or (settings.has_recompute_budget and end > scored):
            return max(start, borrowed)
    return up_to
