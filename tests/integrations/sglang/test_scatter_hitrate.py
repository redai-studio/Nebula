"""Unit test for PIC scatter cache-hit-rate accounting (design/plan 2026-07-17).

Runs on QS (`/usr/bin/python`); imports scatter_xfer which needs torch.
    python -m pytest tests/integrations/sglang/test_scatter_hitrate.py
"""


class _FakeSched:
    def __init__(self, flags):
        self.__dict__["_pic_scatter_seg_recomputed"] = dict(flags)


class _FakeReq:
    def __init__(self, pic_segments, pic_combine, origin_input_ids=None,
                 uni_radix_prefix_len=0, pic_prebase_segments=None,
                 uni_used_radix=False):
        self.pic_segments = pic_segments
        self.pic_segment_cacheable = [True] * max(0, len(pic_segments) - 1) + ([False] if pic_segments else [])
        self.pic_prebase_cacheable = ([True] * (len(pic_prebase_segments) - 1) + [False]
                                     if pic_prebase_segments else None)
        self.pic_combine = pic_combine
        self.origin_input_ids = origin_input_ids
        self.uni_radix_prefix_len = uni_radix_prefix_len
        self.pic_prebase_segments = pic_prebase_segments
        self.uni_used_radix = uni_used_radix


def test_cached_tokens_counts_only_hits():
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    # 3 segments: seg0 hit (len 100), seg1 miss (len 50), seg2 flag-missing (len 30).
    # Only seg0 counts. seg2 missing flag → treated as miss (conservative).
    segs = [(0, 100), (100, 150), (150, 180)]
    combine = [
        {"room": "R", "seg_index": 0},
        {"room": "R", "seg_index": 1},
        {"room": "R", "seg_index": 2},
    ]
    flags = {("R", 0): False, ("R", 1): True}  # False=hit, True=recomputed(miss)
    sched = _FakeSched(flags)
    req = _FakeReq(segs, combine)

    got = pic_combine_cached_tokens(sched, req)
    assert got == 100, got
    # consumed flags popped; missing one never inserted.
    assert sched._pic_scatter_seg_recomputed == {}, sched._pic_scatter_seg_recomputed
    print("OK cached_tokens counts only hits ->", got)


def test_cached_tokens_empty():
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    assert pic_combine_cached_tokens(_FakeSched({}), _FakeReq([], [])) == 0
    print("OK empty combine -> 0")


def test_cached_tokens_b_gt_0_synthetic_seg0_no_indexerror():
    # BUG2: radix prefix reuse (b>0) makes UniCache.match_prefix fold the k leading
    # segments in [0,b) into ONE synthetic seg0 and overwrite req.pic_segments, so
    # the live list (rebased, shorter) no longer matches the frontend's ORIGINAL
    # seg_index numbering. Billing must index the preserved pre-rebase list. With
    # k=3 dropped, seg_index=3 overruns the 3-element rebased list -> IndexError on
    # the old code. Fix bills against pic_prebase_segments -> correct (s,t), no crash.
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    prebase = [(0, 2), (2, 4), (4, 6), (6, 9), (9, 12)]  # original 5 segs, last=Q
    rebased = [(0, 6), (6, 9), (9, 12)]                   # seg0 folds segs 0..2
    combine = [
        {"room": "R", "seg_index": 0},
        {"room": "R", "seg_index": 1},
        {"room": "R", "seg_index": 2},
        {"room": "R", "seg_index": 3},
    ]
    # seg3 (6,9) len 3 hit; seg0/1/2 recomputed (miss).
    flags = {("R", 0): True, ("R", 1): True, ("R", 2): True, ("R", 3): False}
    req = _FakeReq(rebased, combine, origin_input_ids=list(range(12)),
                   uni_radix_prefix_len=6, pic_prebase_segments=prebase,
                   uni_used_radix=True)
    got = pic_combine_cached_tokens(_FakeSched(flags), req)
    assert got == 9, got   # true PC prefix6 + PIC seg3 length3; original indexes
    print("OK b>0 synthetic seg0 bills original ranges ->", got)


def test_cached_tokens_b0_no_prebase_uses_pic_segments():
    # b==0: no rebase, no pic_prebase_segments -> billing uses req.pic_segments
    # (already original numbering), unchanged behavior.
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    segs = [(0, 100), (100, 150), (150, 180)]
    combine = [{"room": "R", "seg_index": 0}, {"room": "R", "seg_index": 1}]
    flags = {("R", 0): False, ("R", 1): True}  # seg0 hit (100), seg1 miss
    req = _FakeReq(segs, combine, origin_input_ids=list(range(180)),
                   uni_radix_prefix_len=0, pic_prebase_segments=None)
    got = pic_combine_cached_tokens(_FakeSched(flags), req)
    assert got == 100, got
    print("OK b==0 uses pic_segments ->", got)


def test_cached_tokens_prefix_clips_pic_hits_and_consumes_all_flags():
    from types import SimpleNamespace
    from nebula.integrations.sglang.serving.segments import segment_hash
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    segments = [(0, 4), (4, 8), (8, 12), (12, 15)]
    origin = list(range(15))
    hashes = [segment_hash(origin[s:t]) for s, t in segments]
    req = _FakeReq(segments, [{"room": "R", "seg_index": i} for i in (0, 1)],
                   origin, uni_radix_prefix_len=6, uni_used_radix=True)
    sched = _FakeSched({("R", 0): True, ("R", 1): False})
    # Room flags remain authoritative; only omitted local legs consume the
    # compatibility hash flags, exactly as on the b=0 path.
    sched._pic_local_seg_recomputed = {hashes[0]: False, hashes[1]: True, hashes[2]: False}
    sched.tree_cache = SimpleNamespace(_pic_combine_hit_hashes=set(hashes[:3]), segment_key=lambda req, span, **_: segment_hash(req.origin_input_ids[slice(*span)]))
    assert pic_combine_cached_tokens(sched, req) == 12  # PC6 + PIC2 + local PIC4
    assert sched._pic_scatter_seg_recomputed == {}
    assert sched._pic_local_seg_recomputed == {hashes[0]: False, hashes[1]: True}


def test_cached_tokens_ignores_unused_stale_radix_length():
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    req = _FakeReq([(0, 4), (4, 8)], [{"room": "R", "seg_index": 0}],
                   uni_radix_prefix_len=6, uni_used_radix=False)
    sched = _FakeSched({("R", 0): False})
    assert pic_combine_cached_tokens(sched, req) == 4
    assert sched._pic_scatter_seg_recomputed == {}


def test_cached_tokens_excludes_locally_recomputed_released_transfers():
    from types import SimpleNamespace
    from nebula.integrations.sglang.serving.segments import segment_hash
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    origin = list(range(13))
    segments = [(0, 4), (4, 8), (8, 12), (12, 13)]
    req = _FakeReq(segments, [{"room": "R", "seg_index": 0}], origin)
    req.pic_miss_segments = [(0, 4), (4, 8), (12, 13)]
    sched = _FakeSched({("R", 0): False})
    hashes = [segment_hash(origin[s:t]) for s, t in segments[:3]]
    sched._pic_local_seg_recomputed = {hashes[1]: False, hashes[2]: False}
    sched.tree_cache = SimpleNamespace(_pic_combine_hit_hashes=set(hashes), segment_key=lambda req, span, **_: segment_hash(req.origin_input_ids[slice(*span)]))
    # Source hits that were evicted before admission are misses at the home.
    assert pic_combine_cached_tokens(sched, req) == 4
    assert sched._pic_scatter_seg_recomputed == {}
    assert sched._pic_local_seg_recomputed == {}


def test_cached_tokens_b0_preserves_repeated_hash_local_flag_precedence():
    from types import SimpleNamespace
    from nebula.integrations.sglang.serving.segments import segment_hash
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    origin = [1, 2, 3, 4, 1, 2, 3, 4, 9]
    h = segment_hash(origin[:4])
    req = _FakeReq([(0, 4), (4, 8), (8, 9)], [{"room": "R", "seg_index": 0}], origin)
    sched = _FakeSched({("R", 0): True})
    sched._pic_local_seg_recomputed = {h: True}
    sched.tree_cache = SimpleNamespace(_pic_combine_hit_hashes={h}, segment_key=lambda req, span, **_: segment_hash(req.origin_input_ids[slice(*span)]))
    assert pic_combine_cached_tokens(sched, req) == 0
    assert sched._pic_local_seg_recomputed == {}



def test_notif_parse_contract():
    # Mirrors the drain_transfers ingest branch; guards the wire format
    # {room}|{seg}|mamba|r{0,1} that _fire_write emits.
    def ingest(messages):
        seen, flags = set(), {}
        for m in messages:
            parts = m.split(b"|")
            if len(parts) == 4 and parts[2] == b"mamba" and parts[3][:1] == b"r":
                flags[(int(parts[0]), int(parts[1]))] = parts[3] == b"r1"
                seen.add(b"|".join(parts[:3]))
            else:
                seen.add(m)
        return seen, flags

    seen, flags = ingest([b"12345|3|mamba|r1", b"12345|3|kv", b"12345|2|mamba|r0"])
    assert flags == {(12345, 3): True, (12345, 2): False}, flags
    assert b"12345|3|mamba" in seen and b"12345|3|kv" in seen, seen
    assert b"12345|2|mamba" in seen, seen
    # base mamba tag (not the |r suffixed one) is what want_mamba matches.
    assert b"12345|3|mamba|r1" not in seen, seen
    print("OK notif parse contract")


if __name__ == "__main__":
    test_cached_tokens_counts_only_hits()
    test_cached_tokens_empty()
    test_cached_tokens_b_gt_0_synthetic_seg0_no_indexerror()
    test_cached_tokens_b0_no_prebase_uses_pic_segments()
    test_notif_parse_contract()
    print("ALL PASS")


def test_global_segments_never_bill_pic_hits():
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    req = _FakeReq([(0, 3), (3, 7), (7, 9)],
                   [{"room": "R", "seg_index": i} for i in range(3)])
    req.pic_segment_cacheable = [False, True, False]
    sched = _FakeSched({("R", i): False for i in range(3)})
    assert pic_combine_cached_tokens(sched, req) == 4
    assert sched._pic_scatter_seg_recomputed == {}
