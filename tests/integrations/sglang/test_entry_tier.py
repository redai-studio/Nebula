"""Self-check for _entry_tier derived residency tier (picache.py).

Contract (spec §3.1): device dominates host. An entry with device slots
(full_kv_slots set) is "device" even if a host copy exists; only host_value
set is "host"; neither set is an error (the entry should have been dropped).

Run: python tests/integrations/sglang/test_entry_tier.py
"""
import torch

from nebula.integrations.sglang.cache.picache import SegmentEntry, _entry_tier


def _entry(**overrides):
    e = SegmentEntry(
        seg_hash=b"seg",
        full_kv_slots=torch.arange(4, dtype=torch.int64),
        mamba_state_slot=42,
        token_ids=torch.arange(4, dtype=torch.int64),
    )
    for k, v in overrides.items():
        setattr(e, k, v)
    return e


def test_device_dominates_host():
    # device slots + a host copy present -> still "device".
    e = _entry(host_value=torch.arange(4, dtype=torch.int64) + 1000)
    assert _entry_tier(e) == "device", _entry_tier(e)


def test_host_only():
    e = _entry(full_kv_slots=None, host_value=torch.arange(4, dtype=torch.int64) + 1000)
    assert _entry_tier(e) == "host", _entry_tier(e)


def test_both_none_raises():
    e = _entry(full_kv_slots=None, host_value=None)
    try:
        _entry_tier(e)
    except ValueError as ex:
        assert "seg" in str(ex), str(ex)  # names the seg_hash
    else:
        raise AssertionError("expected ValueError for a residency-less entry")


if __name__ == "__main__":
    test_device_dominates_host()
    test_host_only()
    test_both_none_raises()
    print("OK: device dominates host; host-only -> host; both-None -> raises")
