"""Test that Req.init_next_round_input wires PIC fields from MatchResult."""
from array import array

import torch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.sampling.sampling_params import SamplingParams


class FakeCache:
    page_size = 1

    def swa_reprefill_tail_tokens(self):
        return 0

    def supports_mamba(self):
        return True

    def match_prefix(self, params):
        from nebula.integrations.sglang.cache.picache import SegmentEntry

        entry = SegmentEntry(
            seg_hash=b"\x01" * 16,
            full_kv_slots=torch.tensor([100, 101, 102], dtype=torch.int64),
            mamba_state_slot=7,
            token_ids=torch.tensor([1, 2, 3], dtype=torch.int64),
        )
        return MatchResult(
            device_prefix_len=3,
            last_device_node=None,
            last_host_node=None,
            best_match_node=None,
            pic_segment_entries=[entry, None],
        )


def _make_req():
    req = Req(
        rid="test-rid",
        origin_input_text="",
        origin_input_ids=array("q", [1, 2, 3, 4, 5]),
        sampling_params=SamplingParams(),
    )
    req.pic_segments = [(0, 3), (3, 5)]
    return req


def test_init_next_round_input_populates_pic_fields():
    req = _make_req()
    req.init_next_round_input(tree_cache=FakeCache())
    assert req.prefix_len == 3
    assert req.kv.cache_protected_len == 3
    assert len(req.pic_segment_entries) == 1
    assert req.pic_hit_segments == [(0, 3, b"\x01" * 16)]
    assert req.pic_miss_segments == [(3, 5)]
    assert req.pic_miss_token_positions.tolist() == [3, 4]


def test_init_next_round_input_merges_seam_in_input_order():
    req = _make_req()
    req.pic_hit_seam_positions = {(0, 3): [2, 0]}
    req.init_next_round_input(tree_cache=FakeCache())
    assert req.pic_miss_token_positions.tolist() == [0, 2, 3, 4]
