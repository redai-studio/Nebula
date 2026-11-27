"""PIC metadata participates in native dataclass batch snapshots."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from nebula.algorithms.hypic import HYPICSetting
from nebula.algorithms.interface import FullAttentionPIC, LinearAttentionPIC
from nebula.algorithms.registry import get_algorithm
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode


def test_pic_fields_survive_forward_batch_replacement():
    tokens = torch.tensor([10, 11])
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=tokens,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([2]),
        out_cache_loc=torch.tensor([0, 1]),
        seq_lens_sum=2,
        pic_algorithm=get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0)),
        pic_reqs=[SimpleNamespace(pic_hit_segments=[(0, 1, b"segment")])],
        pic_segment_forward=object(),
    )
    snapshot = replace(batch, batch_size=2)
    assert snapshot.pic_algorithm is batch.pic_algorithm
    assert isinstance(snapshot.pic_algorithm, FullAttentionPIC)
    assert isinstance(snapshot.pic_algorithm, LinearAttentionPIC)
    assert snapshot.pic_reqs is batch.pic_reqs
    assert snapshot.pic_segment_forward is batch.pic_segment_forward
    assert snapshot.batch_size == 2 and batch.batch_size == 1


@pytest.mark.parametrize("cache_type", ["native", "pic", "uni"])
def test_pic_metadata_resolves_cache_without_schedule_batch_extension(cache_type):
    from nebula.integrations.sglang.cache.picache import PICache
    from nebula.integrations.sglang.execution.segment_forward import PICForwardBatch
    from nebula.integrations.sglang.cache.uni_cache import UniCache

    pic = PICache.__new__(PICache)
    pic.algorithm = get_algorithm("hypic")
    if cache_type == "uni":
        cache = UniCache.__new__(UniCache)
        cache.pic = pic
    else:
        cache = pic if cache_type == "pic" else SimpleNamespace()
    batch = SimpleNamespace(tree_cache=cache, reqs=[])
    forward = PICForwardBatch()
    forward.init_pic_metadata(batch)
    forward.init_pic_positions(batch, "cpu")
    assert forward.pic_algorithm is (None if cache_type == "native" else pic.algorithm)
    assert forward.pic_reqs == (None if cache_type == "native" else [])
