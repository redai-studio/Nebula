"""Head-sharded selectors must match selection over all heads."""
from datetime import timedelta

import msgspec
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nebula.algorithms.a3 import A3Algorithm, A3Setting
from nebula.algorithms.cacheblend import CacheBlendAlgorithm, CacheBlendSetting
from nebula.algorithms.interface import TokenSelectionInput


def _check_tp_selection(rank, rendezvous, name):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2,
        timeout=timedelta(seconds=60),
    )

    def sum_scores(scores):
        scores = scores.clone()
        dist.all_reduce(scores)
        return scores

    try:
        if name == "cacheblend":
            algorithm = CacheBlendAlgorithm(CacheBlendSetting(recompute_ratio=0.34))
            fresh = torch.tensor([[4., 0.], [0., 4.], [3., 3.]]).unsqueeze(-1)
            states = [TokenSelectionInput(
                fresh_k_by_chunk=(fresh[:1], fresh[1:]),
                old_k_by_chunk=(torch.zeros_like(fresh[:1]), torch.zeros_like(fresh[1:])),
                query_q=torch.empty(0, 2, 1),
                hit_chunks=((2, 3), (7, 9)),
            )]
        else:
            algorithm = A3Algorithm(A3Setting(recompute_ratio=0.35))
            generator = torch.Generator().manual_seed(20261113)
            states = [TokenSelectionInput(
                fresh_k_by_chunk=(torch.randn(7, 2, 3, generator=generator),
                                  torch.randn(10, 2, 3, generator=generator)),
                old_k_by_chunk=(),
                query_q=torch.randn(5, 2, 3, generator=generator),
                hit_chunks=((2, 9), (12, 22)),
            ) for _ in range(12)]

        for state in states:
            expected = algorithm.select(state)
            if name == "cacheblend":
                assert expected.tolist() == [8]
            partition = msgspec.structs.replace(
                state,
                fresh_k_by_chunk=tuple(k[:, rank:rank + 1] for k in state.fresh_k_by_chunk),
                old_k_by_chunk=tuple(k[:, rank:rank + 1] for k in state.old_k_by_chunk),
                query_q=state.query_q[:, rank:rank + 1],
                reduce_head_scores=sum_scores,
                head_partition_count=2,
            )
            assert torch.equal(algorithm.select(partition), expected)

        # Empty candidate sets take the same no-collective path on both ranks.
        empty = TokenSelectionInput(
            fresh_k_by_chunk=(), old_k_by_chunk=(), query_q=torch.empty(0, 1, 3),
            hit_chunks=(), reduce_head_scores=sum_scores, head_partition_count=2,
        )
        assert algorithm.select(empty).numel() == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("name", ["a3", "cacheblend"])
def test_head_sharded_selection_matches_all_heads(tmp_path, name):
    mp.spawn(
        _check_tp_selection,
        args=((tmp_path / "rendezvous").as_uri(), name),
        nprocs=2,
        join=True,
    )
