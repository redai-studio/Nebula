import torch
import pytest
from nebula.integrations.sglang.cache.picache import PICache
from nebula.algorithms import get_algorithm

class FakeAllocator:
    page_size = 1
    def available_size(self): return 1024
    def alloc(self, n): return torch.arange(n, dtype=torch.int64)
    def free(self, idx): pass

class FakeReqPool:
    def __init__(self):
        self.mamba_allocator = FakeMambaPool()

class FakeMambaPool:
    def available_size(self): return 64
    def alloc_one(self): return 0
    def free(self, idx): pass

def test_picache_init_smoke():
    pc = PICache(
        req_to_token_pool=FakeReqPool(),
        token_to_kv_pool_allocator=FakeAllocator(),
        mamba_pool=FakeMambaPool(),
        page_size=1,
        disable=False,
        algorithm=get_algorithm("naive"),
    )
    assert pc.supports_mamba() is True
    assert pc.supports_prefix_sharing() is True
    assert pc.page_size == 1
    assert pc.disable is False
    assert pc.evictable_size() == 0

def test_picache_requires_explicit_algorithm():
    with pytest.raises(TypeError, match="algorithm"):
        PICache(FakeReqPool(), FakeAllocator(), FakeMambaPool(), page_size=1, disable=False)


def test_recurrent_cache_key_uses_algorithm_cold_prefix():
    from types import SimpleNamespace

    from nebula.algorithms.hypic import HYPICAlgorithm
    from nebula.integrations.sglang.cache.prefix_keys import segment_cache_key

    class VariableSeam(HYPICAlgorithm):
        def cold_recompute_prefix_tokens(self, segment_length):
            return segment_length // 2

    req = SimpleNamespace(
        origin_input_ids=[1, 2, 3], pic_segments=[(0, 3)],
        pic_segment_roles=["chunk"], pic_segment_cacheable=[True],
    )
    cache = PICache(FakeReqPool(), FakeAllocator(), FakeMambaPool(), page_size=1,
                    disable=False, algorithm=HYPICAlgorithm())
    span = (0, 3)
    assert cache.segment_key(req, span) == segment_cache_key(
        req, span, recurrent_prefix=8, recurrent_transition=True,
    )
    cache.algorithm = VariableSeam()
    assert cache.segment_key(req, span) == segment_cache_key(
        req, span, recurrent_prefix=1, recurrent_transition=True,
    )


def test_picache_has_no_preset_constructor_option():
    with pytest.raises(TypeError, match="pic_mode"):
        PICache(FakeReqPool(), FakeAllocator(), FakeMambaPool(),
                page_size=1, disable=False, pic_mode="transition")


@pytest.mark.parametrize(
    ("directory_mode", "emits_residency"),
    [("events", True), ("optimistic", False), ("hybrid", True)],
)
def test_pic_directory_mode_gates_only_residency_emission(
    monkeypatch, directory_mode, emits_residency
):
    monkeypatch.setenv("PIC_DIRECTORY_MODE", directory_mode)
    pc = PICache(
        req_to_token_pool=FakeReqPool(),
        token_to_kv_pool_allocator=FakeAllocator(),
        mamba_pool=FakeMambaPool(),
        page_size=1,
        disable=False,
        algorithm=get_algorithm("naive"),
    )
    # Initialization resolves the mode once; later environment changes cannot
    # alter a live worker's behavior.
    monkeypatch.setenv("PIC_DIRECTORY_MODE", "optimistic" if emits_residency else "events")

    pc._emit_residency(1234, "store", tier="host")
    assert (1234 in pc._pic_residency_deltas) is emits_residency

    # The mode gate is scoped to residency production. Ordinary PIC accounting
    # remains live in optimistic-only mode.
    pc.add_inflight(4, 1)
    assert pc.full_protected_size() == 4
    assert pc.mamba_protected_size() == 1


def test_picache_rejects_invalid_directory_mode_at_initialization(monkeypatch):
    monkeypatch.setenv("PIC_DIRECTORY_MODE", "bogus")
    with pytest.raises(ValueError, match="PIC_DIRECTORY_MODE"):
        PICache(
            req_to_token_pool=FakeReqPool(),
            token_to_kv_pool_allocator=FakeAllocator(),
            mamba_pool=FakeMambaPool(),
            page_size=1,
            disable=False,
            algorithm=get_algorithm("naive"),
        )
