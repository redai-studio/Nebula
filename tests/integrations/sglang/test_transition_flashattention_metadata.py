from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting


def test_transition_does_not_require_rope_metadata():
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.is_prefill_aware_swa = False
    backend.kv_index_translator = SimpleNamespace(is_translating=False)
    backend.attn_cp_size = 1
    backend.page_size = 1
    backend.use_sliding_window_kv_pool = False
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.zeros((1, 4), dtype=torch.int32)
    )
    batch = SimpleNamespace(
        seq_lens=torch.tensor([4]),
        seq_lens_cpu=torch.tensor([4]),
        batch_size=1,
        forward_mode=ForwardMode.MIXED,
        global_num_tokens_cpu=None,
        req_pool_indices=torch.tensor([0]),
        extend_prefix_lens_cpu=[0],
        extend_seq_lens_cpu=[4],
        encoder_lens=None,
        pic_algorithm=HYPICAlgorithm(HYPICSetting(position_correction=False, recompute_tokens=0)),
    )

    backend.init_forward_metadata(batch)

    assert backend.forward_metadata.max_seq_len_k == 4
