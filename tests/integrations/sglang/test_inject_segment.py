import torch
from nebula.integrations.sglang.cache.picache import PICache
from nebula.algorithms import get_algorithm


def _fake_picache():
    return PICache(None, None, None, page_size=1, disable=False, algorithm=get_algorithm("naive"))


def test_inject_new_then_dup():
    c = _fake_picache()
    h = b"\x01" * 16
    tok = torch.tensor([1, 2, 3], dtype=torch.int64)
    kv = torch.tensor([10, 11, 12], dtype=torch.int64)
    e1 = c.inject_received_segment(h, tok, kv, 5)
    assert e1.lock_ref == 1 and c._entries[h] is e1
    e2 = c.inject_received_segment(h, tok, kv, 7)   # dup hash
    assert e2 is e1 and e1.lock_ref == 2            # 不重插，引用+1
