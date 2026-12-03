import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from nebula.integrations.sglang.transfer import scatter_xfer as sx

from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
)

_FIELDS = {
    "pic_scatter_single_seg",
    "pic_scatter_meta",
    "pic_combine",
    "pic_load_meta",
}


def test_tokenized_req_has_scatter_fields():
    f = set(TokenizedGenerateReqInput.__struct_fields__)
    assert _FIELDS <= f


def test_generate_req_has_scatter_fields():
    f = {x.name for x in dataclasses.fields(GenerateReqInput)}
    assert _FIELDS <= f


@pytest.mark.parametrize("draft_entries", [0, 1])
@pytest.mark.parametrize("state", ["none", "other", "mamba", "mamba_empty_dim"])
def test_destination_buf_info_selects_registered_target_and_mamba(state, draft_entries):
    has_mamba = state.startswith("mamba")
    dims = [] if state == "mamba_empty_dim" else [np.int64(15)]
    kv_args = SimpleNamespace(
        gpu_id=np.int64(3), num_draft_entries=draft_entries,
        kv_data_ptrs=[np.int64(11), np.int64(21)] + [91] * draft_entries,
        kv_item_lens=[np.int64(12), np.int64(22)] + [92] * draft_entries,
        state_types=[] if state == "none" else [sx.StateType.SWA],
        state_data_ptrs=[] if state == "none" else [[81]],
        state_item_lens=[] if state == "none" else [[82]],
        state_dim_per_tensor=[] if state == "none" else [[83]],
    )
    if has_mamba:
        kv_args.state_types += [sx.StateType.MAMBA, sx.StateType.DSA_TAIL]
        kv_args.state_data_ptrs += [[np.int64(13)], [71]]
        kv_args.state_item_lens += [[np.int64(14)], [72]]
        kv_args.state_dim_per_tensor += [dims, [73]]
    info = sx._dst_buf_info(kv_args)
    assert info == {
        "dst_gpu_id": 3, "dst_kv_ptrs": [11, 21], "dst_kv_item_len": [12, 22],
        "dst_state_data_ptrs": [13] if has_mamba else [],
        "dst_state_item_lens": [14] if has_mamba else [],
        "dst_state_dim_per_tensor": ([15] if state == "mamba" else []) if has_mamba else None,
    }
    assert json.loads(json.dumps(info)) == info
