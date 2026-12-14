"""PIC IPC extensions preserving native dataclass and Struct field order."""

from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from typing import List, Optional, Union

import msgspec


MAX_PEER_GUARDS = 128
PEER_GUARD_BYTES = 256


class _PicRequestFields:
    # PIC: populated by TokenizerManager when a PIC algorithm is enabled.
    # List of (start, end) offsets into input_ids, segment boundaries derived
    # from application <pic> markup. None when PIC is disabled.
    pic_segments: list[tuple[int, int]] | None = None
    # Tag-defined local/PIC flags, aligned to ranges; global spans are false.
    pic_segment_cacheable: list[bool] | None = None
    pic_segment_roles: list[str] | None = None

    # PIC distributed-scatter: scatter/combine request routing fields.
    # pic_scatter_meta carries scatter_room/seg_index/seg_token_hash/is_local and
    # combine_instance_id. pic_combine lists every live local/remote scatter leg;
    # remote legs additionally carry worker_instance_id. Addressing is by Dynamo
    # instance_id, never an HTTP URL.
    pic_scatter_single_seg: bool = False
    pic_scatter_meta: dict | None = None
    pic_combine: list | None = None
    pic_load_meta: dict | None = None


def pic_request_fields(cls):
    """Append fields before @dataclass runs, preserving constructor/field order."""
    cls.__annotations__.update(_PicRequestFields.__annotations__)
    for name in _PicRequestFields.__annotations__:
        setattr(cls, name, getattr(_PicRequestFields, name))
    return cls


@dataclass
class PicScatterHandleFields:
    room: int
    seg_index: int
    dst_kv_ptrs: List[int] = field(default_factory=list)
    dst_kv_item_len: List[int] = field(default_factory=list)
    dst_state_data_ptrs: List[int] = field(default_factory=list)
    dst_state_item_lens: List[int] = field(default_factory=list)
    dst_state_dim_per_tensor: Optional[List[int]] = None
    dst_kv_indices: List[int] = field(default_factory=list)
    dst_state_indices: List[int] = field(default_factory=list)
    agent_meta_b64: str = ""
    notif_kv: str = ""
    notif_mamba: str = ""
    combine_instance_id: Optional[int] = None
    skip_transfer: bool = False
    terminal_error: Optional[str] = None
    segment_cache_key: Optional[str] = None
    # attn-TP rank of the combine-home scheduler that allocated this dst shard.
    # The holder writes each shard to the matching home rank (equal-TP i↔i), so
    # holder rank-i keeps only handles whose home_tp_rank == its own attn_tp_rank.
    home_tp_rank: Optional[int] = None
    # NIXL registration device ordinal on the destination process.
    dst_gpu_id: int = 0
    # Private bootstrap only. These read-only ranges lie outside logical KV.
    probe_guards: List[int] = field(default_factory=list)
    pd_bootstrap_addrs: List[str] = field(default_factory=list)


@dataclass
class PicScatterHandleResultFields:
    ok: bool
    error: str = ""


def pic_request_values(obj):
    if isinstance(obj, dict):
        return {name: obj[name] for name in _PicRequestFields.__annotations__ if name in obj}
    return {name: getattr(obj, name, getattr(_PicRequestFields, name))
            for name in _PicRequestFields.__annotations__}


def pic_struct_fields(namespace, field_type=_PicRequestFields):
    """Declare PIC fields before a native msgspec.Struct metaclass seals the schema."""
    namespace.setdefault("__annotations__", {}).update(field_type.__annotations__)
    if is_dataclass(field_type):
        for item in fields(field_type):
            if item.default_factory is not MISSING:
                namespace[item.name] = msgspec.field(default_factory=item.default_factory)
            elif item.default is not MISSING:
                namespace[item.name] = item.default
    else:
        for name in field_type.__annotations__:
            namespace[name] = getattr(field_type, name)
        # Internal handoff only. Never accept this flag from GenerateReqInput.
        namespace["__annotations__"]["pic_retire_only"] = bool
        namespace["pic_retire_only"] = False


# PIC C2 sender-escape: the Scheduler subprocess emits this over send_to_tokenizer
# (replacing the old worker HTTP POST); the main-process TokenizerManager surfaces
# it to a registered Dynamo callback. msgspec.Struct per no-dataclasses rule.
class PicScatterEnvelopeOut(msgspec.Struct, tag=True, array_like=True):
    target_instance_id: int
    handles: List[dict]


# PIC C3: PICache residency delta, emitted onto the same _pic_out_queue as
# PicScatterEnvelopeOut. "store" when a scatter segment (keyed by its router-
# directory seg_token_hash) becomes resident, "remove" when it is evicted. The
# main-process callback republishes it on the pic-residency bus. msgspec.Struct
# per no-dataclasses rule.
class PicResidencyDeltaOut(msgspec.Struct, tag=True, array_like=True):
    seg_token_hash: int
    # pc_checkpoint_store carries a historical home-scoped PC identity; it must
    # bypass PIC directory updates and net store/remove coalescing.
    op: str  # "store" | "remove" | "pc_checkpoint_store"
    # True when the resident copy is a transfer-injected replica (owner lives on
    # another worker). Carried to the router directory so it can expose per-holder
    # replica-ness for future replica-aware policy. Routing treats all holders
    # equally today.
    is_replica: bool = False
    # Residency tier of this holder's copy: "device" or "host". A store with the
    # latest tier lets the router directory track device- vs host-residency per
    # holder (spec §3.2); router apply(Store) idempotently updates the tier.
    # Defaulted (msgspec) so pre-tier engines that omit it decode as "device"
    # (host tier off -> everything is device-resident, byte-identical to pre-P2).
    tier: str = "device"


class PicLoadEventOut(msgspec.Struct, tag=True, array_like=True):
    pic_load_meta: dict
    # Completed dispatch-only scatter: rid, prompt, completion, cache count/detail.
    retired: tuple[str, int, int, int, dict | None] | None = None


class PicControlBatchOut(msgspec.Struct, tag=True, array_like=True):
    items: List[Union[PicScatterEnvelopeOut, PicResidencyDeltaOut, PicLoadEventOut]]
