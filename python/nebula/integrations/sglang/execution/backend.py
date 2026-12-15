"""Dispatch PIC prefill from the SGLang worker."""
from __future__ import annotations

from importlib import import_module

from nebula.algorithms.interface import PICAlgorithm
from nebula.integrations.sglang.server_args import is_pic_enabled, resolve_algorithm as resolve_algorithm
from nebula.integrations.sglang.serving.segments import seg_is_cacheable


def try_run_prefill(algorithm: PICAlgorithm | None, model_runner, batch, forward_batch):
    """Prepare native segment rows or return a RedKnot profiling result."""
    if algorithm is None or batch is None or not is_pic_enabled(model_runner.server_args):
        return forward_batch,None
    mode = forward_batch.forward_mode
    if (not mode.is_extend() or mode.is_target_verify() or mode.is_draft_extend_v2()
            or not getattr(forward_batch, "pic_reqs", None)):
        return forward_batch,None
    if getattr(forward_batch,"return_logprob",False) and any(
        start < length for start,length in zip(forward_batch.extend_logprob_start_lens_cpu,
                                                forward_batch.extend_seq_lens_cpu)
    ):
        raise ValueError("PIC segment execution does not expose input logprobs for virtual rows")
    _restore_early_prefix(model_runner, batch, algorithm.settings)
    return _run_segment_prefill(algorithm,model_runner,batch,forward_batch)


def _run_segment_prefill(algorithm, model_runner, batch, forward_batch):
    kind = algorithm.settings.correction_kind
    if kind == "token":
        from nebula.integrations.sglang.execution.segment_plan import scores_independent_hits

        if any(scores_independent_hits(req, algorithm.settings) for req in batch.reqs):
            selector = import_module("nebula.integrations.sglang.execution.token_selection")
            return selector.prepare_token_selection(model_runner, batch, forward_batch, algorithm), None
    elif kind == "head" and algorithm.settings.profile:
        executor = import_module("nebula.integrations.sglang.execution.redknot_profile")
        if executor.should_run(batch, forward_batch):
            return forward_batch, executor.run_prefill(model_runner, batch, forward_batch, algorithm)

    backend = getattr(model_runner,"attn_backend",None)
    prefill = getattr(backend,"prefill_backend",backend)
    if (getattr(prefill, "use_mla", False) and not algorithm.settings.position_correction
            and not algorithm.settings.recompute_positions and _is_native_mla_suffix(batch, forward_batch)):
        return forward_batch,None
    if _is_restored_native_suffix(model_runner, batch, forward_batch, algorithm.settings):
        return forward_batch, None
    from nebula.integrations.sglang.execution.segment_forward import build_segment_forward, segment_batch_view

    plan = build_segment_forward(batch,forward_batch)
    return segment_batch_view(model_runner,forward_batch,plan),None


def _is_native_mla_suffix(batch, forward_batch):
    """Native MLA aligns queries to a contiguous suffix of each request."""
    from nebula.integrations.sglang.execution.segment_plan import cache_only_compile_spans

    prefixes = forward_batch.extend_prefix_lens_cpu
    fresh = forward_batch.extend_seq_lens_cpu
    if prefixes is None or fresh is None:
        return False
    for req, prefix, length, fresh_length in zip(
        batch.reqs, prefixes, forward_batch.seq_lens_cpu.tolist(), fresh, strict=True,
    ):
        if (req.pic_hit_seam_positions or prefix + fresh_length != length
                or cache_only_compile_spans(req)
                or any(span in req.pic_owned_hit_slots
                       for span in getattr(req, "_pic_loading_hit_spans", ()))):
            return False
        misses = set(req.pic_miss_segments)
        cursor = prefix
        for index, span in enumerate(req.pic_segments):
            start, end = span
            if span not in misses or start == end:
                continue
            if start != cursor or seg_is_cacheable(req, index):
                return False
            cursor = end
        if cursor != length:
            return False
    return True


def _mla_prefix_device_ready(pool, batch):
    if pool.layer_transfer_counter is None:
        return True
    from sglang.srt.runtime_context import get_parallel
    from nebula.integrations.sglang.cache.uni_cache import UniCache

    # Only the worker sees the current batch's consumer. Older asynchronous
    # radix and PIC loads share the same controller and retain their ACKs.
    cache = getattr(batch, "tree_cache", None)
    if (type(cache) is not UniCache or get_parallel().tp_size != 1
            or cache.radix.linker is not None or cache.radix.buffer_pipeline is not None):
        return False
    cc = cache.cache_controller
    return (cc is not None and cc is cache.pic._hicache_controller
            and cc.layer_done_counter is pool.layer_transfer_counter
            and batch.hicache_consumer_index == -1 and cc.layer_done_counter.consumer_index == -1
            and not cc.load_queue and not cc.ack_load_queue and not cache.radix.ongoing_load_back
            and not cache.pic._early_loads
            and all(getattr(req, "is_pic_combine", False)
                    and not req.host_hit_length and not getattr(req, "_pic_loading_hit_spans", ())
                    for req in batch.reqs))


def _restore_early_prefix(model_runner, batch, settings):
    """Restore owned prefix KV under this worker's HiCache consumer, then send."""
    callbacks = [(req, req.__dict__.pop("_pic_early_send", None)) for req in batch.reqs]
    if not any(callback for _, callback in callbacks):
        return
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
    from sglang.srt.runtime_context import get_parallel
    from nebula.integrations.sglang.attention.flashattention import _pic_cos_sin, _pic_rotate
    from nebula.integrations.sglang.attention.rotary import copy_rope_kv

    allocator = model_runner.token_to_kv_pool_allocator
    pool = allocator.get_kvcache()
    pool = getattr(pool, "full_kv_pool", pool)
    mla = type(pool) is MLATokenToKVPool
    mla_ready = (mla and _mla_prefix_device_ready(pool, batch)
                 and pool.kv_lora_rank == 512 and pool.qk_rope_head_dim == 64
                 and pool.store_dtype == pool.dtype in (torch.bfloat16, torch.float16)
                 and not getattr(pool, "requires_physical_write_loc", False)
                 and ((not settings.dummy_tokens and settings.dummy_content is None)
                      or (settings.correction_kind == "range" and settings.position_correction))
                 and all(not req.host_hit_length for req, _ in callbacks))
    if (get_parallel().pp_size != 1 or get_parallel().dcp_enabled
            or getattr(model_runner.req_to_token_pool, "mamba_allocator", None) is not None
            or settings.recompute_positions
            or not (mla_ready or type(pool) is MHATokenToKVPool
                    and pool.kv_cache_layout == "nhd" and not pool.is_quantized_kv_cache)):
        return
    decoder = getattr(getattr(model_runner.model, "model", None), "layers", ())
    # A captured model fixes its layer order. Reuse only the layout of a
    # shared rotary module and the same device pointer tables, never KV rows.
    graph = None
    if not mla and pool.layer_transfer_counter is None:
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner

        runner = getattr(model_runner, "prefill_cuda_graph_runner", None)
        if isinstance(runner, PrefillCudaGraphRunner):
            graph = runner
    layout = getattr(graph, "_pic_mha_layout", None)
    uniform = (layout is not None and layout[0] is decoder
               and layout[1]() is pool.k_data_ptrs and layout[2]() is pool.v_data_ptrs)
    if uniform:
        layers = layout[3]
    else:
        layers = [getattr(layer, "self_attn", None) for layer in decoder]
        if (len(layers) != pool.layer_num or any(layer is None or not hasattr(layer, "rotary_emb")
                or getattr(getattr(layer, "attn_mqa" if mla else "attn", None), "layer_id", None) != pool.start_layer + i
                for i, layer in enumerate(layers))):
            return
    if mla:
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.layers.rotary_embedding.rope_variant import DeepseekScalingRotaryEmbedding

        if any((type(layer.rotary_emb) is not RotaryEmbedding
                and not (type(layer.rotary_emb) is DeepseekScalingRotaryEmbedding
                         and abs(layer.rotary_emb.mscale - 1.0) < 1e-6))
               or not hasattr(layer.rotary_emb, "cos_sin_cache") or not hasattr(layer.rotary_emb, "is_neox_style")
               or getattr(layer, "q_lora_rank", True) is not None
               or getattr(layer, "use_dsa", True) or getattr(layer, "dcp_size", 0) != 1
               for layer in layers):
            return
    for req, callback in callbacks:
        if callback is None or req.pending_bootstrap:
            continue
        if mla and (settings.dummy_tokens or settings.dummy_content is not None) and (
                not req.pic_owned_hit_slots or req.pic_hit_seam_positions
                or req.pic_segment_workspace
                or any(public is not None or state is not None
                       for _, public, state in req.pic_miss_segment_slots.values())):
            continue  # Only restore an owned warm prefix; keep cold/mixed work on its original path.
        cached_end = (req.early_send_prefix_end if req.early_send_prefix_end is not None
                      else req.prefix_len - req.host_hit_length)
        if cached_end <= req.start_send_idx or cached_end % allocator.page_size:
            continue
        ready = getattr(req, "_pic_restored_prefix", None)
        begin = ready[1] if ready is not None and ready[0] is req.pic_owned_hit_slots else 0
        targets, sources, offsets, lengths = [], [], [], []
        for start, end, key in req.pic_hit_segments:
            private = req.pic_owned_hit_slots.get((start, end))
            lo, hi = max(start, begin) - start, min(end, cached_end) - start
            if private is not None and lo < hi:
                public = req.pic_segment_entries[key].full_kv_slots
                targets.append(private if not lo and hi == len(private) else private[lo:hi])
                sources.append(public if not lo and hi == len(public) else public[lo:hi])
                offsets.append(start)
                lengths.append(hi - lo)
        if targets:
            target = targets[0] if len(targets) == 1 else torch.cat(targets)
            source = sources[0] if len(sources) == 1 else torch.cat(sources)
            if mla:
                source, target = source.long(), target.long()
            if uniform and min(offsets) >= 0 and sum(lengths) == target.numel():
                # Expand known, nonnegative offsets before the H2D. One copy
                # replaces a device scan and a per-row rotation-sign mask.
                import numpy as np
                host = torch.empty(target.numel(), dtype=torch.int64, device="cpu", pin_memory=True)
                host.numpy()[:] = np.repeat(np.asarray(offsets, dtype=np.int64), lengths)
                delta = host.to(target.device, non_blocking=True)
            elif len(offsets) > 1:
                # Supplying the expanded size avoids a device-to-host length read.
                spans = torch.tensor([offsets, lengths], device="cpu", dtype=torch.int64,
                                     pin_memory=True).to(target.device, non_blocking=True)
                delta = torch.repeat_interleave(spans[0], spans[1], output_size=target.numel())
            else:
                delta = torch.full_like(target, offsets[0], dtype=torch.int64)
            rotary_cache = {}
            restored = False
            first = layers[0]
            if mla:
                buffers = [pool.get_key_buffer(layer.attn_mqa.layer_id) for layer in layers]
                raw = buffers[0]
                if (raw.shape[1:] != (1, 576) or raw.dtype != pool.dtype
                        or pool.data_ptrs.numel() != len(buffers)
                        or any(value.shape != raw.shape or value.stride() != raw.stride()
                               or value.dtype != raw.dtype or value.device != raw.device for value in buffers)
                        or any(layer.rotary_emb.cos_sin_cache is not first.rotary_emb.cos_sin_cache
                               or layer.rotary_emb.is_neox_style != first.rotary_emb.is_neox_style for layer in layers)):
                    continue
                # K_PE starts 512 elements after the raw MLA pointer; latent V starts at zero.
                key_ptrs = torch.tensor([value[..., 512:].data_ptr() for value in buffers],
                                        dtype=torch.uint64, device="cpu").to(raw.device, non_blocking=True)
                cos, sin = _pic_cos_sin(first.rotary_emb, delta, False, rotary_cache)
                restored = copy_rope_kv(raw[..., 512:], raw[..., :512], source, target, cos, sin,
                    first.rotary_emb.is_neox_style, layer_ptrs=(key_ptrs, pool.data_ptrs))
                if not restored:
                    continue  # The ordinary segment path still owns restoration and final transfer.
            # Native pointer tables are valid only for the same unquantized views.
            elif uniform or (pool.store_dtype == pool.dtype
                    and hasattr(pool, "k_data_ptrs") and hasattr(pool, "v_data_ptrs")
                    and pool.k_data_ptrs.numel() == pool.v_data_ptrs.numel() == len(layers)
                    and all(layer.rotary_emb.cos_sin_cache is first.rotary_emb.cos_sin_cache
                            and layer.rotary_emb.is_neox_style == first.rotary_emb.is_neox_style
                            for layer in layers)):
                buffers = [pool.get_kv_buffer(layer.attn.layer_id) for layer in (layers[:1] if uniform else layers)]
                k, v = buffers[0]
                if uniform or all(ki.shape == k.shape and vi.shape == v.shape
                       and ki.stride() == k.stride() and vi.stride() == v.stride()
                       and ki.dtype == k.dtype and vi.dtype == v.dtype
                       and ki.device == k.device and vi.device == v.device
                       for ki, vi in buffers):
                    if graph is not None and not uniform and all(
                            layer.rotary_emb is first.rotary_emb for layer in layers):
                        from weakref import ref
                        graph._pic_mha_layout = (decoder, ref(pool.k_data_ptrs), ref(pool.v_data_ptrs), layers)
                    if uniform and min(offsets) >= 0:
                        cos, sin = first.rotary_emb.cos_sin_cache.index_select(0, delta).chunk(2, dim=-1)
                    else:
                        cos, sin = _pic_cos_sin(first.rotary_emb, delta, False, rotary_cache)
                    restored = copy_rope_kv(k, v, source, target, cos, sin,
                        first.rotary_emb.is_neox_style,
                        layer_ptrs=(pool.k_data_ptrs, pool.v_data_ptrs))
            if not restored:
                source, target = source.long(), target.long()
                for layer in layers:
                    k, v = pool.get_kv_buffer(layer.attn.layer_id)  # Keep the native per-layer load fence.
                    cos, sin = _pic_cos_sin(layer.rotary_emb, delta, False, rotary_cache)
                    if not copy_rope_kv(k, v, source, target, cos, sin, layer.rotary_emb.is_neox_style):
                        pool.set_kv_buffer(layer.attn, target,
                            _pic_rotate(k[source], layer.rotary_emb, delta, rotary_cache=rotary_cache), v[source])
        req._pic_restored_prefix = (req.pic_owned_hit_slots, max(begin, cached_end))
        # Native index D2H is on this same stream, fencing the copies before NIXL enqueue.
        callback(req)


def _is_restored_native_suffix(model_runner, batch, forward_batch, settings):
    """Native attention is equivalent only after every owned prefix row is restored."""
    selector = settings.correction_kind == "token"
    if (settings.correction_kind not in (None, "range", "token")
            or not settings.position_correction or settings.recompute_positions
            or getattr(forward_batch, "pic_token_selection", None) is not None
            or getattr(forward_batch, "return_logprob", False)
            or getattr(forward_batch, "pic_segment_forward", None) is not None):
        return False
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
    from sglang.srt.runtime_context import get_parallel
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
    from nebula.integrations.sglang.attention.flashattention import FlashAttentionPICBackend

    backend = getattr(model_runner, "attn_backend", None)
    prefill = getattr(backend, "prefill_backend", backend)
    if (type(prefill) is not FlashAttentionPICBackend
            or getattr(prefill, "use_sliding_window_kv_pool", False)
            or getattr(model_runner.req_to_token_pool, "mamba_allocator", None) is not None
            or get_parallel().pp_size != 1 or get_parallel().dcp_enabled):
        return False
    pool = model_runner.token_to_kv_pool_allocator.get_kvcache()
    mha = (not prefill.use_mla and type(pool) is MHATokenToKVPool
           and pool.kv_cache_layout == "nhd" and not pool.is_quantized_kv_cache)
    mla = (prefill.use_mla and type(pool) is MLATokenToKVPool
           and _mla_prefix_device_ready(pool, batch) and pool.kv_lora_rank == 512
           and pool.qk_rope_head_dim == 64 and pool.store_dtype == pool.dtype in (torch.bfloat16, torch.float16)
           and not settings.dummy_tokens and settings.dummy_content is None
           and not any(req.host_hit_length for req in batch.reqs))
    if (not (mha or mla) or (selector and not mha) or not _is_native_mla_suffix(batch, forward_batch)):
        return False
    for req, prefix in zip(batch.reqs, forward_batch.extend_prefix_lens_cpu, strict=True):
        owned = req.pic_owned_hit_slots
        if mla and not owned:
            return False  # First MLA scope requires restoration-certified PIC ownership.
        ready = getattr(req, "_pic_restored_prefix", None)
        if owned:
            if selector:
                return False  # Only borrowed radix prefixes are native for a content selector.
            if (ready is None or ready[0] is not owned or ready[1] < prefix
                    or any(start < 0 or end > prefix for start, end in owned)):
                return False
        elif any(key != RADIX_PREFIX_SEG0_HASH for _, _, key in (req.pic_hit_segments or ())):
            return False  # Other range/RoPE hits require owned restoration slots.
        if (req.pic_segment_workspace or any(public is not None or state is not None
                for _, public, state in req.pic_miss_segment_slots.values())):
            return False
    return True
