import os
from collections import namedtuple

import torch

from sglang.kernels.ops.attention.linear.seg_la import SegLaMeta, seg_la_fwd
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from nebula.integrations.sglang.execution.segment_forward import linear_compute_rows, linear_segment_slots

RopeArgs = namedtuple("RopeArgs", ["needs_rope", "cos_sin_cache", "is_neox", "rotary_dim"])
_PicPlan = namedtuple("_PicPlan", ["orders", "row_count", "published", "groups", "compose_indices"])


def rotate_lightning_state(state, delta, rope):
    """Move SegLA state along its key axis between canonical and request positions."""
    if not rope.needs_rope:
        return state
    cos_sin_cache, is_neox_style, rotary_dim = rope.cos_sin_cache, rope.is_neox, rope.rotary_dim
    if (
        delta == 0
        or cos_sin_cache is None
        or rotary_dim <= 0
        or state.shape[-2] < rotary_dim
    ):
        return state

    abs_delta = abs(int(delta))
    if abs_delta >= cos_sin_cache.shape[0]:
        raise ValueError(
            f"PIC state rotation delta {delta} exceeds RoPE cache length "
            f"{cos_sin_cache.shape[0]}"
        )

    cos_sin = cos_sin_cache[abs_delta].to(device=state.device, dtype=torch.float32)
    cos, sin = cos_sin.chunk(2, dim=-1)
    if delta < 0:
        sin = -sin

    state_f = state.to(torch.float32)
    rot_part = state_f[..., :rotary_dim, :]
    pass_part = state_f[..., rotary_dim:, :]
    cos = cos.view(1, -1, 1)
    sin = sin.view(1, -1, 1)
    if is_neox_style:
        half = rotary_dim // 2
        x1 = rot_part[..., :half, :]
        x2 = rot_part[..., half:rotary_dim, :]
        rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-2)
    else:
        x1 = rot_part[..., ::2, :]
        x2 = rot_part[..., 1::2, :]
        rotated = torch.stack(
            (x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-2
        ).flatten(-3, -2)
    if pass_part.numel() == 0:
        return rotated
    return torch.cat([rotated, pass_part], dim=-2)


def compose_lightning_segments(
    steps, policy, state, initial_states, load_state, decay_for_length,
    *, compose_cached_hits=None, observe=None,
):
    """Seed, load and compose Lightning segments in request order."""
    transition = policy.settings.needs_transition_state
    skip_hits_until = 0
    for step_idx, step in enumerate(steps):
        if step_idx < skip_hits_until:
            continue
        if compose_cached_hits is not None:
            composed = compose_cached_hits(state, steps, step_idx)
            if composed is not None:
                state, skip_hits_until = composed
                continue
        row = step.get("forward_row")
        if row is not None and step.get("seed_output", True):
            initial_states[row].copy_(state)
        contribution = load_state(step)
        contextual = step.get("contextual", False)
        decay = decay_for_length(step["length"]) if transition or contextual else None
        state = policy.compose_decayed_state(state, contribution, decay, contextual=contextual)
        if observe is not None:
            observe(step, state)
    return state


def init_lightning_backend(backend):
    # Ling/Bailing applies RoPE to keys before the linear-attn op, so the
    # recurrent state carries position phase. HYPIC transition composition
    # needs K-dim rerotation even without full-attention KV correction;
    # Naive addition receives no rotation metadata from the hybrid adapter.
    backend.pic_state_needs_rope_rerotate = True

    # SegLA has no conv state (conv_kernel=1), but the shared
    # _init_track_conv_indices path (used in extra_buffer mode for prefix
    # tracking) reads conv_states_shape[-1]. Setting it to (0, 0) makes
    # the conv_state_len fall back to 0, which is the correct semantics
    # for a no-conv linear-attn op.
    backend.conv_states_shape = (0, 0)
    backend._pic_decay_cache = {}


def _compose_steps(indices, accum, steps, mode, rope, source, decay_for_length, initial_states=None):
    # shortcut: extend other Ring layouts only with bitwise GPU goldens.
    cache = rope.cos_sin_cache
    compose_cached_states = mode.compose_cached_states
    if not (
        compose_cached_states is not None
        and 2 <= len(steps) <= 8
        and accum.is_cuda and accum.dtype == torch.float32
        and accum.is_contiguous() and accum.shape[0] in (8, 16)
        and accum.shape[1:] == (128, 128)
        and rope.needs_rope and rope.is_neox and rope.rotary_dim == 64
        and cache is not None and cache.ndim == 2 and cache.shape[1] == 64
        and cache.device == accum.device
        and cache.dtype in (torch.float32, torch.bfloat16)
    ):
        return None
    if initial_states is not None and not (
        initial_states.is_contiguous() and initial_states.dtype == torch.float32
        and initial_states.device == accum.device and initial_states.ndim == 4
        and initial_states.shape[1:] == accum.shape
    ):
        return None
    states, starts, seeds = [], [], []
    for step in steps:
        state, start = source(step)
        states.append(state)
        starts.append(int(start))
        row = step.get("forward_row")
        seeds.append(int(row) if row is not None and step.get("seed_output", True) else -1)
    if initial_states is not None and any(row < -1 or row >= len(initial_states) for row in seeds):
        return None
    if max(map(abs, starts)) >= cache.shape[0] or any(
        state.shape != accum.shape or not state.is_contiguous()
        or state.device != accum.device
        or state.dtype not in (torch.float32, torch.bfloat16)
        for state in states
    ):
        return None
    decays = tuple(decay_for_length(step["length"]) for step in steps)
    if any(
        decay.shape != (accum.shape[0], 1, 1) or not decay.is_contiguous()
        or decay.dtype != torch.float32 or decay.device != accum.device
        for decay in decays
    ):
        return None
    # Reuse indices across layers without specializing a kernel per prompt.
    key = (tuple(starts), tuple(seeds) if initial_states is not None else ())
    cached = indices.get(key)
    if cached is None:
        cached = (torch.tensor(starts, dtype=torch.int32, device=accum.device),
                  torch.tensor(seeds, dtype=torch.int32, device=accum.device)
                  if initial_states is not None else None)
        indices[key] = cached
    return compose_cached_states(
        accum, tuple(states), cached[0], decays, cache,
        initial_states=initial_states, seed_rows=cached[1],
    )


class LightningPICMixin:

    def init_pic_metadata(self, forward_batch: ForwardBatch):
        segments = getattr(forward_batch, "pic_segment_forward", None)
        if segments is None:
            raise ValueError("Lightning PIC prefill requires a SegmentForward plan")

        orders = [[] for _ in range(forward_batch.batch_size)]
        local_orders, compiled, linked = [], {}, {}
        ends, published = [0], []
        algorithm = forward_batch.pic_algorithm
        for work in segments.works:
            request, span = work.request, work.span
            dummy = work.real_row_start - work.row_start
            ranges = linear_compute_rows(work, algorithm)
            seam = len(ranges) - bool(dummy) == 2
            local = []
            for begin, end in ranges:
                row = len(ends) - 1
                ends.append(end)
                step = dict(kind="miss", length=end - begin, forward_row=row)
                if work.kind != "compile":
                    step["contextual"] = not work.local
                    linked[(request, span)] = step
                    continue
                local.append(step)
                if begin < work.real_row_start:
                    continue
                slot = forward_batch.pic_reqs[request].pic_miss_segment_slots[span][2]
                publish = end == work.row_end and slot is not None
                if publish:
                    published.append((row, slot, dummy))
                if publish and seam:
                    replay = dict(kind="hit", length=end - begin, slot=slot, rotation=span[0])
                else:
                    replay = dict(step, seed_output=False, rotation=span[0] - dummy)
                    if publish and dummy:
                        # Match warm replay's rounding through the persisted state.
                        replay.update(slot=slot, rotation=span[0])
                if not getattr(work, "cache_only", False):
                    compiled.setdefault((request, span), []).append(replay)
            if local:
                local_orders.append(local)

        for request, order in enumerate(orders):
            for start, end, slot in linear_segment_slots(forward_batch.pic_reqs[request]):
                seam = linked.get((request, (start, end)))
                if seam is not None:
                    order.append(seam)
                if slot is None:
                    cold = compiled.get((request, (start, end)), [])
                    order.extend(cold[1:] if seam is not None else cold)
                else:
                    prefix = seam["length"] if seam is not None else 0
                    order.append(dict(kind="hit", length=end - start - prefix, slot=slot, rotation=start))
        orders.extend(local_orders)
        assert ends[-1] == segments.input_ids.numel()

        row_count = len(ends) - 1
        groups = []
        if not row_count:
            self._pic_plan = _PicPlan(orders, row_count, published, groups, {})
            return
        max_rows = max(1, int(os.environ.get("PIC_LIGHTNING_BATCH_MISS_MAX_SEGMENTS", "64")))
        device = segments.input_ids.device
        group_size = min(row_count, max_rows)
        slots = torch.arange(group_size, dtype=torch.int32, device=device)
        scales = torch.ones(group_size, dtype=torch.int8, device=device)
        for start in range(0, row_count, max_rows):
            stop = min(start + max_rows, row_count)
            rows = slice(start, stop)
            base = ends[start]
            tokens = slice(base, ends[stop])
            offsets = torch.tensor([end - base for end in ends[start:stop + 1]],
                                   dtype=torch.int32, device=device)
            size = stop - start
            groups.append((rows, tokens, SegLaMeta(
                batch_size=size, q_offsets=offsets, q_lengths=offsets.diff(),
                s_offsets=slots[:size], s_scales=scales[:size], max_q_length=None,
            )))
        self._pic_plan = _PicPlan(orders, row_count, published, groups, {})

    def forward_extend_hypic(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_extend_composed(q, k, v, layer, forward_batch, **kwargs)

    def forward_extend_naive(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_extend_composed(q, k, v, layer, forward_batch, **kwargs)

    def _forward_extend_composed(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        layer: RadixAttention, forward_batch: ForwardBatch, **kwargs,
    ):
        if self.linear_backend != "seg_la":
            raise NotImplementedError(f"Lightning PIC requires seg_la, got {self.linear_backend!r}")
        if self.kv_cache_dtype_str != "auto" and layer.k_scale is not None:
            q = q.to(self.kv_cache_dtype)

        ssm_states = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id).temporal
        req_cache_indices = self.forward_metadata.mamba_cache_indices
        state_shape = ssm_states.shape[1:]
        out = q.new_empty(q.shape[0], layer.tp_q_head_num, layer.v_head_dim)
        policy = forward_batch.pic_algorithm
        prefix_correction = policy.settings.needs_prefix_correction
        cache = kwargs.get("pic_rope_cos_sin_cache")
        rotary_dim = int(kwargs.get("pic_rope_rotary_dim") or 0)
        rope = RopeArgs(
            getattr(self, "pic_state_needs_rope_rerotate", False) and cache is not None and rotary_dim > 0,
            cache, kwargs.get("pic_rope_is_neox", True), rotary_dim,
        )
        orders, row_count, published, groups, compose_indices = self._pic_plan
        slope = self.tp_slope[layer.layer_id]
        decay_cache = self._pic_decay_cache.setdefault(layer.layer_id, {})

        from nebula.integrations.sglang.diagnostics import layer_dump as _diag_dump

        diag_on = _diag_dump.gdn_enabled(layer.layer_id)
        if diag_on:
            _diag_dump.dump_qkvgb(layer.layer_id, "pic", q, k, v, None, None)

        def decay_for_length(length):
            if length not in decay_cache:
                decay_cache[length] = torch.exp(-slope.float() * float(length))
            return decay_cache[length]

        def run_group(tokens, states, meta):
            return seg_la_fwd(
                q=q[tokens], k=k[tokens], v=v[tokens], s=states,
                decay_scales=slope, meta=meta, decouple=True,
            )

        # Compute fresh states, then publish the canonical states before replay.
        initial = (
            torch.empty((row_count, *state_shape), dtype=torch.float32, device=ssm_states.device)
            if row_count else None
        )
        fresh = []
        for _, tokens, meta in groups:
            states = torch.zeros(
                (meta.batch_size, *state_shape), device=ssm_states.device,
                dtype=torch.float32 if prefix_correction else ssm_states.dtype,
            )
            run_group(tokens, states, meta)
            fresh.extend(state.float() for state in states.unbind())
        for row, slot, dummy in published:
            ssm_states[slot] = rotate_lightning_state(fresh[row], -dummy, rope).to(ssm_states.dtype)

        def source(step):
            slot = step.get("slot")
            state = fresh[step["forward_row"]] if slot is None else ssm_states[slot]
            return state, step.get("rotation", 0)

        def load_state(step):
            state, start = source(step)
            return rotate_lightning_state(state.float(), start, rope)

        def compose_cached_hits(accum, steps, index):
            end = min(index + 8, len(steps))
            if not prefix_correction:
                if steps[index]["kind"] != "hit" or "forward_row" in steps[index]:
                    return None
                end = index
                while (end < len(steps) and end - index < 8
                       and steps[end]["kind"] == "hit" and "forward_row" not in steps[end]):
                    end += 1
            composed = _compose_steps(
                compose_indices, accum, steps[index:end], policy, rope, source, decay_for_length,
                initial if prefix_correction else None,
            )
            return (composed, end) if composed is not None else None

        def observe_step(step, accum):
            segment = step.get("slot", -1) if step["kind"] == "hit" else step["forward_row"]
            _diag_dump.dump_compose_intermediate(
                layer.layer_id, f'base_h_after_{step["kind"]}', segment, accum.flatten()[:128],
            )

        for request, steps in enumerate(orders):
            accum = torch.zeros(state_shape, dtype=torch.float32, device=ssm_states.device)
            accum = compose_lightning_segments(
                steps, policy, accum, initial, load_state, decay_for_length,
                compose_cached_hits=compose_cached_hits if not diag_on else None,
                observe=observe_step if diag_on else None,
            )
            if request < req_cache_indices.shape[0]:
                dst = req_cache_indices[request]
                if int(dst.item()) >= 0:
                    ssm_states[dst] = accum.to(ssm_states.dtype)
            if diag_on:
                _diag_dump.dump_ssm_state(layer.layer_id, "pic_ssm_final", accum)

        for rows, tokens, meta in groups:
            out[tokens].copy_(run_group(tokens, initial[rows].contiguous(), meta))

        if not policy.settings.needs_transition_state:
            for request, steps in enumerate(orders[:forward_batch.batch_size]):
                if steps and steps[-1].get("contextual") and steps[-1].get("seed_output", True):
                    ssm_states[req_cache_indices[request]] = initial[steps[-1]["forward_row"]].to(ssm_states.dtype)

        if diag_on:
            _diag_dump.dump_o(layer.layer_id, "pic", out)
        return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)
