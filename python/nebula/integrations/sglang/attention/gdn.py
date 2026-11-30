import torch

from sglang.kernels.ops.attention.fla.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from nebula.integrations.sglang.diagnostics import layer_dump as _diag_dump
from nebula.integrations.sglang.attention.conv_tails import capture_conv_tails, gather_conv_history
from nebula.integrations.sglang.execution.segment_forward import linear_compute_rows, linear_segment_slots
from sglang.srt.utils import is_cpu, is_npu

if not is_cpu():
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import fused_qkv_split_gdn_prefill
    from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h as _fla_fwd_h
    from sglang.kernels.ops.attention.fla.fused_recurrent import fused_recurrent_gated_delta_rule as _fla_recurrent
    from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra as _fla_fwd_intra
    from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o as _fla_fwd_o
    from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum as _fla_cumsum
    from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd as _fla_l2norm, gdn_prefill_qkv_prepare_fwd as _fla_prepare
    from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices, prepare_chunk_offsets

if is_npu():
    from sgl_kernel_npu.fla.fused_gdn_gating import fused_gdn_gating_npu as fused_gdn_gating
    from sgl_kernel_npu.mamba.causal_conv1d import causal_conv1d_fn_npu as causal_conv1d_fn
elif is_cpu():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu as causal_conv1d_fn

    fused_gdn_gating = torch.ops.sgl_kernel.fused_gdn_gating_cpu


def _short_global_plan(batch, orders):
    """A zero-seeded system, immutable cached documents, then terminal query."""
    settings = batch.pic_algorithm.settings
    works = batch.pic_segment_forward.works
    if (batch.batch_size != 1 or len(batch.pic_reqs) != 1 or len(works) != 2
            or settings.compose != "transition" or settings.position_correction
            or settings.recompute_positions or settings.has_recompute_budget
            or settings.dummy_tokens or settings.dummy_content is not None):
        return None
    req = batch.pic_reqs[0]
    system, query = works
    if (req.uni_used_radix or req.pic_hit_seam_positions or not req.pic_hit_segments
            or system.role != "system" or query.role != "query"
            or system.span[0] != 0 or query.span[1] != len(req.origin_input_ids)
            or system.row_start != 0 or query.row_start != system.row_end
            or query.row_end != batch.pic_segment_forward.input_ids.numel()
            or set(req.pic_miss_segments) != {system.span, query.span}):
        return None
    for work in works:
        if (work.request != 0 or work.kind != "link" or work.local or work.cache_only
                or work.row_start != work.real_row_start
                or not 1 <= work.row_end - work.row_start <= 64
                or work.real_positions != tuple(range(*work.span))):
            return None
        _, public, state = req.pic_miss_segment_slots[work.span]
        if public is not None or state is not None:
            return None
    if (len(orders) != 1 or len(orders[0]) != len(req.pic_hit_segments) + 2
            or orders[0][0] != (1, 0, 0) or orders[0][-1] != (1, 1, 1)
            or any(source != 0 or type(row) is not int or row < 0 or seed is not None
                   for source, row, seed in orders[0][1:-1])):
        return None
    return system.row_end, [orders[0][1:-1]]


def _direct_cold_targets(batch):
    """Use only the still-unpublished public slots allocated for these misses."""
    targets = []
    for work in batch.pic_segment_forward.works:
        req = batch.pic_reqs[work.request]
        if work.span in req.pic_settled_miss_segments:
            return None
        _, public, slot = req.pic_miss_segment_slots[work.span]
        if public is None or type(slot) is not int or slot < 0:
            return None
        targets.append(slot)
    return tuple(targets) if len(set(targets)) == len(targets) else None


def _reuse_workspace(buffer, shape, dtype, device):
    if (buffer is None or buffer.shape != shape
            or buffer.dtype != dtype or buffer.device != device):
        return torch.empty(shape, dtype=dtype, device=device)
    return buffer


def _convolve_pic_qkv(backend, mamba, layer, batch, mixed_qkv, conv_fn, *, layout, activation):
    pool = mamba.conv[0]
    tails = mamba.conv_tails[0] if mamba.conv_tails else None
    if batch.pic_algorithm.settings.needs_conv_tails:
        assert tails is not None, "PIC segment execution requires convolution-tail storage"
    lengths = backend._pic_phys_seg_lengths
    cu_seqlens = backend._pic_phys_seg_cu_seqlens
    kda = layout == "kda"
    isolated = layout == "gdn" and mixed_qkv.is_cuda and getattr(backend, "_pic_isolated_compile", False)
    if not isolated:
        capture_conv_tails(
            mixed_qkv=mixed_qkv,
            src_rows=backend._pic_tail_rows,
            valid=backend._pic_tail_valid,
            persist_dst_slot=backend._pic_compute_persist_dst,
            conv_tails_layer=tails,
            layout=layout,
        )
    shape = pool.shape[1:][::-1] if kda else pool.shape[1:]
    history = None
    if batch.pic_algorithm.settings.needs_conv_tails and not isolated:
        prefix = backend._pic_radix_prefix_slots
        if prefix.numel():
            tails[prefix] = pool[prefix]
            if mamba.transition is not None:
                mamba.transition[prefix] = 0
        history = gather_conv_history(
            mixed_qkv, tails, backend._pic_history_cache_read, backend._pic_history_offsets,
            backend._pic_history_input_read, layout=layout,
        )
    conv_states = (history[:len(lengths)].transpose(1, 2)
                   if history is not None and not kda and history.dtype == pool.dtype
                   else mixed_qkv.new_empty((len(lengths), *shape), dtype=pool.dtype))
    if history is not None and (kda or history.dtype != pool.dtype):
        conv_states.copy_(history[:len(lengths)].transpose(1, 2))

    output = conv_fn(
        mixed_qkv.transpose(0, 1), layer.conv_weights, layer.bias,
        activation=activation,
        conv_states=conv_states,
        has_initial_state=backend._pic_phys_seg_has_initial_states,
        cache_indices=backend._pic_phys_seg_conv_indices,
        query_start_loc=cu_seqlens,
        seq_lens_cpu=lengths,
    ).transpose(0, 1)[:mixed_qkv.shape[0]]

    if isolated:
        # Native zero-initialized convolution already writes the exact, padded raw tail.
        if tails is not None:
            tails[backend._pic_compute_persist_dst] = conv_states
        if not getattr(backend, "_pic_terminal_scatter", False):
            pool[backend._pic_req_dst_indices_long] = conv_states
    elif history is not None:
        final = history[-batch.batch_size:]
        pool[backend._pic_req_dst_indices_long] = final if kda else final.transpose(1, 2)
    else:
        rows, destinations = backend._pic_conv_writeback
        final = conv_states[rows]
        pool[destinations] = final.transpose(1, 2) if kda else final
    return output


def _compose_pic_states(backend, batch, states, transitions, fresh_states, fresh_transitions):
    src = backend._pic_compute_persist_src
    if src.numel():
        dst = backend._pic_compute_persist_dst
        states[dst] = fresh_states[src]
        if transitions is not None:
            transitions[dst] = fresh_transitions[src].to(transitions.dtype)

    # h0 seeds the output pass. The accumulated state already includes query.
    h0 = backend._pic_recompute_kernel_h0.zero_()
    accumulated = backend._pic_h_accum_buf.zero_()
    batch.pic_algorithm.compose_recurrent_states(
        backend._pic_compose_plan,
        ((states, transitions), (fresh_states, fresh_transitions)),
        h0, accumulated,
    )
    states[backend._pic_req_dst_indices_long] = accumulated[:batch.batch_size].to(states.dtype)
    return h0


def _write_pic_query_state(backend, states, transitions, h0):
    if transitions is None:
        # Addition combines prefix states; the query still evolves that seed.
        destinations = backend._pic_req_dst_indices_long[backend._pic_query_destinations]
        states[destinations] = h0[backend._pic_query_rows].to(states.dtype)


class GDNPICMixin:
    def prepare_pic_shared_read_snapshot(self, forward_batch):
        pool = self.req_to_token_pool
        if not (pool.mamba_translate_is_fusable and pool.mamba_v2p_table is None):
            return False
        self.init_pic_metadata(forward_batch)
        return True

    def init_pic_metadata(self, forward_batch: ForwardBatch):
        cache = self.req_to_token_pool.mamba2_layer_cache(0)
        self._build_segment_metadata(forward_batch, cache, conv_width=cache.conv[0].shape[-1])

        works = forward_batch.pic_segment_forward.works
        count = forward_batch.batch_size
        self._pic_short_global = _short_global_plan(forward_batch, self._pic_compose_plan)
        self._pic_isolated_compile = (
            count > 0 and len(works) == self._pic_compute_seg_indices.numel()
            == self._pic_compute_persist_src.numel() == count
            and all(work.request == i and work.local and work.kind == "compile"
                    and work.row_start == work.real_row_start
                    and self._pic_compose_plan[i] == [(1, i, None)]
                    for i, work in enumerate(works))
        )

        self._pic_terminal_scatter = False
        args = getattr(getattr(self, "_model_runner", None), "server_args", None)
        if self._pic_isolated_compile and args is not None:
            self._pic_terminal_scatter = (
                getattr(args, "disaggregation_mode", None) == "prefill"
                and all(getattr(req, "pic_scatter_single_seg", False) is True
                        and getattr(req, "origin_input_ids", None) is not None
                        and getattr(req, "extend_end", -1) == len(req.origin_input_ids)
                        and getattr(req, "inflight_middle_chunks", -1) == 0
                        and getattr(req, "pending_bootstrap", True) is False
                        for req in forward_batch.pic_reqs)
            )

        self._pic_direct_cold_targets = (
            _direct_cold_targets(forward_batch)
            if self._pic_isolated_compile and self._pic_terminal_scatter
            and forward_batch.pic_algorithm.settings.compose == "transition" else None)

        _, heads, _, key_dim = cache.temporal.shape
        input_ids = forward_batch.pic_segment_forward.input_ids
        if input_ids.is_cuda:
            # These lengths already live on the host. Avoid reading CUDA cu_seqlens
            # back in the first FLA call of every batch.
            cpu_cu = torch.tensor([0, *self._pic_compute_lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
            chunk_sizes = (16, 32, 64) if input_ids.numel() < 64 else (64,)
            self._pic_compute_chunk_indices = {
                size: prepare_chunk_indices(cpu_cu, size).to(input_ids.device, non_blocking=True)
                if self._pic_compute_lengths else torch.empty((0, 2), dtype=torch.int32, device=input_ids.device)
                for size in chunk_sizes
            }
            self._pic_compute_chunk_offsets = prepare_chunk_offsets(cpu_cu, 64).to(input_ids.device, non_blocking=True)
        self._pic_recompute_temp_transitions = _reuse_workspace(
            getattr(self, "_pic_recompute_temp_transitions", None),
            (self._pic_recompute_temp_states.shape[0], heads, key_dim, key_dim),
            torch.float32,
            input_ids.device,
        )

    def _build_segment_metadata(self, fb, layer_cache, *, conv_width):
        """Build convolution and recurrent metadata shared by GDN and KDA."""
        plan = getattr(fb, "pic_segment_forward", None)
        if plan is None:
            raise ValueError("Linear PIC prefill requires a SegmentForward plan")
        device = plan.input_ids.device
        self._pic_req_dst_indices_long = self.forward_metadata.mamba_cache_indices[:fb.batch_size].long()
        algorithm = fb.pic_algorithm
        needs_conv_tails = algorithm.settings.needs_conv_tails
        reqs = fb.pic_reqs
        spans_by_request = [linear_segment_slots(req) for req in reqs]
        self._pic_requires_fresh_transition = any(not work.local and work.role not in ("system", "query") for work in plan.works)
        orders = [[] for _ in range(fb.batch_size)]
        local_orders, rows_by_span, cold_interiors = [], {}, {}
        physical_lengths, compute_lengths = [], []
        persist_src, persist_dst, tail_rows_to_cache, tail_valid = [], [], [], []
        last_conv_rows = {}
        query_rows, query_destinations = [], []
        history_slots, history_offsets, history_inputs = [], [], []
        if needs_conv_tails:
            from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

            width = conv_width
            # Fresh seam/global rows override cached tails without changing public data.
            tail_rows = {(w.request,p):w.real_row_start+i
                for w in plan.works if not getattr(w, "cache_only", False)
                for i in range(max(0,len(w.real_positions)-width),len(w.real_positions))
                if (p := w.real_positions[i]) >= w.span[1]-width}

        def append_history(request, end, *, isolated=False):
            slots, offsets, inputs = [], [], []
            if not isolated:
                allocated = reqs[request].pic_miss_segment_slots
                for start, stop, slot in reversed(spans_by_request[request]):
                    if stop > end:
                        continue
                    if slot is None:
                        slot = allocated.get((start, stop), (None, None, None))[2]
                    take = min(stop - start, width - len(slots))
                    slots = [slot if slot is not None else -1] * take + slots
                    offsets = list(range(width - take, width)) + offsets
                    inputs = [tail_rows.get((request, p), -1) for p in range(stop - take, stop)] + inputs
                    if len(slots) == width:
                        break
            history_slots.append([-1]*(width-len(slots))+slots)
            history_offsets.append([0]*(width-len(offsets))+offsets)
            history_inputs.append([-1]*(width-len(inputs))+inputs)

        for physical_row, work in enumerate(plan.works):
            request, span = work.request, work.span
            cache_only = getattr(work, "cache_only", False)
            has_dummy = work.real_row_start != work.row_start
            physical_lengths.append(work.row_end-work.row_start)
            if needs_conv_tails:
                append_history(request, span[0], isolated=work.kind == "compile")
            elif not cache_only:
                last_conv_rows[request] = physical_row
            start_row = len(compute_lengths)
            compute_lengths.extend(
                end - begin for begin, end in linear_compute_rows(work, algorithm)
            )
            own_rows = range(start_row, len(compute_lengths))
            real_rows = own_rows[has_dummy:]
            if work.kind == "compile":
                slot = reqs[request].pic_miss_segment_slots[span][2]
                if slot is not None:
                    persist_src.append(real_rows[-1])
                    persist_dst.append(slot)
                    if needs_conv_tails:
                        rows = range(work.row_end-conv_width, work.row_end)
                        tail_rows_to_cache.append([max(row, 0) if row >= work.real_row_start else 0 for row in rows])
                        tail_valid.append([row >= work.real_row_start for row in rows])
                # Dummy seeds local outputs but is excluded from global composition.
                if len(own_rows) > 1:
                    local_orders.append([(1,r,r) for r in own_rows])
                # Extra snapshots keep their local seeds and public S/T, but
                # cannot replace a retained PC prefix in request assembly.
                if not cache_only:
                    rows_by_span[(request,span)] = [(1,r,None) for r in real_rows]
                if len(real_rows) == 2 and not cache_only:
                    cold_interiors[(request,span)] = [(0,slot,None)] if slot is not None else [(1,real_rows[-1],None)]
            else:
                rows_by_span[(request,span)] = [(1,r,r) for r in real_rows] + cold_interiors.get((request,span),[])
                if work.role == "query":
                    query_rows.append(real_rows[-1])
                    query_destinations.append(request)
        for request, spans in enumerate(spans_by_request):
            for start, end, hit_slot in spans:
                orders[request].extend(rows_by_span.get((request,(start,end)),[]))
                if hit_slot is not None:
                    orders[request].append((0, hit_slot, None))
            if needs_conv_tails:
                append_history(request,max((end for _,end,_ in spans),default=0))
        orders.extend(local_orders)
        tensor = lambda values, dtype=torch.int32: torch.tensor(values,dtype=dtype,device="cpu").to(device, non_blocking=True)
        cu = lambda lengths: tensor([0,*lengths]).cumsum(0,dtype=torch.int32)
        self._pic_compose_plan = orders
        self._pic_phys_seg_cu_seqlens = cu(physical_lengths)
        self._pic_phys_seg_lengths = physical_lengths
        self._pic_phys_seg_conv_indices = torch.arange(len(physical_lengths),dtype=torch.int32,device=device)
        if needs_conv_tails:
            slots, rows = tensor(history_slots,torch.long), tensor(history_inputs,torch.long)
            self._pic_history_cache_read = slots.clamp(min=0), (slots >= 0)[:, :, None]
            self._pic_history_offsets = tensor(history_offsets,torch.long)
            self._pic_history_input_read = rows.clamp(min=0), (rows >= 0)[:, :, None]
            self._pic_phys_seg_has_initial_states = tensor([
                any(s>=0 or r>=0 for s,r in zip(slots,rows))
                for slots,rows in zip(history_slots[:len(physical_lengths)],history_inputs[:len(physical_lengths)])
            ],torch.bool)
            self._pic_radix_prefix_slots = tensor([
                entry.mamba_state_slot for req in reqs
                if req.uni_used_radix
                and (entry := req.pic_segment_entries.get(RADIX_PREFIX_SEG0_HASH)) is not None
                and entry.mamba_state_slot is not None
            ], torch.long)
        else:
            self._pic_phys_seg_has_initial_states = tensor([False] * len(physical_lengths), torch.bool)
            self._pic_conv_writeback = (
                tensor(list(last_conv_rows.values()), torch.long),
                self._pic_req_dst_indices_long[tensor(list(last_conv_rows), torch.long)],
            )
        self._pic_tail_rows = tensor(tail_rows_to_cache, torch.long).reshape(-1, conv_width)
        self._pic_tail_valid = tensor(tail_valid, torch.bool).reshape(-1, conv_width)
        self._pic_query_rows = tensor(query_rows,torch.long)
        self._pic_query_destinations = tensor(query_destinations,torch.long)
        assert sum(compute_lengths) == plan.input_ids.numel()
        self._pic_compute_cu_seqlens = cu(compute_lengths)
        self._pic_compute_lengths = compute_lengths
        self._pic_compute_seg_indices = torch.arange(len(compute_lengths),dtype=torch.int32,device=device)
        self._pic_compute_persist_src = tensor(persist_src,torch.long)
        self._pic_compute_persist_dst = tensor(persist_dst,torch.long)
        state_shape = layer_cache.temporal.shape[1:]
        compute_shape = (max(len(compute_lengths), 1), *state_shape)
        for name, shape in (
            ("_pic_recompute_temp_states", compute_shape),
            ("_pic_recompute_kernel_h0", compute_shape),
            ("_pic_h_accum_buf", (len(orders), *state_shape)),
        ):
            setattr(
                self, name,
                _reuse_workspace(getattr(self, name, None), shape, torch.float32, device),
            )

    def forward_extend_hypic(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        return self._forward_extend_composed(layer, forward_batch, mixed_qkv, a, b, linear_attn_output=kwargs.get("linear_attn_output"))

    def forward_extend_naive(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        return self._forward_extend_composed(layer, forward_batch, mixed_qkv, a, b, linear_attn_output=kwargs.get("linear_attn_output"))

    def _forward_extend_composed(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        linear_attn_output: torch.Tensor = None,
    ):
        """Evaluate SegmentForward rows with ordered recurrent-state composition.

        The independent S/optional-T pass shares one H launch. Composition uses
        its results to seed the final H/O output pass. Independent compile needs
        only the output pass and directly publishes S/T.
        """
        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]
        device = mixed_qkv.device

        mamba = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        ssm_states = mamba.temporal
        transition_pool = mamba.transition
        mixed_qkv_t = _convolve_pic_qkv(
            self, mamba, layer, forward_batch, mixed_qkv, causal_conv1d_fn,
            layout="gdn",
            activation=layer.activation,
        )

        # ----- Split + reshape + gating -----
        prepare = mixed_qkv_t.is_cuda and layer.num_q_heads == layer.num_k_heads and layer.head_q_dim == layer.head_k_dim == layer.head_v_dim <= 512
        if not prepare and mixed_qkv_t.is_cuda and layer.q_dim + layer.k_dim + layer.v_dim <= 8192:
            query, key, value = fused_qkv_split_gdn_prefill(
                mixed_qkv_t, layer.num_q_heads, layer.num_k_heads, layer.num_v_heads,
                layer.head_q_dim, layer.head_k_dim, layer.head_v_dim,
            )
        else:
            query, key, value = torch.split(
                mixed_qkv_t, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1,
            )
            query = query.view(1, seq_len, layer.num_q_heads, layer.head_q_dim)
            key = key.view(1, seq_len, layer.num_k_heads, layer.head_k_dim)
            value = value.view(1, seq_len, layer.num_v_heads, layer.head_v_dim)
        g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)

        if _diag_dump.gdn_enabled(layer.layer_id):
            _diag_dump.dump_qkvgb(layer.layer_id, "pic", query[0], key[0], value[0], g[0], beta[0])

        if prepare:
            q_normed, k_normed, v_contig = _fla_prepare(query[0], key[0], value[0])
            q_normed = q_normed.unsqueeze(0)
            k_normed = k_normed.unsqueeze(0)
            v_contig = v_contig.unsqueeze(0)
        else:
            q_normed = _fla_l2norm(query.contiguous())
            k_normed = _fla_l2norm(key.contiguous())
            v_contig = value.contiguous()
        g_contig = g.contiguous()
        beta_contig = beta.contiguous()
        scale = layer.head_k_dim ** -0.5

        short = self._pic_short_global
        if (short is not None and q_normed.is_cuda and torch.version.hip is None
                and q_normed.dtype == k_normed.dtype == v_contig.dtype == torch.bfloat16
                and q_normed.shape[2:] == k_normed.shape[2:] == (16, 128)
                and v_contig.shape[2:] == (32, 128)
                and ssm_states.dtype == torch.float32 and transition_pool is not None
                and transition_pool.dtype == torch.float32
                and ssm_states.shape[1:] == transition_pool.shape[1:] == (32, 128, 128)
                and seq_len == forward_batch.pic_segment_forward.input_ids.numel()):
            boundary, docs_orders = short
            sys_output, sys_state = _fla_recurrent(
                q_normed[:, :boundary], k_normed[:, :boundary], v_contig[:, :boundary],
                g_contig[:, :boundary], beta_contig[:, :boundary], scale=scale,
                initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=False)
            accumulated = self._pic_h_accum_buf[:1]
            accumulated.copy_(sys_state)
            forward_batch.pic_algorithm.compose_recurrent_states(
                docs_orders, ((ssm_states, transition_pool),
                              (self._pic_recompute_temp_states, self._pic_recompute_temp_transitions)),
                self._pic_recompute_kernel_h0, accumulated)
            query_output, final_state = _fla_recurrent(
                q_normed[:, boundary:], k_normed[:, boundary:], v_contig[:, boundary:],
                g_contig[:, boundary:], beta_contig[:, boundary:], scale=scale,
                initial_state=accumulated, output_final_state=True, use_qk_l2norm_in_kernel=False)
            ssm_states[self._pic_req_dst_indices_long] = final_state.to(ssm_states.dtype)
            output = torch.cat((sys_output, query_output), dim=1, out=linear_attn_output)
            if _diag_dump.gdn_enabled(layer.layer_id):
                _diag_dump.dump_o(layer.layer_id, "pic", output)
                _diag_dump.dump_ssm_finals(layer.layer_id, final_state, forward_batch.batch_size)
            return output

        # cumsum + fwd_intra reset at compute-row boundaries (each row is a
        # contiguous span in mixed_qkv; per-row g_cumsum stays self-contained).
        compute_cu = self._pic_compute_cu_seqlens
        C = compute_cu.numel() - 1
        compute_indices = self._pic_compute_seg_indices
        chunk_indices = self._pic_compute_chunk_indices[64]
        chunk_offsets = self._pic_compute_chunk_offsets
        g_cumsum = _fla_cumsum(g_contig, chunk_size=64, cu_seqlens=compute_cu, chunk_indices=chunk_indices)
        w, u, _A = _fla_fwd_intra(
            k=k_normed, v=v_contig, g=g_cumsum, beta=beta_contig, all_tokens_covered=True,
            cu_seqlens=compute_cu, chunk_indices=chunk_indices,
        )

        temp_states = self._pic_recompute_temp_states
        temp_transitions = self._pic_recompute_temp_transitions
        compute_transitions = transition_pool is not None or self._pic_requires_fresh_transition
        isolated = self._pic_isolated_compile
        targets = self._pic_direct_cold_targets
        inner = (layer.head_v_dim * layer.head_k_dim,
                 layer.head_k_dim, 1)
        direct = (targets is not None and q_normed.is_cuda and torch.version.hip is None
                  and ssm_states.dtype == torch.float32 and transition_pool is not None
                  and transition_pool.dtype == torch.float32
                  and ssm_states.device == transition_pool.device == device
                  and ssm_states.shape == transition_pool.shape
                  and ssm_states.shape[1:] == (layer.num_v_heads, layer.head_v_dim, layer.head_k_dim)
                  and ssm_states.stride()[1:] == transition_pool.stride()[1:] == inner
                  and ssm_states.stride(0) >= layer.num_v_heads * inner[0]
                  and transition_pool.stride(0) >= layer.num_v_heads * inner[0]
                  and max(targets) < ssm_states.shape[0]
                  and ssm_states.untyped_storage().data_ptr() != transition_pool.untyped_storage().data_ptr())

        if C > 0:
            # bf16 w (NOT w.float()) — triton 3.6.0 fp32 tl.dot is broken.
            if not isolated:
                _fla_fwd_h(
                    k=k_normed, w=w, u=u, g=g_cumsum,
                    initial_state=temp_states, zero_initial_state=True,
                    initial_state_indices=compute_indices,
                    cu_seqlens=compute_cu, chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,
                    save_new_value=False,
                    transition_state=temp_transitions if compute_transitions else None,
                )

        # Independent compile has no incoming state; the output pass also produces S.
        kernel_h0_buf = (ssm_states if direct else temp_states) if isolated else _compose_pic_states(
            self, forward_batch, ssm_states, transition_pool, temp_states,
            temp_transitions if compute_transitions else None,
        )

        # ----- Pass3: single fwd_h + fwd_o over all compute tokens with seeded h0 -----
        if C > 0:
            _h_p3, v_new_p3 = _fla_fwd_h(
                k=k_normed, w=w, u=u, g=g_cumsum,
                initial_state=kernel_h0_buf, zero_initial_state=isolated,
                initial_state_indices=self._pic_compute_persist_dst if direct else compute_indices,
                cu_seqlens=compute_cu, chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,
                transition_state=(transition_pool if direct else temp_transitions)
                    if isolated and compute_transitions else None,
            )
            core_attn_out = _fla_fwd_o(
                q=q_normed, k=k_normed, v=v_new_p3, h=_h_p3, g=g_cumsum,
                scale=scale, all_tokens_covered=True, out=linear_attn_output,
                cu_seqlens=compute_cu,
                chunk_indices=self._pic_compute_chunk_indices[min(64, max(16, 1 << (seq_len - 1).bit_length()))],
            )
        else:
            core_attn_out = linear_attn_output if linear_attn_output is not None else torch.empty(
                (1, seq_len, layer.num_v_heads, layer.head_v_dim),
                dtype=q_normed.dtype, device=device,
            )

        if isolated:
            dst = self._pic_compute_persist_dst
            if not direct:
                ssm_states[dst] = kernel_h0_buf.to(ssm_states.dtype)
                if transition_pool is not None:
                    transition_pool[dst] = temp_transitions.to(transition_pool.dtype)
            if not getattr(self, "_pic_terminal_scatter", False):
                ssm_states[self._pic_req_dst_indices_long] = kernel_h0_buf.to(ssm_states.dtype)
        else:
            _write_pic_query_state(self, ssm_states, transition_pool, kernel_h0_buf)

        if _diag_dump.gdn_enabled(layer.layer_id):
            _diag_dump.dump_o(layer.layer_id, "pic", core_attn_out)
            _diag_dump.dump_ssm_finals(layer.layer_id,
                (ssm_states[self._pic_compute_persist_dst] if direct else kernel_h0_buf)
                if isolated else self._pic_h_accum_buf, forward_batch.batch_size)

        return core_attn_out
