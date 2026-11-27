"""Nebula CLI options and validation for the native configuration namespaces."""
from __future__ import annotations

import argparse
import logging
import os
from importlib import import_module
from typing import Optional

import msgspec

from nebula.algorithms.interface import LinearAttentionPIC, PICAlgorithm
from nebula.algorithms.registry import get_algorithm

from sglang.srt.arg_groups.arg_utils import A, Arg
from sglang.srt.arg_groups.overrides import (
    declare_resolution, model_config_of, record_of, resolution_result,
)

logger = logging.getLogger(__name__)


class PICServerArgs(msgspec.Struct):
    _NS_PATH = "nebula"

    # Position-independent cache and optional PIC algorithms.
    pic_enable: A[
        bool,
        Arg(help="Legacy PIC enable flag; --pic-algorithm enables PIC automatically.",
            resolvable=True),
    ] = False
    pic_algorithm: A[
        Optional[str],
        "Select a PIC algorithm and enable PIC; legacy checkpoint/RedKnot flags remain accepted aliases.",
    ] = None
    pic_rope: A[
        Optional[bool],
        Arg(help="Override the algorithm's KV positional correction.",
            action=argparse.BooleanOptionalAction),
    ] = None
    pic_recompute_tokens: A[
        Optional[int],
        "Token count for the selected algorithm's recompute budget. Mutually exclusive with --pic-recompute-ratio.",
    ] = None
    pic_recompute_ratio: A[
        Optional[float],
        "Fraction of eligible tokens to recompute, in [0, 1]. Mutually exclusive with --pic-recompute-tokens.",
    ] = None
    pic_dummy_tokens: A[
        Optional[int],
        "Override the algorithm's BOS-prefix count per chunk; dummy content takes priority.",
    ] = None
    pic_dummy_content: A[
        Optional[str],
        "Override the algorithm's dummy text; use its complete encoding without special tokens, overriding the dummy-token count.",
    ] = None
    pic_segment_min_tokens: A[
        int,
        "Minimum token length for a segment to be cached. -1 = cache all segments.",
    ] = -1  # -1 = cache all segments regardless of size
    pic_scatter_timeout_s: A[
        float,
        "Seconds a combine request waits for all scattered segments before abort.",
    ] = 600.0
    pic_scatter_data_deadline_s: A[
        float,
        "Seconds a combine request waits for a scattered segment's data, including "
        "producer queue/compute time, before local recompute. "
        "pic_scatter_timeout_s limits the combine segment-wait stage, not end-to-end execution.",
    ] = 300.0  # Queueing under load is not worker failure; retain the 600s hard abort.
    # Content-based selectors (CacheBlend and A3) pick a dynamic,
    # per-request subset of HIT-chunk tokens to keep fresh. See
    # nebula/algorithms/interface.py and docs/algorithms.md#algorithm-interface.
    pic_checkpoint_algo: A[
        Optional[str],
        Arg(
            help="Legacy algorithm selector alias; prefer --pic-algorithm.",
        ),
    ] = None
    pic_checkpoint_layers: A[
        Optional[str],
        "Comma-separated 0-indexed decoder layer(s) at which the checkpoint "
        "algorithm diffs fresh vs. cached K and selects tokens to keep fresh.",
    ] = None
    pic_checkpoint_min_tokens: A[
        int,
        "Minimum HIT-chunk length to be a candidate for the checkpoint "
        "algorithm's selection; shorter chunks are excluded from its ranking "
        "pool and stay fully frozen (0% recompute), same as an unselected "
        "token today. 0 (default) = no filtering, identical to pre-patch "
        "behavior — every HIT chunk is a candidate.",
    ] = 0

    # RedKnot head-aware MLA attention, enabled under the PIC master switch. See
    # docs/algorithms.md#redknot.
    pic_redknot_enable: A[
        bool,
        "Enable RedKnot head-aware MLA attention (per-(layer, head) local/"
        "global/dense classification) and cached local-head output reuse. "
        "DeepSeek-V2/V3 only; requires pic_enable.",
    ] = False
    pic_redknot_head_config: A[
        Optional[str],
        "Path to a JSON head classification config (RedKnot "
        "kv_head_classification/kv_head_max_distance format). None = use the "
        "heuristic default config below (not an offline profiling result).",
    ] = None
    pic_redknot_dense_prefix_layers: A[
        int,
        "Number of leading decoder layers kept fully dense (heuristic default "
        "config only; ignored when pic_redknot_head_config is set).",
    ] = 2
    pic_redknot_global_head_stride: A[
        int,
        "Every Nth head (0-indexed) is classified global, the rest local "
        "(heuristic default config only; ignored when pic_redknot_head_config "
        "is set).",
    ] = 4
    pic_redknot_local_window: A[
        int,
        "Causal sliding window size for local heads (heuristic default "
        "config only; ignored when pic_redknot_head_config is set).",
    ] = 512
    pic_redknot_sink_size: A[
        int,
        "Number of leading sink tokens always visible to local heads "
        "(heuristic default config only; ignored when pic_redknot_head_config "
        "is set).",
    ] = 4

    # RedKnot Sparse FFN — a second, independent dispatch axis on the same
    # per-layer executor: per-layer top-mass token selection that skips the
    # MLP for unselected tokens. Requires pic_redknot_enable (routed through
    # the same executor).
    pic_redknot_sparse_ffn_enable: A[
        bool,
        "Enable RedKnot Sparse FFN (per-layer top-mass token selection that "
        "skips the MLP for unselected tokens). Requires pic_redknot_enable.",
    ] = False
    pic_redknot_sparse_ffn_dense_until: A[
        int,
        "Number of leading decoder layers where Sparse FFN always runs dense "
        "(every token).",
    ] = 4
    pic_redknot_sparse_ffn_mass_thresh: A[
        float,
        "Cumulative importance-mass threshold for token selection in layers "
        "before pic_redknot_sparse_ffn_deep_layer_start. 1.0 = dense.",
    ] = 0.3
    pic_redknot_sparse_ffn_deep_layer_start: A[
        int,
        "Layer index at/after which pic_redknot_sparse_ffn_mass_thresh_deep "
        "is used instead of pic_redknot_sparse_ffn_mass_thresh.",
    ] = 24
    pic_redknot_sparse_ffn_mass_thresh_deep: A[
        float,
        "Cumulative importance-mass threshold for token selection in layers "
        "at/after pic_redknot_sparse_ffn_deep_layer_start. 1.0 = dense.",
    ] = 0.1
    pic_redknot_sparse_ffn_recent_n: A[
        int,
        "Number of most-recent tokens always kept (union'd into the "
        "selected set) regardless of importance mass.",
    ] = 256
    pic_redknot_sparse_ffn_min_keep: A[
        int,
        "Minimum number of tokens kept per layer, regardless of importance "
        "mass (floor, topped up by highest-importance tokens if needed).",
    ] = 1

    # RedKnot online head-locality profiling — an optional side-channel
    # observation hook on the same executor, used to build a real (measured)
    # head classification config instead of the heuristic default.
    pic_redknot_profile_enable: A[
        bool,
        "For uncached input_ids requests, force every decoder layer through "
        "the redknot executor's manual path and record per-"
        "(layer, head) causal attention-locality statistics for offline "
        "head-config generation. Does not change generation output. "
        "Requires pic_enable and the RedKnot algorithm.",
    ] = False

    def configure_pic_hicache(self):
        policy = self.hicache_write_policy
        if policy is None:
            policy = (
                "write_through_lru"
                if is_pic_enabled(self)
                and self.enable_hierarchical_cache
                and not self.disable_radix_cache
                and not os.environ.get("PIC_DISABLE_UNICACHE")
                else "write_through"
            )

        if policy == "write_through_lru":
            if not is_pic_enabled(self):
                raise ValueError("write_through_lru requires a PIC algorithm")
            if self.hicache_write_lru_size <= 0:
                raise ValueError("--hicache-write-lru-size must be positive")
            if not self.enable_hierarchical_cache:
                raise ValueError("write_through_lru requires --enable-hierarchical-cache")

        return {"hicache_write_policy": policy}

    def check_pic_constraints(self):
        if not is_pic_enabled(self):
            return {}
        if self.enable_streaming_session:
            raise ValueError("PIC does not support streaming sessions")
        if self.enable_pdmux:
            raise ValueError("PIC does not support split-prefill (PD multiplexing)")
        if self.is_embedding:
            raise ValueError("PIC does not support embedding prefill")
        if self.speculative_algorithm or self.decoupled_spec_role != "null":
            raise ValueError("PIC does not support speculative decoding")
        algorithm = resolve_algorithm(self)
        settings = algorithm.settings
        # HYPIC requires the Triton linear-attention backend for
        # numerical consistency between state (S_i) and transition matrix (T_i) computation.
        # Both prefill and decode must use the same backend to avoid precision mismatch.
        if self.radix_cache_backend not in (None, "nebula"):
            raise ValueError("PIC requires radix_cache_backend=nebula")
        overrides = {"radix_cache_backend": "nebula"}
        if isinstance(algorithm, LinearAttentionPIC) and settings.needs_transition_state:
            if self.linear_attn_prefill_backend not in (None, "triton"):
                logger.warning(
                    "PIC algorithm %s requires triton linear-attn backend; "
                    "overriding prefill %r → 'triton'", algorithm.name, self.linear_attn_prefill_backend,
                )
            if self.linear_attn_decode_backend not in (None, "triton"):
                logger.warning(
                    "PIC algorithm %s requires triton linear-attn backend; "
                    "overriding decode %r → 'triton'", algorithm.name, self.linear_attn_decode_backend,
                )
            overrides.update(
                linear_attn_prefill_backend="triton",
                linear_attn_decode_backend="triton",
            )
        # Check chunked_prefill_size before page_size: page_size defaults to None
        # and is normalized later in _handle_page_size (which runs after this early
        # call). chunked_prefill_size is the user-facing knob most likely to clash.
        assert self.chunked_prefill_size == -1, (
            f"PIC v1 requires chunked_prefill_size=-1, got {self.chunked_prefill_size}"
        )
        assert self.page_size in (
            None,
            1,
        ), f"PIC v1 requires page_size=1, got {self.page_size}"
        assert (
            getattr(self, "hicache_storage_backend", None) is None
        ), "PIC v1 does not support HiCache storage"
        import logging

        log = logging.getLogger(__name__)
        if getattr(self, "return_token_logprobs", False):
            log.warning("PIC + token logprobs is not fully validated")

        if settings.correction_kind == "token":
            from nebula.integrations.sglang.cache.factory import validate_model

            validate_model(model_config_of(self).hf_config.architectures[0], algorithm)
        elif self.pic_checkpoint_min_tokens:
            raise AssertionError(
                "pic_checkpoint_min_tokens requires pic_checkpoint_algo to be set "
                "(it filters that algorithm's candidate pool; with no algorithm "
                "there's nothing to filter)"
            )

        return overrides

    def check_redknot_constraints(self):
        """Hard assertions for RedKnot head-aware MLA attention.

        With PIC enabled, RedKnot binds its own full-attention policy.
        It recomputes global heads and retains cached local-head outputs,
        independently of HYPIC parameters. Uncached profiling requests
        use the eager executor.
        RedKnot's per-layer head classification is mutually exclusive with
        check-layer token selection.
        """
        if not is_pic_enabled(self):
            return
        enabled = self.pic_redknot_enable or self.pic_algorithm == "redknot"
        if self.pic_redknot_sparse_ffn_enable or self.pic_redknot_profile_enable:
            assert enabled, (
                "pic_redknot_sparse_ffn_enable/pic_redknot_profile_enable are "
                "sub-features of RedKnot and require the RedKnot algorithm "
                "to be selected"
            )
        if not enabled:
            return
        assert model_config_of(self).hf_config.architectures[0] == "DeepseekV2ForCausalLM", (
            "The selected RedKnot algorithm only supports "
            f"DeepseekV2ForCausalLM, got {model_config_of(self).hf_config.architectures}"
        )
        assert self.pic_checkpoint_algo is None, (
            "The selected RedKnot algorithm is mutually exclusive with pic_checkpoint_algo"
        )
        if self.pic_redknot_head_config is not None:
            assert os.path.exists(self.pic_redknot_head_config), (
                f"pic_redknot_head_config={self.pic_redknot_head_config!r} does not exist"
            )

        resolve_algorithm(self)


def register_resolution_hooks():
    from sglang.srt.arg_groups.overrides import run_post_process_pass
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

    @register_resolution_hook("handle_hardware_runtime_validation")
    def validate_pic(args, previous):
        previous(args)
        run_post_process_pass(args, PICServerArgs.check_pic_constraints)
        run_post_process_pass(args, PICServerArgs.configure_pic_hicache)
        run_post_process_pass(args, _check_redknot)

    @register_resolution_hook("handle_linear_attn_backend")
    def configure_pic_attention(args, previous):
        run_post_process_pass(args, PICServerArgs.check_pic_constraints)
        previous(args)


def _check_redknot(view):
    PICServerArgs.check_redknot_constraints(view)
    return {}


def is_pic_enabled(server_args) -> bool:
    """Honor explicit algorithm selection at raw and resolved consumer boundaries."""
    return bool(server_args.pic_enable or getattr(server_args, "pic_algorithm", None) is not None)


def resolve_algorithm(server_args, model_config=None) -> PICAlgorithm | None:
    """Translate launch aliases once, preserving the original requested recipe.

    Resolved views and all worker/cache/pool users share the raw record's
    configured algorithm. No process-global algorithm or tensor cache is used.
    """
    try:
        raw = record_of(server_args)
    except AttributeError:
        raw = server_args
    if not is_pic_enabled(raw):
        raw._nebula_algorithm = None
        return None
    if getattr(raw, "pic_algorithm", None) is not None and not resolution_result(raw, "pic_enable"):
        declare_resolution(raw, "PIC algorithm selection", pic_enable=True)
    cached = getattr(raw, "_nebula_algorithm", None)
    if cached is not None:
        if cached.name == "redknot" and model_config is not None:
            heads = cached.settings.head_config
            hf = model_config.hf_config
            if (heads.num_layers, heads.num_heads) != (hf.num_hidden_layers, hf.num_attention_heads):
                raise ValueError("RedKnot worker model differs from its configured head dimensions")
        return cached
    checkpoint = raw.pic_checkpoint_algo
    redknot = raw.pic_redknot_enable
    explicit = getattr(raw, "pic_algorithm", None)
    if checkpoint and redknot:
        raise ValueError("pic_redknot_enable is mutually exclusive with pic_checkpoint_algo")
    legacy = checkpoint or ("redknot" if redknot else None)
    if explicit is not None and legacy is not None and explicit != legacy:
        raise ValueError("pic_algorithm contradicts the selected legacy algorithm")
    name = explicit if explicit is not None else legacy
    if name is None:
        name = "hypic"
    shared_options = {}
    for field in ("dummy_tokens", "dummy_content", "recompute_tokens", "recompute_ratio"):
        value = getattr(raw, "pic_" + field, None)
        if value is not None:
            shared_options[field] = value
    settings = None
    if name in ("hypic", "epic", "naive"):
        settings_class = {"hypic": "HYPICSetting", "epic": "EPICSetting", "naive": "NaiveSetting"}[name]
        options = dict(shared_options)
        if (rope := getattr(raw, "pic_rope", None)) is not None:
            options["position_correction"] = rope
        if (getattr(raw, "pic_checkpoint_layers", None) is not None
                or getattr(raw, "pic_checkpoint_min_tokens", 0)):
            raise ValueError(f"{name} does not use checkpoint selection parameters")
        settings = getattr(import_module(f"nebula.algorithms.{name}"), settings_class)(**options)
    elif name == "redknot":
        if (getattr(raw, "pic_rope", None) is not None
                or getattr(raw, "pic_checkpoint_layers", None) is not None
                or getattr(raw, "pic_checkpoint_min_tokens", 0)):
            raise ValueError("RedKnot uses head parameters, not positional/token selection overrides")
        from nebula.algorithms.redknot import RedKnotSetting

        hf = (model_config or model_config_of(raw)).hf_config
        settings = RedKnotSetting(
            **shared_options,
            path=raw.pic_redknot_head_config,
            num_layers=hf.num_hidden_layers, num_heads=hf.num_attention_heads,
            dense_prefix_layers=raw.pic_redknot_dense_prefix_layers,
            global_head_stride=raw.pic_redknot_global_head_stride,
            local_window=raw.pic_redknot_local_window, sink_size=raw.pic_redknot_sink_size,
            sparse_ffn_enabled=raw.pic_redknot_sparse_ffn_enable,
            dense_until=raw.pic_redknot_sparse_ffn_dense_until,
            mass_thresh=raw.pic_redknot_sparse_ffn_mass_thresh,
            deep_layer_start=raw.pic_redknot_sparse_ffn_deep_layer_start,
            mass_thresh_deep=raw.pic_redknot_sparse_ffn_mass_thresh_deep,
            recent_n=raw.pic_redknot_sparse_ffn_recent_n,
            min_keep=raw.pic_redknot_sparse_ffn_min_keep,
            profile=raw.pic_redknot_profile_enable,
        )
    elif name in ("a3", "cacheblend"):
        settings_class = "A3Setting" if name == "a3" else "CacheBlendSetting"
        options = {"min_tokens": getattr(raw, "pic_checkpoint_min_tokens", 0), **shared_options}
        if (rope := getattr(raw, "pic_rope", None)) is not None:
            options["position_correction"] = rope
        if (layers := getattr(raw, "pic_checkpoint_layers", None)) is not None:
            try:
                options["check_layers"] = tuple(int(x) for x in str(layers).split(","))
            except ValueError as error:
                raise ValueError("pic_checkpoint_layers must be a comma-separated list of ints") from error
        settings = getattr(import_module(f"nebula.algorithms.{name}"), settings_class)(**options)
    algorithm = get_algorithm(name, settings)
    raw._nebula_algorithm = algorithm
    return algorithm



def resolve_dummy_ids(settings, server_args, tokenizer) -> tuple[int, ...]:
    """Encode the worker's dummy context once before accepting requests."""
    count, content = settings.dummy_tokens, settings.dummy_content
    if not count and content is None:
        return ()

    from nebula.integrations.sglang.serving.segments import get_pic_prefix_dummy_ids

    bos_token_id = None
    if content is None and getattr(tokenizer, "bos_token_id", None) is None:
        bos_token_id = getattr(model_config_of(server_args).hf_config, "bos_token_id", None)
    if content is not None and tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            server_args.tokenizer_path or server_args.model_path,
            trust_remote_code=server_args.trust_remote_code,
        )
    return tuple(
        get_pic_prefix_dummy_ids(tokenizer, count, bos_token_id=bos_token_id, content=content)
    )
