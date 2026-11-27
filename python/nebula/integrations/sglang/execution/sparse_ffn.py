"""RedKnot sparse-FFN dispatch at the SGLang MLP boundary."""
from nebula.algorithms.redknot.sparse_ffn import (
    token_importance, select_important_tokens, apply_sparse_ffn,
)
from nebula.integrations.sglang.server_args import is_pic_enabled


def try_run_sparse_ffn(layer, hidden_states, forward_batch, should_allreduce_fusion):
    """Return None for native dense execution, otherwise the sparse FFN output."""
    # Subset shapes cannot be captured for decode, and bypassing fused TP
    # reductions would change their semantics. Preserve both dense fallbacks.
    if should_allreduce_fusion or not forward_batch.forward_mode.is_extend():
        return None
    from sglang.srt.runtime_context import get_server_args

    server_args = get_server_args()
    if not is_pic_enabled(server_args):
        return None
    algorithm = getattr(server_args, "_nebula_algorithm", None)
    if algorithm is None or algorithm.name != "redknot":
        return None
    settings = algorithm.settings
    if settings.is_dense_layer(layer.layer_id):
        return None
    plan = getattr(forward_batch,"pic_segment_forward",None)
    if plan is not None and all(work.kind == "compile" for work in plan.works):
        return None

    def mlp(x):
        return layer.mlp(x, forward_batch, None)

    importance = token_importance(hidden_states)
    keep_mask = select_important_tokens(importance, settings, layer.layer_id)
    if plan is not None:
        for work in plan.works:
            if work.kind == "compile":
                keep_mask[work.row_start:work.row_end] = True
    return apply_sparse_ffn(hidden_states, mlp, keep_mask)
