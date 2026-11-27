"""Generate RedKnot head classifications from calibration datasets.

Each DATA_DIR/DATASET/processed.jsonl contains objects with a ``chunks``
list of context strings. Samples are shuffled, concatenated and truncated
for one calibration text per dataset. The collector observes each text
alone and behind two filler prefixes, then exports a single classification.
Calibration uses uncached input_ids requests with PIC and RedKnot enabled.

PYTHONPATH=python python tools/redknot/profile_heads.py --model-path MODEL \
    --data-dir DATA_DIR --datasets hotpotqa,longbench_qasper,longbench_gov_report \
    --output head_config.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING

from nebula.algorithms.redknot.head_config import DEFAULT_LOCAL_WINDOW, HeadClassConfig
from nebula.algorithms.redknot.head_profiler import DEFAULT_TARGET_GLOBAL_RATIO

if TYPE_CHECKING:
    from sglang import Engine

FILLER_PREFIXES = [
    "The following document is provided for reference.\n\n",
    "Background context unrelated to the question below.\n\n",
]


def _load_dataset_contexts(data_dir: str, dataset: str) -> list[str]:
    path = Path(data_dir) / dataset / "processed.jsonl"
    contexts = []
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            contexts.append("\n\n".join(obj["chunks"]))
    return contexts


def _build_calibration_text(
    data_dir: str,
    dataset: str,
    max_tokens: int,
    tokenizer,
    seed: int,
) -> str:
    contexts = _load_dataset_contexts(data_dir, dataset)
    random.Random(seed).shuffle(contexts)
    ids = []
    for text in contexts:
        ids.extend(tokenizer.encode(text, add_special_tokens=False))
        if len(ids) >= max_tokens:
            break
    if max_tokens <= 0 or not ids:
        raise ValueError("Calibration requires a positive token budget and nonempty data")
    ids = (ids * ((max_tokens + len(ids) - 1) // len(ids)))[:max_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def run_one_text(
    engine: Engine,
    text: str,
    tokenizer,
    filler_prefixes: list[str] = FILLER_PREFIXES,
) -> None:
    engine.collective_rpc("redknot_profile_set_mode", mode="stash_alone")
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    n_tokens = len(input_ids)
    out = engine.generate(
        input_ids=input_ids,
        sampling_params={"temperature": 0, "max_new_tokens": 1},
    )
    print(f"    len(text)~={n_tokens} tokens, output={out.get('text', '')!r}")

    for prefix in filler_prefixes:
        prefix_len = len(tokenizer.encode(prefix, add_special_tokens=False))
        engine.collective_rpc(
            "redknot_profile_set_mode", mode="pair_with_stash", prefix_len=prefix_len
        )
        engine.generate(
            input_ids=tokenizer.encode(prefix + text, add_special_tokens=False),
            sampling_params={"temperature": 0, "max_new_tokens": 1},
        )


def main() -> None:
    import sglang as sgl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.environ.get("PIC_MODEL"), required=not os.environ.get("PIC_MODEL"))
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--mem-fraction-static", type=float, default=0.75)
    parser.add_argument("--context-length", type=int, default=None, help="defaults to --max-tokens + 512")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--datasets", default="hotpotqa,longbench_qasper,longbench_gov_report")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dense-prefix-layers", type=int, default=2)
    parser.add_argument("--sink-size", type=int, default=4)
    parser.add_argument("--target-global-ratio", type=float, default=DEFAULT_TARGET_GLOBAL_RATIO)
    parser.add_argument("--local-window", type=int, default=DEFAULT_LOCAL_WINDOW)
    args = parser.parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if not datasets or args.max_tokens <= 0:
        parser.error("provide at least one dataset and a positive --max-tokens")
    if args.context_length is None:
        args.context_length = args.max_tokens + 512

    from sglang.srt import server_args
    from nebula.integrations.sglang.server_args import PICServerArgs
    if getattr(server_args, "PICServerArgs", None) is not PICServerArgs:
        raise RuntimeError("Install the pinned Nebula-compatible SGLang fork")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    engine = sgl.Engine(
        model_path=args.model_path,
        tp_size=args.tp_size,
        mem_fraction_static=args.mem_fraction_static,
        context_length=args.context_length,
        cuda_graph_backend_prefill="disabled",
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        page_size=1,
        log_level="error",
        trust_remote_code=True,
        pic_algorithm="redknot",
        pic_redknot_profile_enable=True,
        pic_redknot_dense_prefix_layers=args.dense_prefix_layers,
        pic_redknot_sink_size=args.sink_size,
    )
    try:
        engine.collective_rpc("redknot_profile_reset")
        print(f"\n=== running {len(datasets)} calibration texts ===")
        for dataset in datasets:
            print(f"  [{dataset}]")
            text = _build_calibration_text(
                args.data_dir, dataset, args.max_tokens, tokenizer, args.seed
            )
            run_one_text(engine, text, tokenizer)

        print("\n=== classifying accumulated stats ===")
        engine.collective_rpc(
            "redknot_profile_export",
            output_path=args.output,
            target_global_ratio=args.target_global_ratio,
            local_window=args.local_window,
            sink_size=args.sink_size,
            dense_prefix_layers=args.dense_prefix_layers,
        )
        print(f"  wrote {args.output}")
    finally:
        engine.shutdown()

    print(json.dumps(HeadClassConfig.from_json(args.output).summary(), indent=2))


if __name__ == "__main__":
    main()
