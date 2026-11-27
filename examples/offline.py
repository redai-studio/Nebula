"""Single-instance PIC: warm documents, then compose them with a new question.

HYPIC uses an eight-token seam by default.
Naive uses direct KV reuse and state addition without positional correction.
CacheBlend, A3 and EPIC support MLA and GQA; RedKnot requires DeepSeek MLA.
The engine validates architecture compatibility. These approximate methods
are demonstrated on synthetic text, not benchmarked for accuracy or speed.
"""
import argparse
import json

ALGORITHMS = ("naive", "hypic", "cacheblend", "a3", "epic", "redknot")
SYSTEM = "You are a helpful assistant. Answer only from the supplied documents."
DOCUMENTS = (
    "Document A: The Amazon River flows through South America. ",
    "Document B: Mount Kilimanjaro in Tanzania is the highest mountain in Africa. ",
    "Document C: The Sahara is the largest hot desert on Earth. ",
)
QUERY = "What is the highest mountain in Africa? Reply with only the mountain name."


def positive_int(value):
    from argparse import ArgumentTypeError

    number = int(value)
    if number <= 0:
        raise ArgumentTypeError("must be positive")
    return number


def add_prompt_args(parser):
    parser.add_argument("--model-path", required=True, help="Model/tokenizer directory or Hugging Face ID.")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="hypic",
                        help="PIC algorithm.")
    parser.add_argument("--doc-repeat", type=positive_int, default=32)
    parser.add_argument("--max-new-tokens", type=positive_int, default=32)
    parser.add_argument("--chat-template-suffix", default="",
                        help="Optional text after the chat template; Ring may need a closing </think> block.")


def build_prompts(tokenizer, doc_repeat, suffix=""):
    def chat(documents, query):
        # Keep application markup in text; the engine removes it before tokenization.
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": "".join(f"<pic>{document}</pic>" for document in documents) + query}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) + suffix

    documents = [document * doc_repeat for document in DOCUMENTS]
    prompt = chat(documents, QUERY)
    # Compile each immutable segment independently, exactly as tokenized at reuse.
    return prompt, [f"<pic>{document}</pic>" for document in documents]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_prompt_args(parser)
    parser.add_argument("--tp-size", type=positive_int, default=1)
    parser.add_argument("--mem-fraction-static", type=float, default=0.8)
    parser.add_argument("--context-length", type=positive_int, default=16384)
    parser.add_argument("--rope", action=argparse.BooleanOptionalAction, default=None,
                        help="Override KV positional correction; model RoPE remains enabled.")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--recompute-tokens", type=int,
                        help="Set the algorithm's recompute budget as a token count.")
    budget.add_argument("--recompute-ratio", type=float,
                        help="Set the algorithm's recompute budget as a fraction of eligible tokens.")
    parser.add_argument("--dummy-tokens", type=int, default=None,
                        help="Override the algorithm's dummy count; LegoLink-0 uses 4 with recompute-tokens=0.")
    parser.add_argument("--dummy-content", help="Use complete dummy text, overriding --dummy-tokens, e.g. a system prompt.")
    parser.add_argument("--checkpoint-layers", default=None, help="CacheBlend/A3: 0-based check layer.")
    parser.add_argument("--redknot-head-config", help="RedKnot head JSON; omission uses heuristic defaults, not profiling.")
    return parser.parse_args(argv)


def engine_kwargs(args):
    config = dict(
        model_path=args.model_path, tp_size=args.tp_size,
        mem_fraction_static=args.mem_fraction_static, context_length=args.context_length,
        trust_remote_code=True, log_level="warning", cuda_graph_backend_prefill="disabled",
        page_size=1, chunked_prefill_size=-1,
        pic_algorithm=args.algorithm,
    )
    for field, value in (("pic_rope", args.rope),
                         ("pic_recompute_tokens", args.recompute_tokens),
                         ("pic_recompute_ratio", args.recompute_ratio),
                         ("pic_dummy_tokens", args.dummy_tokens),
                         ("pic_dummy_content", args.dummy_content),
                         ("pic_checkpoint_layers", args.checkpoint_layers)):
        if value is not None:
            config[field] = value
    if args.algorithm == "redknot":
        # RedKnot's local-head cache currently requires pure PIC (no radix reuse).
        config.update(disable_radix_cache=True, pic_redknot_head_config=args.redknot_head_config)
    return config


def main():
    args = parse_args()
    import sglang as sgl
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompt, warmups = build_prompts(tokenizer, args.doc_repeat, args.chat_template_suffix)
    engine = sgl.Engine(**engine_kwargs(args))
    try:
        for warmup in warmups:
            engine.generate(warmup, sampling_params={"temperature": 0, "max_new_tokens": 1, "ignore_eos": True})
        output = engine.generate(prompt, sampling_params={"temperature": 0, "max_new_tokens": args.max_new_tokens})
        print(json.dumps(output, ensure_ascii=False, indent=2))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
