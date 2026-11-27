"""Use a running SGLang server or Dynamo frontend through /v1/completions.

Start the server with the chosen algorithm first (see README.md): --algorithm
labels the expected server configuration; a client cannot change it per request.
The server/tokenizer must use the same model; only <pic>...</pic> spans use PIC.
With --distributed, Dynamo splits the text and scatters its cacheable segments;
no separate client warmup or hand-written segment metadata is needed.
"""
import argparse
import json
from urllib.request import Request, urlopen

from offline import add_prompt_args, build_prompts


def request_payloads(model, prompt, warmups, max_tokens, distributed):
    if not distributed:
        for warmup in warmups:
            yield dict(model=model, prompt=warmup, max_tokens=1, temperature=0,
                       stream=False, ignore_eos=True)
    yield dict(model=model, prompt=prompt, max_tokens=max_tokens, temperature=0, stream=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_prompt_args(parser)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000", help="Server root URL (without /v1).")
    parser.add_argument("--served-model-name", help="Must match the server; defaults to --model-path.")
    parser.add_argument("--distributed", action="store_true", help="Dynamo scatter handles document prefill.")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompt, warmups = build_prompts(tokenizer, args.doc_repeat, args.chat_template_suffix)
    print(f"Expecting server algorithm: {args.algorithm}")
    for payload in request_payloads(args.served_model_name or args.model_path, prompt, warmups,
                                    args.max_new_tokens, args.distributed):
        request = Request(args.base_url.rstrip("/") + "/v1/completions",
                          data=json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=600) as response:
            output = json.load(response)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
