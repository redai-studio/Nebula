"""Opt-in prefix parity: PIC_RUN_UNICACHE=1 PIC_MODEL=<Qwen3.5 model>.

A one-token prefill commits a radix checkpoint exactly at the prefix boundary.
The final prompt appends a question to that cached prefix. No diagnostic capture
or external benchmark is required.
"""
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('PIC_RUN_UNICACHE') != '1', reason='set PIC_RUN_UNICACHE=1 and PIC_MODEL',
)
DOCUMENT = 'The capital of France is Paris, on the Seine. '
QUESTION = 'What is the capital of France? Reply with only the city name.'


@pytest.mark.parametrize('algorithm', ['hypic', 'naive'])
def test_prefix_reuse_matches_full_recompute(monkeypatch, algorithm):
    import sglang as sgl
    from transformers import AutoTokenizer
    from nebula.integrations.sglang.serving.segments import split_and_tokenize

    model = os.environ['PIC_MODEL']
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    prompt = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': 'Answer from the supplied document.'},
         {'role': 'user', 'content': '<pic>' + DOCUMENT * 4 + '</pic>' + QUESTION}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prompt_ids, spans, _ = split_and_tokenize(prompt, tokenizer)
    prefix_ids = prompt_ids[:spans[-1][0]]
    common = dict(model_path=model, tp_size=int(os.environ.get('PIC_TP', '1')),
                  mem_fraction_static=0.75, context_length=4096, trust_remote_code=True,
                  page_size=1, chunked_prefill_size=-1, disable_overlap_schedule=True,
                  cuda_graph_backend_prefill='disabled', log_level='error',
                  mamba_radix_cache_strategy='no_buffer')
    monkeypatch.delenv('PIC_DISABLE_UNICACHE', raising=False)
    results = {}
    for arm in ['full', 'uni']:
        options = (dict(disable_radix_cache=True) if arm == 'full' else
                   dict(pic_enable=True, pic_algorithm=algorithm))
        with sgl.Engine(**common, **options) as engine:
            if arm != 'full':
                # Prime a full-recompute prefix, not an approximate PIC composition.
                engine.generate(input_ids=prefix_ids, sampling_params={'temperature': 0, 'max_new_tokens': 1})
            output = engine.generate(
                **({'input_ids': prompt_ids} if arm == 'full' else {'prompt': prompt}),
                sampling_params={'temperature': 0, 'max_new_tokens': 8}, return_logprob=True,
            )
            meta = output['meta_info']
            results[arm] = [entry[1] for entry in meta['output_token_logprobs']]
            assert results[arm], arm
            if arm == 'uni':
                assert meta['cached_tokens'] >= len(prefix_ids), 'full radix prefix was not reused'
    assert results['uni'] == results['full']
