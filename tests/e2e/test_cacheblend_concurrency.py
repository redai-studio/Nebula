"""Opt-in concurrent-request parity: PIC_RUN_CACHEBLEND=1 PIC_MODEL=<model> PIC_TP=<size>.

Each arm starts with the same primed cache; the fresh request is never primed.
Exact token parity uses SGLang's deterministic inference mode. Async submission
is followed by an explicit batch to cover both serving forms.
"""
import asyncio
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('PIC_RUN_CACHEBLEND') != '1', reason='set PIC_RUN_CACHEBLEND=1 and PIC_MODEL',
)
DOCS = [
    'Mount Kilimanjaro is the highest mountain in Africa, in Tanzania. ' * 8,
    'The Sahara is the largest hot desert on Earth, covering much of North Africa. ' * 8,
    'The Great Lakes are in North America, on the Canada-United States border. ' * 8,
]
QUESTIONS = ['Name the highest mountain in Africa.', 'Name the largest hot desert.',
             'On which continent are the Great Lakes?']


@pytest.mark.parametrize('algorithm', ['cacheblend', 'a3'])
def test_concurrent_requests_match_serial(algorithm):
    import sglang as sgl

    params = {'temperature': 0, 'max_new_tokens': 16}
    prompts = [f'<pic>{doc}</pic>{question} Answer:' for doc, question in zip(DOCS, QUESTIONS)]
    with sgl.Engine(
        model_path=os.environ['PIC_MODEL'], tp_size=int(os.environ.get('PIC_TP', '1')),
        mem_fraction_static=0.75, context_length=16384, trust_remote_code=True,
        cuda_graph_backend_prefill='disabled', disable_radix_cache=True,
        enable_deterministic_inference=True,
        chunked_prefill_size=-1, log_level='error', pic_enable=True,
        page_size=1,
        max_running_requests=64, pic_algorithm=algorithm,
        pic_checkpoint_layers='1', pic_recompute_ratio=0.15,
    ) as engine:
        def prime():
            assert engine.flush_cache(), 'cache flush failed'
            for doc in DOCS[:2]:
                engine.generate(f'<pic>{doc}</pic>Warmup.',
                                sampling_params={'temperature': 0, 'max_new_tokens': 1})

        def token_ids(output):
            ids = [entry[1] for entry in output['meta_info']['output_token_logprobs']]
            assert ids, 'engine returned no output tokens'
            return ids

        prime()
        expected = [token_ids(engine.generate(p, sampling_params=params, return_logprob=True))
                    for p in prompts]
        for order in [(0, 1), (0, 2), (1, 2, 0)]:
            prime()

            async def gather():
                return await asyncio.gather(*[
                    engine.async_generate(prompts[i], sampling_params=params, return_logprob=True)
                    for i in order
                ])

            outputs = engine.loop.run_until_complete(gather())
            for i, output in zip(order, outputs):
                assert token_ids(output) == expected[i]

        prime()
        order = (1, 2, 0)
        outputs = engine.generate([prompts[i] for i in order],
                                  sampling_params=params, return_logprob=True)
        for i, output in zip(order, outputs):
            assert token_ids(output) == expected[i]
