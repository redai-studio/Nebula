"""Opt-in real-model regressions: PIC_RUN_REDKNOT=1 PIC_MODEL=<DeepSeek-V2-Lite>."""
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('PIC_RUN_REDKNOT') != '1', reason='set PIC_RUN_REDKNOT=1 and PIC_MODEL',
)
A = 'The Amazon River flows through South America into the Atlantic Ocean. ' * 6
B = 'Mount Kilimanjaro is the highest mountain in Africa, in Tanzania. ' * 6
C = 'The Great Barrier Reef is off the coast of Queensland, Australia. ' * 6
QUERY = 'Question: What is the highest mountain in Africa? Reply with only its name. Answer:'


def _generate(engine, **kwargs):
    output = engine.generate(**kwargs, return_logprob=True,
                             sampling_params={'temperature': 0, 'max_new_tokens': 8})
    ids = [entry[1] for entry in output['meta_info']['output_token_logprobs']]
    assert ids, 'engine returned no output tokens'
    return ids


@pytest.mark.parametrize('reuse', [False, True])
def test_redknot_dense_equivalence_and_local_smoke(tmp_path, reuse):
    import sglang as sgl
    from transformers import AutoConfig, AutoTokenizer
    from nebula.algorithms.redknot.head_config import HeadClassConfig
    from nebula.integrations.sglang.serving.segments import split_and_tokenize

    model = os.environ['PIC_MODEL']
    hf = AutoConfig.from_pretrained(model, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    prompt = f"<pic>{A}</pic><pic>{B}</pic><pic>{C}</pic>{QUERY}" if reuse else A + B + QUERY
    ids, _, _ = split_and_tokenize(prompt, tokenizer)
    common = dict(model_path=model, tp_size=int(os.environ.get('PIC_TP', '1')),
                  mem_fraction_static=0.75, context_length=8192, trust_remote_code=True,
                  cuda_graph_backend_prefill='disabled', disable_radix_cache=True,
                  chunked_prefill_size=-1, log_level='error')
    with sgl.Engine(**common) as engine:
        baseline = _generate(engine, input_ids=ids)

    modes = ['dense', 'global', 'local'] if reuse else ['global', 'wide_local', 'sparse_ffn_dense']
    for mode in modes:
        config = HeadClassConfig.from_heuristic(
            num_layers=hf.num_hidden_layers, num_heads=hf.num_attention_heads,
            dense_prefix_layers=hf.num_hidden_layers if mode == 'dense' else (2 if reuse else 0),
            global_head_stride=4 if mode in ('local', 'wide_local') else 1,
            local_window=8192 if mode == 'wide_local' else 512, sink_size=4,
        )
        path = tmp_path / f'{mode}.json'
        config.to_json(str(path))
        options = dict(pic_enable=True, pic_algorithm='redknot', page_size=1,
                       pic_redknot_head_config=str(path))
        if mode == 'sparse_ffn_dense':
            options.update(pic_redknot_sparse_ffn_enable=True,
                           pic_redknot_sparse_ffn_dense_until=0,
                           pic_redknot_sparse_ffn_mass_thresh=1.0,
                           pic_redknot_sparse_ffn_mass_thresh_deep=1.0)
        with sgl.Engine(**common, **options) as engine:
            if reuse:
                _generate(engine, prompt=f"<pic>{A}</pic><pic>{B}</pic>{QUERY}")
            actual = _generate(engine, prompt=prompt) if reuse else _generate(engine, input_ids=ids)
        if mode != 'local':
            assert actual == baseline, mode


@pytest.mark.parametrize('cache_mode', ['radix', 'chunked'])
def test_disabled_pic_ignores_redknot_with_cached_prefix(tmp_path, cache_mode):
    import sglang as sgl
    from transformers import AutoConfig, AutoTokenizer
    from nebula.algorithms.redknot.head_config import HeadClassConfig

    model = os.environ['PIC_MODEL']
    hf = AutoConfig.from_pretrained(model, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    ids = tokenizer.encode(A + B + C + QUERY)
    assert len(ids) > 128
    config = HeadClassConfig.from_heuristic(
        hf.num_hidden_layers, hf.num_attention_heads, dense_prefix_layers=0,
        global_head_stride=3, local_window=8192,
    )
    path = tmp_path / 'wide_local.json'
    config.to_json(str(path))
    common = dict(model_path=model, tp_size=int(os.environ.get('PIC_TP', '1')),
                  mem_fraction_static=0.75, context_length=8192, trust_remote_code=True,
                  cuda_graph_backend_prefill='disabled', disable_radix_cache=cache_mode != 'radix',
                  chunked_prefill_size=128 if cache_mode == 'chunked' else -1,
                  log_level='error')
    outputs = []
    for enabled in (False, True):
        options = dict(pic_enable=False, pic_algorithm='redknot', pic_redknot_enable=True,
                       pic_redknot_head_config=str(path)) if enabled else {}
        with sgl.Engine(**common, **options) as engine:
            if cache_mode == 'radix':
                _generate(engine, input_ids=ids[:-32])
            output = engine.generate(input_ids=ids, return_logprob=True,
                                     sampling_params={'temperature': 0, 'max_new_tokens': 8})
            if cache_mode == 'radix':
                assert output['meta_info']['cached_tokens'] > 0
            outputs.append([entry[1] for entry in output['meta_info']['output_token_logprobs']])
    assert outputs[0] and outputs[1] == outputs[0]
