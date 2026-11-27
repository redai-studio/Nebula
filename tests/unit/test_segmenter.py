import pytest

from nebula.integrations.sglang.serving.segments import split_and_tokenize


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(c) for c in text]


@pytest.mark.parametrize("text, parts, flags", [
    ("system and query", ["system and query"], [False]),
    ("sys<pic>own</pic>padding<pic>other</pic>query",
     ["sys", "own", "padding", "other", "query"], [False, True, False, True, False]),
    ("<pic>own</pic>query", ["own", "query"], [True, False]),
    ("sys<pic>own</pic>", ["sys", "own"], [False, True]),
    ("<pic>a</pic><pic>b</pic>", ["a", "b"], [True, True]),
    ("<pic></pic>", [], []),
    ("", [], []),
])
def test_markup_defines_cacheability_independently_of_position(text, parts, flags):
    tokenizer = FakeTokenizer()
    ids, offsets, cacheable = split_and_tokenize(text, tokenizer)
    assert ids == [token for part in parts for token in tokenizer.encode(part)]
    assert cacheable == flags
    assert [ids[start:end] for start, end in offsets] == [tokenizer.encode(part) for part in parts]
    assert all(end > start for start, end in offsets)


@pytest.mark.parametrize("text", ["<pic>missing close", "stray</pic>", "<pic>a<pic>b</pic></pic>"])
def test_malformed_markup_is_rejected(text):
    with pytest.raises(ValueError, match="PIC"):
        split_and_tokenize(text, FakeTokenizer())
