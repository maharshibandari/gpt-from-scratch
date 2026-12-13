import numpy as np
import pytest

from gpt.tokenizer import CharTokenizer, train_val_split


def test_round_trip():
    tokenizer = CharTokenizer.from_text("hello world")
    text = "hello world"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_ids_are_stable_and_sorted():
    a = CharTokenizer.from_text("cab")
    b = CharTokenizer.from_text("abcabc")
    assert a.chars == b.chars == ["a", "b", "c"]
    assert a.encode("c")[0] == 2


def test_vocab_size_counts_distinct_characters():
    assert CharTokenizer.from_text("aaabbb").vocab_size == 2


def test_unknown_character_raises():
    tokenizer = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError):
        tokenizer.encode("abz")


def test_save_and_load_round_trip(tmp_path):
    tokenizer = CharTokenizer.from_text("abc")
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    reloaded = CharTokenizer.from_dict(__import__("json").loads(path.read_text()))
    assert reloaded.chars == tokenizer.chars


def test_split_keeps_order_and_sizes():
    ids = np.arange(100)
    train, val = train_val_split(ids, 0.1)
    assert len(train) == 90 and len(val) == 10
    assert train[0] == 0 and val[-1] == 99
