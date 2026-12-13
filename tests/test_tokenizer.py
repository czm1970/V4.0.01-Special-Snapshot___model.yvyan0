from __future__ import annotations

from pathlib import Path

import pytest

from tiny_chat.tokenizer import CharTokenizer


def test_tokenizer_round_trip(tmp_path: Path) -> None:
    tokenizer = CharTokenizer.build(["你好，世界", "你好，小模型"])
    encoded = tokenizer.encode("你好，世界", add_bos=True, add_end=True)
    assert tokenizer.decode(encoded) == "你好，世界"
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    assert CharTokenizer.load(path) == tokenizer


def test_unknown_character_uses_unknown_id() -> None:
    tokenizer = CharTokenizer.build(["你好"])
    assert tokenizer.encode("未") == [tokenizer.unk_id]


def test_duplicate_tokens_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        CharTokenizer(tokens=("<|pad|>", "<|unk|>", "<|bos|>", "<|end|>", "你", "你"))

