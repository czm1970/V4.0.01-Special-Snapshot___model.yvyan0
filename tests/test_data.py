from __future__ import annotations

from pathlib import Path

import pytest

from tiny_chat.data import ChatDataset, load_examples, make_collate_fn
from tiny_chat.training import build_tokenizer


def test_load_and_mask_assistant_only(tmp_path: Path) -> None:
    data_path = tmp_path / "chat.jsonl"
    data_path.write_text(
        '{"system":"助手","user":"你好","assistant":"你好呀"}\n'
        '{"system":"助手","user":"再见","assistant":"再见"}\n',
        encoding="utf-8",
    )
    examples = load_examples(data_path)
    tokenizer = build_tokenizer(examples)
    dataset = ChatDataset(examples=examples, tokenizer=tokenizer, block_size=128)
    input_ids, labels = dataset[0]
    prompt_length = len(tokenizer.encode(examples[0].prompt_text(), add_bos=True))
    assert labels[: prompt_length - 1].tolist() == [-100] * (prompt_length - 1)
    assert any(label != -100 for label in labels.tolist())
    inputs, batch_labels = make_collate_fn(pad_id=tokenizer.pad_id, block_size=128)(
        [dataset[0], dataset[1]]
    )
    assert inputs.shape == batch_labels.shape


def test_invalid_json_reports_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("not-json\n{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_examples(path)

