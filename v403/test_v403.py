import json
from pathlib import Path

import pytest
import torch

from tiny_chat.config import ModelConfig
from tiny_chat.data import load_examples
from tiny_chat.model import TinyGPT
from tiny_chat.training import build_tokenizer
from v403 import chat, train


def test_dialogue_sources(tmp_path):
    session = chat.Chat(tmp_path)
    assert session.reply("你好")[0] == "本地示范"
    assert session.reply("你好，你是谁？")[1].startswith("我是 Model.4")
    assert session.reply("15乘以8等于多少？") == ("计算", "120")
    assert session.reply("3除以0") == ("计算", "除数不能为零。")
    assert session.reply("你好，我叫小云")[0] == "会话"
    assert "小云" in session.reply("我叫什么？")[1]
    assert "小云" not in chat.Chat(tmp_path).reply("我叫什么？")[1]
    assert session.reply("你好", model_only=True)[0] == "提示"
    assert session.reply("写入 test.txt :: 演示")[0] == "提示"
    assert not (tmp_path / "test.txt").exists()


def test_repeat_constraint():
    assert chat.blocked_tokens([1, 2, 3]) == set()
    assert chat.blocked_tokens([3, 3]) == {3}
    assert chat.blocked_tokens([1, 2, 3, 4, 1, 2, 3]) == {4}
    assert chat.blocked_tokens([1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3]) == {4, 5}


def test_corpus_compatible_with_full_vocabulary():
    root = Path(__file__).resolve().parents[1]
    tokenizer = build_tokenizer(load_examples(root / "data/alpaca_zh_50k.jsonl"))
    new, focus, held, old, old_held = train.training_data(root, tokenizer, 384)
    assert len(new) == len(chat.examples()) == 10000
    assert len(focus) == 310 and len(held) == 240
    questions = {chat.normalize(row.user) for row in new + old}
    assert questions.isdisjoint(chat.normalize(row.user) for row in held + old_held)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        train.train(tmp_path)
    assert not (tmp_path / "checkpoints").exists()


def test_resume_after_interruption(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train, "SAVE_INTERVAL", 1)
    base = tmp_path / "checkpoints/tiny-chat-v402"
    out = tmp_path / "checkpoints/tiny-chat-v403"
    base.mkdir(parents=True)
    for path, prefix, count in [("data/alpaca_zh_50k", 0, 60), ("v403/teacher", 1, 8),
                                ("v403/validation", 2, 3)]:
        file = tmp_path / (path + ".jsonl")
        file.parent.mkdir(exist_ok=True)
        rows = [json.dumps({"user": f"问题{prefix}{i}", "assistant": "回答"}) for i in range(count)]
        file.write_text("\n".join(rows), encoding="utf-8")
    tokenizer = build_tokenizer(load_examples(tmp_path / "data/alpaca_zh_50k.jsonl"))
    tokenizer.save(base / "tokenizer.json")
    config = ModelConfig(vocab_size=tokenizer.vocab_size, n_layer=1, n_head=1, n_embd=16)
    model = TinyGPT(config)
    torch.save(dict(model_config=config.to_dict(), model_state=model.state_dict(), step=147),
               base / "best.pt")
    original = train.signature(sorted(base.iterdir()))
    save = train.save_checkpoint_atomic

    def interrupt(path, state):
        save(path, state)
        if state["step"] == 2:
            raise KeyboardInterrupt

    with monkeypatch.context() as overrides:
        overrides.setattr(train, "save_checkpoint_atomic", interrupt)
        with pytest.raises(KeyboardInterrupt):
            train.train(tmp_path)
    assert torch.load(out / "latest.pt", weights_only=True)["step"] == 2
    assert torch.equal(torch.load(out / "best.pt", weights_only=True)["model_state"]["lm_head.weight"],
                       model.lm_head.weight)
    train.train(tmp_path)
    latest = torch.load(out / "latest.pt", weights_only=True)
    assert latest["step"] == 2 * latest["steps_per_epoch"]
    assert train.signature(sorted(base.iterdir())) == original
    assert chat.checkpoint(tmp_path) == (out / "best.pt", "V4.0.03")
    assert chat.Chat(tmp_path).reply("你好", model_only=True)[0] == "模型 V4.0.03"
    before = train.signature(sorted(out.iterdir()))
    train.train(tmp_path)
    assert train.signature(sorted(out.iterdir())) == before
    (tmp_path / "v403/teacher.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="已更改"):
        train.train(tmp_path)


def test_comparison_prompts():
    from v403.compare import QUESTIONS

    root = Path(__file__).resolve().parents[1]
    validation = load_examples(root / "v403/validation.jsonl")
    assert set(QUESTIONS) <= {row.user for row in validation}
    prompts = {chat.normalize(q) for q in QUESTIONS}
    for filename in ("v402/teacher.jsonl", "v403/teacher.jsonl", "data/alpaca_zh_50k.jsonl"):
        assert prompts.isdisjoint(chat.normalize(row.user) for row in load_examples(root / filename))
