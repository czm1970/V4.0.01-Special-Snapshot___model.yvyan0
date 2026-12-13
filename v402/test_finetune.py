import pytest
import torch

from tiny_chat.config import ModelConfig
from tiny_chat.data import load_examples
from tiny_chat.model import TinyGPT
from tiny_chat.training import build_tokenizer, load_model_for_chat
from v402.finetune import finetune


def test_missing_weights_never_starts_from_scratch(tmp_path):
    with pytest.raises(FileNotFoundError):
        finetune(tmp_path)
    assert not (tmp_path / "checkpoints").exists()


def test_finetune_preserves_base_and_can_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base = tmp_path / "checkpoints/tiny-chat-full"
    output = tmp_path / "checkpoints/tiny-chat-v402"
    base.mkdir(parents=True)
    for name, count in (("data/alpaca_zh_50k", 60), ("v402/teacher", 4), ("v402/validation", 2)):
        path = tmp_path / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)
        prefix = {"data/alpaca_zh_50k": "0", "v402/teacher": "1", "v402/validation": "2"}[name]
        rows = ['{"user":"问题%s%d","assistant":"回答"}' % (prefix, i) for i in range(count)]
        path.write_text("\n".join(rows), encoding="utf-8")

    tokenizer = build_tokenizer(load_examples(tmp_path / "data/alpaca_zh_50k.jsonl"))
    tokenizer.save(base / "tokenizer.json")
    config = ModelConfig(vocab_size=tokenizer.vocab_size, n_layer=1, n_head=1, n_embd=8)
    model = TinyGPT(config)
    torch.save(dict(model_config=config.to_dict(), model_state=model.state_dict(), step=6000),
               base / "best.pt")
    (base / "latest.pt").write_bytes(b"must prefer best")
    before = {p.name: p.read_bytes() for p in base.iterdir()}
    finetune(tmp_path, epochs=1)
    state = torch.load(output / "latest.pt", weights_only=True)
    assert state["source_step"] == 6000 and state["step"] == 2
    assert torch.allclose(state["model_state"]["token_embedding.weight"],
                          model.token_embedding.weight, atol=0.0001)
    finetune(tmp_path, epochs=2)
    assert torch.load(output / "latest.pt", weights_only=True)["step"] == 4
    assert load_model_for_chat(output / "best.pt")[1] == tokenizer
    assert {p.name: p.read_bytes() for p in base.iterdir()} == before
    (tmp_path / "v402/teacher.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="变化"):
        finetune(tmp_path)
