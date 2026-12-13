from __future__ import annotations

import torch

from tiny_chat.config import ModelConfig
from tiny_chat.model import TinyGPT


def test_model_forward_and_generation() -> None:
    torch.manual_seed(7)
    config = ModelConfig(
        vocab_size=16, block_size=32, n_layer=2, n_head=2, n_embd=16, dropout=0.0
    )
    model = TinyGPT(config)
    input_ids = torch.tensor([[2, 4, 5, 6]])
    labels = torch.tensor([[4, 5, 6, 3]])
    output = model(input_ids, labels)
    assert output.logits.shape == (1, 4, 16)
    assert output.loss is not None and torch.isfinite(output.loss)
    generated = model.generate(input_ids, max_new_tokens=3, end_id=3, top_k=4)
    assert input_ids.size(1) <= generated.size(1) <= input_ids.size(1) + 3

