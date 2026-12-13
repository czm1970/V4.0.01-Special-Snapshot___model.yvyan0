from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import nn

from .config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.projection = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, channels = hidden.shape
        qkv = self.qkv(hidden)
        query, key, value = qkv.split(channels, dim=2)
        query = query.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        key = key.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        value = value.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        attended = functional.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.projection(attended)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=False),
            nn.Dropout(config.dropout),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.network(hidden)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.n_embd)
        self.feed_forward = FeedForward(config)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden))
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))


@dataclass(frozen=True, kw_only=True)
class ModelOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None


class TinyGPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor | None = None
    ) -> ModelOutput:
        _, length = input_ids.shape
        if length > self.config.block_size:
            raise ValueError(f"sequence length {length} exceeds {self.config.block_size}")
        positions = torch.arange(length, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        hidden = self.dropout(hidden)
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.lm_head(self.final_norm(hidden))
        loss = None
        if labels is not None:
            loss = functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
            )
        return ModelOutput(logits=logits, loss=loss)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        end_id: int,
        temperature: float = 0.8,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self.eval()
        generated = input_ids
        prompt_length = input_ids.size(1)
        for _ in range(max_new_tokens):
            context = generated[:, -self.config.block_size :]
            logits = self(context).logits[:, -1, :].float()
            recent_generated = generated[0, max(prompt_length, generated.size(1) - 64) :]
            for token_id in set(recent_generated.tolist()):
                value = logits[:, token_id]
                logits[:, token_id] = torch.where(
                    value < 0, value * repetition_penalty, value / repetition_penalty
                )
            logits = logits / temperature
            k = min(top_k, logits.size(-1))
            threshold = torch.topk(logits, k).values[:, -1, None]
            logits = torch.where(logits < threshold, torch.full_like(logits, -math.inf), logits)
            probabilities = functional.softmax(logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)
            generated = torch.cat((generated, next_id), dim=1)
            if next_id.item() == end_id:
                break
        return generated
