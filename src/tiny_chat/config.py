from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 8
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size < 8:
            raise ValueError("vocab_size must be at least 8")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.block_size < 32:
            raise ValueError("block_size must be at least 32")

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    steps: int = 300
    batch_size: int = 8
    grad_accum: int = 4
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 30
    eval_interval: int = 50
    save_interval: int = 100
    eval_batches: int = 10
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 2026

    def __post_init__(self) -> None:
        for name in ("steps", "batch_size", "grad_accum", "eval_interval", "save_interval"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0.0 < self.learning_rate:
            raise ValueError("learning_rate must be positive")

