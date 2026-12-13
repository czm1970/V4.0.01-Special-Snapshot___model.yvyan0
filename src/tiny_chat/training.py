from __future__ import annotations

import math
import os
import random
import tempfile
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import TypedDict

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, random_split

from .config import ModelConfig, TrainConfig
from .data import ChatDataset, ChatExample, make_collate_fn
from .model import TinyGPT
from .tokenizer import CharTokenizer


class Checkpoint(TypedDict):
    model_config: dict[str, int | float]
    model_state: dict[str, torch.Tensor]
    optimizer_state: dict[str, object]
    step: int
    best_eval_loss: float


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_tokenizer(examples: list[ChatExample]) -> CharTokenizer:
    role_text = "<|system|><|user|><|assistant|>\n"
    return CharTokenizer.build([role_text, *(example.full_text() for example in examples)])


def _infinite(
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        yield from loader


def _learning_rate(step: int, config: TrainConfig) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(1, config.warmup_steps)
    progress = min(
        1.0,
        (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + cosine * (
        config.learning_rate - config.min_learning_rate
    )


def save_checkpoint_atomic(path: Path, checkpoint: Checkpoint) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


@torch.no_grad()
def evaluate(
    model: TinyGPT,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    batches: int,
) -> float:
    model.eval()
    losses: list[float] = []
    for index, (input_ids, labels) in enumerate(loader):
        if index >= batches:
            break
        output = model(input_ids.to(device), labels.to(device))
        if output.loss is not None:
            losses.append(output.loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else math.inf


def train(
    *,
    examples: list[ChatExample],
    output_dir: Path,
    model_config: ModelConfig | None,
    train_config: TrainConfig,
    fresh: bool,
    block_size: int = 256,
) -> Path:
    seed_everything(train_config.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output_dir / "tokenizer.json"
    latest_path = output_dir / "latest.pt"
    if tokenizer_path.exists() and not fresh:
        tokenizer = CharTokenizer.load(tokenizer_path)
    else:
        tokenizer = build_tokenizer(examples)
        tokenizer.save(tokenizer_path)

    config = model_config or ModelConfig(vocab_size=tokenizer.vocab_size, block_size=block_size)
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("model vocab_size does not match tokenizer")
    dataset = ChatDataset(examples=examples, tokenizer=tokenizer, block_size=config.block_size)
    validation_size = max(1, int(len(dataset) * 0.1))
    training_size = len(dataset) - validation_size
    if training_size < 1:
        raise ValueError("dataset needs more examples for a train/validation split")
    train_dataset, validation_dataset = random_split(
        dataset,
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(train_config.seed),
    )
    collate = make_collate_fn(pad_id=tokenizer.pad_id, block_size=config.block_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(train_config.batch_size, training_size),
        shuffle=True,
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=min(train_config.batch_size, validation_size),
        shuffle=False,
        collate_fn=collate,
    )
    device = choose_device()
    model = TinyGPT(config).to(device)
    optimizer = AdamW(
        model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
    )
    start_step = 0
    best_eval_loss = math.inf
    if latest_path.exists() and not fresh:
        checkpoint: Checkpoint = torch.load(latest_path, map_location=device, weights_only=True)
        saved_config = ModelConfig(**checkpoint["model_config"])
        if saved_config != config:
            raise ValueError("checkpoint model configuration does not match current configuration")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step = int(checkpoint["step"])
        best_eval_loss = float(checkpoint["best_eval_loss"])
        print(f"Resumed from step {start_step}")

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    data_iterator = _infinite(train_loader)
    print(f"Device: {device}")
    print(f"Parameters: {model.parameter_count():,}")
    print(f"Vocabulary: {tokenizer.vocab_size:,}")
    print(f"Train/validation examples: {training_size}/{validation_size}")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for step in range(start_step, train_config.steps):
        learning_rate = _learning_rate(step, train_config)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        accumulated_loss = 0.0
        for _ in range(train_config.grad_accum):
            input_ids, labels = next(data_iterator)
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            amp_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_amp
                else nullcontext()
            )
            with amp_context:
                output = model(input_ids, labels)
                if output.loss is None:
                    raise RuntimeError("model did not return a training loss")
                loss = output.loss / train_config.grad_accum
            scaler.scale(loss).backward()
            accumulated_loss += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        completed_step = step + 1
        if completed_step == 1 or completed_step % 10 == 0:
            print(
                f"step {completed_step:>6}/{train_config.steps} "
                f"loss {accumulated_loss:.4f} lr {learning_rate:.2e}"
            )
        should_evaluate = completed_step % train_config.eval_interval == 0
        is_best = False
        if should_evaluate or completed_step == train_config.steps:
            eval_loss = evaluate(
                model,
                validation_loader,
                device=device,
                batches=train_config.eval_batches,
            )
            is_best = eval_loss < best_eval_loss
            best_eval_loss = min(best_eval_loss, eval_loss)
            print(f"validation loss {eval_loss:.4f} best {best_eval_loss:.4f}")
            if is_best:
                best_checkpoint = Checkpoint(
                    model_config=config.to_dict(),
                    model_state=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    step=completed_step,
                    best_eval_loss=best_eval_loss,
                )
                save_checkpoint_atomic(output_dir / "best.pt", best_checkpoint)
                print(f"Saved {output_dir / 'best.pt'}")
        should_save = completed_step % train_config.save_interval == 0
        if should_save or completed_step == train_config.steps:
            checkpoint = Checkpoint(
                model_config=config.to_dict(),
                model_state=model.state_dict(),
                optimizer_state=optimizer.state_dict(),
                step=completed_step,
                best_eval_loss=best_eval_loss,
            )
            save_checkpoint_atomic(latest_path, checkpoint)
            print(f"Saved {latest_path}")
    return latest_path


def load_model_for_chat(
    checkpoint_path: Path,
) -> tuple[TinyGPT, CharTokenizer, torch.device]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    tokenizer = CharTokenizer.load(checkpoint_path.parent / "tokenizer.json")
    device = choose_device()
    checkpoint: Checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    model = TinyGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, tokenizer, device
