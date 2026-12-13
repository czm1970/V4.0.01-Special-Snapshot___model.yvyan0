"""Optional V4.0.02 training. The original checkpoint directory is read-only."""
from __future__ import annotations

import hashlib
import math
import random
import sys
import tempfile
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split

from tiny_chat.config import ModelConfig
from tiny_chat.data import ChatDataset, ChatExample, load_examples, make_collate_fn
from tiny_chat.model import TinyGPT
from tiny_chat.tokenizer import CharTokenizer
from tiny_chat.training import (
    build_tokenizer, choose_device, evaluate, save_checkpoint_atomic, seed_everything,
)

ROOT = Path(__file__).resolve().parents[1]
EPOCHS = 3
SEED = 2026


def load_data(root: Path, tokenizer: CharTokenizer, block_size: int):
    teacher = load_examples(root / "v402/teacher.jsonl")
    validation = load_examples(root / "v402/validation.jsonl")
    prompts = {e.user.strip() for e in teacher}
    if prompts.intersection(e.user.strip() for e in validation):
        raise ValueError("教师题和验证题重复。")
    for example in teacher + validation:
        if tokenizer.unk_id in tokenizer.encode(example.full_text()):
            raise ValueError(f"教师数据含词表外字符：{example.user}")
        if len(example.full_text()) + 1 > block_size:
            raise ValueError(f"教师数据超过原模型上下文长度：{example.user}")

    original = load_examples(root / "data/alpaca_zh_50k.jsonl")
    if build_tokenizer(original).tokens != tokenizer.tokens:
        raise ValueError("词表与原版中文训练数据不匹配，请使用同一套完整训练文件。")
    # Reproduce the original split before filtering so old validation stays held out.
    n_val = max(1, len(original) // 10)
    train, valid = random_split(
        original, [len(original) - n_val, n_val], generator=torch.Generator().manual_seed(SEED)
    )
    prompts.update(e.user.strip() for e in validation)

    def eligible(rows):
        return [e for e in rows if e.user.strip() not in prompts and len(e.full_text()) + 1 <= block_size]

    old_valid = eligible(valid)[:64]
    excluded = {e.user.strip() for e in old_valid}
    replay = [e for e in eligible(train) if e.user.strip() not in excluded]
    if not old_valid or len(replay) < len(teacher):
        raise ValueError("可用的旧训练或验证样本不足。")
    return teacher, validation, replay, old_valid


def finetune(root: Path, epochs: int = EPOCHS) -> None:
    base = root / "checkpoints/tiny-chat-full"
    output = root / "checkpoints/tiny-chat-v402"
    source = base / "best.pt"
    if not source.exists():
        source = base / "latest.pt"
    if not source.is_file() or not (base / "tokenizer.json").is_file():
        raise FileNotFoundError(f"请把旧版 best.pt 或 latest.pt 及配套 tokenizer.json 放入 {base}")
    if output.resolve() != base.parent.resolve() / output.name:
        raise ValueError("新版输出目录不能是重定向到其他目录的链接。")
    latest, best = output / "latest.pt", output / "best.pt"
    tokenizer = CharTokenizer.load(base / "tokenizer.json")
    digest = hashlib.sha256()
    for path in (
        source,
        base / "tokenizer.json",
        root / "data/alpaca_zh_50k.jsonl",
        root / "v402/teacher.jsonl",
        root / "v402/validation.jsonl",
    ):
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    signature = digest.hexdigest()
    resume = latest.is_file()
    if output.exists():
        if not resume or not best.is_file() or CharTokenizer.load(output / "tokenizer.json") != tokenizer:
            raise ValueError("新版目录不完整，请先备份并移走 tiny-chat-v402 目录后再运行。")
    state = torch.load(latest if resume else source, map_location="cpu", weights_only=True)
    if resume and state.get("signature") != signature:
        raise ValueError("原始权重或语料发生变化，请先备份并移走 tiny-chat-v402 后再微调。")
    config = ModelConfig(**state["model_config"])
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("权重与分词器不匹配。")
    start = state["epoch"] if resume else 0
    print(f"来源 {source.name}，原始步数 {state.get('source_step', state['step'])}，微调轮次 {start}/{epochs}")
    if start >= epochs:
        print("已完成，请运行 v402/chat.bat。")
        return
    seed_everything(SEED)
    device = choose_device()
    model = TinyGPT(config)
    model.load_state_dict(state["model_state"])
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    if resume:
        optimizer.load_state_dict(state["optimizer_state"])
    source_step = state["source_step"] if resume else state["step"]
    step = state["step"] if resume else 0
    teacher, validation, replay, old_valid = load_data(root, tokenizer, config.block_size)
    collate = make_collate_fn(pad_id=tokenizer.pad_id, block_size=config.block_size)

    def loader(rows: list[ChatExample]):
        dataset = ChatDataset(examples=rows, tokenizer=tokenizer, block_size=config.block_size)
        return DataLoader(dataset, batch_size=4, collate_fn=collate)

    new_checks, old_checks = loader(validation), loader(old_valid)

    def scores():
        values = [evaluate(model, batch, device=device, batches=len(batch))
                  for batch in (new_checks, old_checks)]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("验证损失异常，请检查训练数据和权重。")
        print(f"新题 loss {values[0]:.4f}，原语料 loss {values[1]:.4f}", flush=True)
        return values

    print(f"{device}，每轮教师题 {len(teacher)} 条，原语料 {len(teacher)} 条")
    if resume:
        reference = state["reference_loss"]
        best_loss = state["best_eval_loss"]
    else:
        best_loss, reference = scores()
    del state

    def save(folder: Path, epoch: int, improved: bool) -> None:
        weights = dict(
            model_config=config.to_dict(),
            model_state=model.state_dict(),
            epoch=epoch,
            step=step,
            source_step=source_step,
            signature=signature,
            reference_loss=reference,
            best_eval_loss=best_loss,
        )
        if improved:
            save_checkpoint_atomic(folder / "best.pt", weights)
        save_checkpoint_atomic(folder / "latest.pt", dict(weights, optimizer_state=optimizer.state_dict()))

    if not resume:
        # Only expose the new directory once all three initial files exist.
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary)
            tokenizer.save(staging / "tokenizer.json")
            save(staging, 0, True)
            staging.rename(output)
    for epoch in range(start + 1, epochs + 1):
        seed_everything(SEED + epoch)
        rng = random.Random(SEED + epoch)
        rows = teacher + rng.sample(replay, len(teacher))
        rng.shuffle(rows)
        model.train()
        for inputs, labels in loader(rows):
            optimizer.zero_grad(set_to_none=True)
            loss = model(inputs.to(device), labels.to(device)).loss
            if loss is None or not torch.isfinite(loss):
                raise ValueError("训练损失异常，已停止。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step % 10 == 0:
                print(f"epoch {epoch}/{epochs} step {step} loss {loss.item():.4f}", flush=True)
        new_loss, old_loss = scores()
        improved = new_loss < best_loss and old_loss <= reference * 1.03
        if improved:
            best_loss = new_loss
        save(output, epoch, improved)
        print(f"第 {epoch} 轮已保存，" + ("更新 best.pt" if improved else "保留已有 best.pt"))
    print(f"微调完成：{best}")


if __name__ == "__main__":
    try:
        finetune(ROOT)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"微调失败：{exc}")
