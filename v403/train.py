"""Continue a V4 model in its own directory. Run from the repository root."""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import torch
from filelock import FileLock, Timeout
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split

from tiny_chat.config import ModelConfig
from tiny_chat.data import ChatDataset, load_examples, make_collate_fn
from tiny_chat.model import TinyGPT
from tiny_chat.tokenizer import CharTokenizer
from tiny_chat.training import (
    build_tokenizer, choose_device, evaluate, save_checkpoint_atomic, seed_everything,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
BATCH = 8
EPOCHS = 2
SAVE_INTERVAL = 100
EVAL_INTERVAL = 500
REPLAY_SIZE = 3000


def source_path(root: Path) -> Path:
    for folder in ("tiny-chat-v402", "tiny-chat-full"):
        base = root / "checkpoints" / folder
        for name in ("best.pt", "latest.pt"):
            path = base / name
            if path.is_file():
                if not (base / "tokenizer.json").is_file():
                    raise FileNotFoundError(f"{base} 缺少配套的 tokenizer.json。")
                return path
    raise FileNotFoundError("请把 v403 放到有旧权重的项目根目录，与 4_start.bat 并列。")


def signature(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def run_signature(root: Path, source: Path) -> str:
    return signature([
        source, source.with_name("tokenizer.json"), root / "data/alpaca_zh_50k.jsonl",
        root / "v403/teacher.jsonl", root / "v403/validation.jsonl",
    ])


def training_data(root: Path, tokenizer: CharTokenizer, size: int):
    teacher_file = root / "v403/teacher.jsonl"
    teacher = load_examples(teacher_file)
    validation = load_examples(root / "v403/validation.jsonl")
    with teacher_file.open(encoding="utf-8") as stream:
        categories = [json.loads(line).get("category") for line in stream if line.strip()]
    focus = [i for i, category in enumerate(categories) if category == "对话"]
    prompts = set()
    for row in teacher + validation:
        key = row.user.strip().casefold()
        if key in prompts:
            raise ValueError(f"发现重复问题：{row.user}")
        prompts.add(key)
        text = row.full_text()
        if tokenizer.unk_id in tokenizer.encode(text) or len(text) + 1 > size:
            raise ValueError(f"样本包含词表外字符或超长：{row.user}")

    old = load_examples(root / "data/alpaca_zh_50k.jsonl")
    if build_tokenizer(old) != tokenizer:
        raise ValueError("旧词表和原版中文数据不匹配，请检查权重目录。")
    # Keep the original V4 training/validation boundary before filtering.
    n_val = max(1, len(old) // 10)
    train, valid = random_split(
        old, [len(old) - n_val, n_val], generator=torch.Generator().manual_seed(SEED)
    )

    def eligible(rows):
        return [r for r in rows if r.user.strip().casefold() not in prompts
                and len(r.full_text()) + 1 <= size]

    old_checks = eligible(valid)[:64]
    prompts.update(r.user.strip().casefold() for r in old_checks)
    replay = eligible(train)
    if not replay or not old_checks:
        raise ValueError("原语料中缺少可用的训练或验证数据。")
    return teacher, focus, validation, replay, old_checks


def train(root: Path = ROOT, *, epochs: int = EPOCHS) -> None:
    source = source_path(root)
    directory = root / "checkpoints"
    output = directory / "tiny-chat-v403"
    if output.resolve() != directory.resolve() / output.name:
        raise ValueError("请使用独立的 tiny-chat-v403 目录。")
    with FileLock(str(directory / ".v403.lock"), timeout=0):
        _fit(root, source, output, epochs)


def _fit(root: Path, source: Path, output: Path, epochs: int) -> None:
    tokenizer_file = source.with_name("tokenizer.json")
    tokenizer = CharTokenizer.load(tokenizer_file)
    run_id = run_signature(root, source)
    latest = output / "latest.pt"
    best = output / "best.pt"
    resume = output.exists()
    if resume and (not latest.is_file() or CharTokenizer.load(output / "tokenizer.json") != tokenizer):
        raise ValueError("新版目录不完整。请先备份并移走 tiny-chat-v403 后再试。")
    state = torch.load(latest if resume else source, map_location="cpu", weights_only=True)
    if resume and state.get("v403_signature") != run_id:
        raise ValueError("旧权重或语料已更改。请先备份并移走 tiny-chat-v403 后再试。")
    config = ModelConfig(**state["model_config"])
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("模型与词表不匹配。")
    step = state["step"] if resume else 0
    print(f"来源 {source}，V4.0.03 已完成 {step} 步。", flush=True)
    if resume:
        # A power loss between replacing latest and best can leave best one update behind.
        selected = torch.load(best, map_location="cpu", weights_only=True) if best.exists() else {}
        if selected.get("step") != state["best_step"] or selected.get("v403_signature") != run_id:
            if state["best_step"] != step:
                raise ValueError("请从备份恢复 tiny-chat-v403/best.pt。")
            save_checkpoint_atomic(best, {k: v for k, v in state.items() if k != "optimizer_state"})
        del selected
    if resume and step >= state["steps_per_epoch"] * epochs:
        print("训练已完成，请运行 v403/chat.bat。")
        return
    device = choose_device()
    seed_everything(SEED)
    model = TinyGPT(config)
    model.load_state_dict(state["model_state"])
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    if resume:
        optimizer.load_state_dict(state["optimizer_state"])
    teacher, focus, validation, replay, old_checks = training_data(root, tokenizer, config.block_size)
    # Ensure short conversational prompts have weight alongside the longer examples.
    focused = teacher + [teacher[i] for i in focus] * 6
    replay_size = min(REPLAY_SIZE, len(replay))
    batches = math.ceil((len(focused) + replay_size) / BATCH)
    if resume and batches != state["steps_per_epoch"]:
        raise ValueError("批次配置已改变，请恢复原版微调设置。")
    collate = make_collate_fn(pad_id=tokenizer.pad_id, block_size=config.block_size)

    def dataset(rows):
        return ChatDataset(examples=rows, tokenizer=tokenizer, block_size=config.block_size)

    checks = [DataLoader(dataset(rows), batch_size=BATCH, collate_fn=collate)
              for rows in (validation, old_checks)]

    def scores():
        new, old = [evaluate(model, loader, device=device, batches=len(loader)) for loader in checks]
        if not math.isfinite(new) or not math.isfinite(old):
            raise ValueError("验证损失异常，停止训练。")
        print(f"新题 loss {new:.4f}，旧题 loss {old:.4f}", flush=True)
        return new, old

    if resume:
        best_loss = state["best_eval_loss"]
        best_step = state["best_step"]
        baseline = state["reference_loss"]
    else:
        best_loss, baseline = scores()
        best_step = 0
    del state

    def save(folder: Path) -> None:
        weights = dict(
            model_config=config.to_dict(), model_state=model.state_dict(), step=step,
            v403_signature=run_id, best_step=best_step, best_eval_loss=best_loss,
            reference_loss=baseline, steps_per_epoch=batches,
        )
        save_checkpoint_atomic(folder / "latest.pt", dict(weights, optimizer_state=optimizer.state_dict()))
        if step == best_step:
            save_checkpoint_atomic(folder / "best.pt", weights)

    if not resume:
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            staging = Path(tmp)
            tokenizer.save(staging / "tokenizer.json")
            save(staging)
            staging.rename(output)

    print(f"{device} | 新题 {len(teacher)}，每轮回放 {replay_size}，共 {epochs * batches} 步")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(step // batches, epochs):
        rng = random.Random(SEED + epoch)
        rows = focused + rng.sample(replay, replay_size)
        rng.shuffle(rows)
        data = dataset(rows)
        model.train()
        for offset in range((step % batches) * BATCH, len(data), BATCH):
            # A reproducible dropout seed allows exact CPU continuation after interruption.
            torch.manual_seed(SEED + step)
            x, y = collate([data[j] for j in range(offset, min(offset + BATCH, len(data)))])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = model(x.to(device), y.to(device)).loss
            if loss is None or not torch.isfinite(loss):
                raise ValueError("训练损失异常，已停止。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step == 1 or step % 25 == 0:
                print(f"step {step}/{epochs * batches} loss {loss.item():.4f}", flush=True)
            check = step % EVAL_INTERVAL == 0 or step % batches == 0
            if check:
                current, old = scores()
                if current < best_loss and old <= baseline * 1.03:
                    best_step, best_loss = step, current
            if check or step % SAVE_INTERVAL == 0:
                save(output)
                print(f"已保存第 {step} 步，选用第 {best_step} 步。", flush=True)
    if best_step == 0:
        print("没有通过新旧两组验证的改进，best.pt 仍为原始权重。")
    print(f"微调完成：{best}")


if __name__ == "__main__":
    try:
        train()
    except Timeout:
        sys.exit("已有 V4.0.03 训练正在运行。")
    except (OSError, RuntimeError, ValueError, KeyError, EOFError) as exc:
        sys.exit(f"微调失败：{exc}")
