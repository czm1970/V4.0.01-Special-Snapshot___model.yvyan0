from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .config import TrainConfig
from .constants import DEFAULT_SYSTEM
from .data import ChatExample, load_examples
from .prepare_data import prepare_dataset
from .training import load_model_for_chat, train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tiny-chat", description="从随机权重训练中文聊天小模型"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check", help="检查 PyTorch 和 GPU")

    prepare_parser = subparsers.add_parser("prepare", help="下载并整理5万条中文训练数据")
    prepare_parser.add_argument("--source", type=Path, default=Path("data/raw_alpaca_zh_51k.json"))
    prepare_parser.add_argument("--output", type=Path, default=Path("data/alpaca_zh_50k.jsonl"))
    prepare_parser.add_argument("--limit", type=int, default=50_000)
    prepare_parser.add_argument("--seed", type=int, default=2026)

    train_parser = subparsers.add_parser("train", help="训练或续训模型")
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--steps", type=int, default=300)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--grad-accum", type=int, default=4)
    train_parser.add_argument("--lr", type=float, default=3e-4)
    train_parser.add_argument("--seed", type=int, default=2026)
    train_parser.add_argument("--block-size", type=int, default=256)
    train_parser.add_argument("--eval-interval", type=int, default=50)
    train_parser.add_argument("--save-interval", type=int, default=100)
    train_parser.add_argument("--eval-batches", type=int, default=10)
    train_parser.add_argument("--fresh", action="store_true")

    chat_parser = subparsers.add_parser("chat", help="与已训练模型聊天")
    chat_parser.add_argument("--checkpoint", type=Path, required=True)
    chat_parser.add_argument("--system", default=DEFAULT_SYSTEM)
    chat_parser.add_argument("--max-new-tokens", type=int, default=160)
    chat_parser.add_argument("--temperature", type=float, default=0.8)
    chat_parser.add_argument("--top-k", type=int, default=40)
    return parser


def _check() -> int:
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        properties = torch.cuda.get_device_properties(0)
        print(f"VRAM: {properties.total_memory / 1024**3:.1f} GB")
        return 0
    print("未检测到 CUDA，将只能使用 CPU。请检查 NVIDIA 驱动和 PyTorch 安装版本。")
    return 1


def _train(args: argparse.Namespace) -> int:
    examples = load_examples(args.data)
    train_config = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        seed=args.seed,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        eval_batches=args.eval_batches,
    )
    checkpoint = train(
        examples=examples,
        output_dir=args.output,
        model_config=None,
        train_config=train_config,
        fresh=args.fresh,
        block_size=args.block_size,
    )
    print(f"Training completed: {checkpoint}")
    return 0


def _prepare(args: argparse.Namespace) -> int:
    stats = prepare_dataset(
        source=args.source, output=args.output, limit=args.limit, seed=args.seed
    )
    print(f"Source rows: {stats.source_rows:,}")
    print(f"Accepted rows: {stats.accepted_rows:,}")
    print(f"Duplicates: {stats.duplicate_rows:,}")
    print(f"Rejected rows: {stats.rejected_rows:,}")
    print(f"Prepared: {args.output}")
    return 0


class ChatSession:
    def __init__(self, checkpoint: Path) -> None:
        self.model, self.tokenizer, self.device = load_model_for_chat(checkpoint)

    def reply(self, user_text: str, system: str = DEFAULT_SYSTEM,
              max_new_tokens: int = 160, temperature: float = 0.8, top_k: int = 40) -> str:
        model, tokenizer, device = self.model, self.tokenizer, self.device
        example = ChatExample(system=system, user=user_text, assistant="")
        prompt_ids = tokenizer.encode(example.prompt_text(), add_bos=True)
        prompt = torch.tensor([prompt_ids[-model.config.block_size :]], device=device)
        generated = model.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            end_id=tokenizer.end_id,
            temperature=temperature,
            top_k=top_k,
        )
        new_ids = generated[0, prompt.size(1) :].tolist()
        reply = tokenizer.decode(new_ids).strip()
        return reply


def _chat(args: argparse.Namespace) -> int:
    session = ChatSession(args.checkpoint)
    print(f"模型已载入：{session.device}。输入“退出”结束。")
    while True:
        try:
            user_text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_text.lower() in {"退出", "exit", "quit"}:
            break
        if not user_text:
            continue
        reply = session.reply(user_text, args.system, args.max_new_tokens, args.temperature, args.top_k)
        print(f"模型：{reply or '（没有生成内容）'}")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            result = _check()
        elif args.command == "prepare":
            result = _prepare(args)
        elif args.command == "train":
            result = _train(args)
        else:
            result = _chat(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        result = 1
    raise SystemExit(result)
