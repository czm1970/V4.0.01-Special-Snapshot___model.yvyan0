"""Side-by-side answers from the source and selected weights, without assistance."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from tiny_chat.training import load_model_for_chat

from .chat import ROOT, generate
from .train import SEED, run_signature, source_path

QUESTIONS = (
    "你好，很高兴见到你！",
    "你平时喜欢聊些什么？",
    "我考试进步了十分！",
    "你误会我的意思了。",
    "天空看上去为什么是蓝的？",
    "每盒七个球，五盒有几个球？",
)


def answers(path: Path) -> list[str]:
    model, tokenizer, device = load_model_for_chat(path)
    result = []
    for i, question in enumerate(QUESTIONS):
        torch.manual_seed(SEED + i)
        result.append(generate(model, tokenizer, device, question))
    return result


def compare(root: Path = ROOT) -> None:
    source = source_path(root)
    selected = root / "checkpoints/tiny-chat-v403/best.pt"
    if not selected.is_file():
        raise FileNotFoundError("请先运行 v403/train.bat。")
    state = torch.load(selected, weights_only=True, map_location="cpu")
    if state["v403_signature"] != run_signature(root, source):
        raise ValueError("来源权重或语料已更改，无法与本次微调直接对比。")
    step = state["step"]
    del state
    if not step:
        print("当前选用第 0 步，权重和微调前相同。")
        return
    print(f"纯模型对比，使用相同采样设置。来源 {source}，新版第 {step} 步。", flush=True)
    before = answers(source)
    after = answers(selected)
    for question, old, new in zip(QUESTIONS, before, after):
        print(f"\n问题：{question}\n微调前：{old}\n微调后：{new}")


if __name__ == "__main__":
    try:
        compare()
    except (OSError, RuntimeError, ValueError, KeyError, EOFError) as exc:
        sys.exit(f"对比失败：{exc}")
