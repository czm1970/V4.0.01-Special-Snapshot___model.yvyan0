"""Offline chat with explicit source labels and an optional model-only mode."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import torch

from local_claw.controller import _extract_calculation, _safe_calculate
from tiny_chat.constants import DEFAULT_SYSTEM
from tiny_chat.data import ChatExample
from tiny_chat.training import load_model_for_chat

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = (("v403", "V4.0.03"), ("v402", "V4.0.02"), ("full", "V4.0.01"))


def checkpoint(root: Path):
    for suffix, version in VERSIONS:
        folder = root / "checkpoints" / f"tiny-chat-{suffix}"
        for name in ("best.pt", "latest.pt"):
            path = folder / name
            if path.is_file():
                return path, version
    return None


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    text = re.sub(r"(?<=[\u4e00-\u9fff])[\s,]+(?=[\u4e00-\u9fff])", "", text)
    return re.sub(r"\s+", " ", text).rstrip("。!?,. ~…")


@lru_cache(maxsize=1)
def examples() -> dict[str, str]:
    with Path(__file__).with_name("teacher.jsonl").open(encoding="utf-8") as stream:
        rows = (json.loads(line) for line in stream if line.strip())
        return {normalize(row["user"]): row["assistant"] for row in rows}


def calculate(text: str) -> str | None:
    text = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", text)
    for word, sign in (("乘以", "*"), ("除以", "/"), ("加上", "+"), ("减去", "-"),
                       ("乘", "*"), ("加", "+"), ("减", "-")):
        text = text.replace(word, sign)
    expr = _extract_calculation(text.rstrip("="))
    if expr is None:
        return None
    try:
        value = _safe_calculate(expr)
        if isinstance(value, complex) or not math.isfinite(value):
            return "请换一个实数算式。"
        return str(value) if isinstance(value, int) else f"{value:.12g}"
    except ZeroDivisionError:
        return "除数不能为零。"
    except (SyntaxError, ValueError, OverflowError):
        return "请检查算式、括号和数字大小。"


def blocked_tokens(ids: list[int]) -> set[int]:
    """Do not repeat a four-character sequence or triple a single character."""
    banned = set()
    if len(ids) >= 2 and ids[-1] == ids[-2]:
        banned.add(ids[-1])
    if len(ids) >= 4:
        suffix = ids[-3:]
        banned.update(ids[i + 3] for i in range(len(ids) - 3) if ids[i:i + 3] == suffix)
    return banned


@torch.inference_mode()
def generate(model, tokenizer, device, text: str, limit: int = 112) -> str:
    prompt = ChatExample(system=DEFAULT_SYSTEM, user=text, assistant="").prompt_text()
    size = model.config.block_size
    context = tokenizer.encode(prompt, add_bos=True)[-size:]
    answer: list[int] = []
    for _ in range(limit):
        tokens = torch.tensor([(context + answer)[-size:]], device=device)
        logits = model(tokens).logits[0, -1].float()
        banned = blocked_tokens(answer) | {tokenizer.pad_id, tokenizer.bos_id, tokenizer.unk_id}
        if not answer:
            banned.add(tokenizer.end_id)
        logits[list(banned)] = -torch.inf
        if answer:
            recent = list(set(answer[-32:]))
            values = logits[recent]
            logits[recent] = torch.where(values < 0, values * 1.08, values / 1.08)
        top, indexes = torch.topk(logits, min(24, logits.numel()))
        chosen = torch.multinomial(torch.softmax(top / 0.65, dim=0), 1)
        token = indexes[chosen].item()
        if token == tokenizer.end_id:
            break
        answer.append(token)
        if len(answer) >= 60 and tokenizer.tokens[token] in "。！？\n":
            break
    return tokenizer.decode(answer).split("<|", 1)[0].strip()


class Chat:
    def __init__(self, root: Path = ROOT):
        self.root = root
        self.name = ""
        self._weights = None
        self._key = None

    def assist(self, text: str) -> tuple[str, str] | None:
        key = normalize(text)
        if key in {"我叫什么", "我叫什么名字", "我的名字是什么", "你还记得我叫什么吗", "你记得我吗"}:
            return "会话", f"你叫{self.name}。" if self.name else "你可以告诉我希望我怎么称呼你。"
        match = re.fullmatch(r"(?:你好[，, ]*)?(?:我叫|我的名字是|请叫我)\s*([\w·]{1,16})",
                             text.strip().rstrip("。.!！"))
        if match and not match[1].startswith("什么"):
            self.name = match[1]
            return "会话", f"你好，{self.name}！很高兴认识你。"
        if self.name and key in {"你好", "嗨", "早上好"}:
            return "会话", f"{text.strip().rstrip('！!。')}，{self.name}！"
        result = calculate(key)
        if result is not None:
            return "计算", result
        if key in examples():
            return "本地示范", examples()[key]
        return None

    def reply(self, text: str, *, model_only: bool = False) -> tuple[str, str]:
        if not model_only:
            assisted = self.assist(text)
            if assisted:
                return assisted
        found = checkpoint(self.root)
        if not found:
            return "提示", "未找到权重。请将 v403 放在原项目中，或先运行 run_train_full.bat。"
        path, version = found
        key = path, path.stat().st_mtime_ns
        if self._key != key:
            self._weights = load_model_for_chat(path)
            self._key = key
        answer = generate(*self._weights, text)
        return f"模型 {version}", answer or "（本次生成内容为空）"


def main() -> None:
    chat = Chat()
    model_only = False
    print("V4.0.03 辅助聊天 | /model 纯模型 | /auto 辅助 | /clear 清除称呼 | 退出")
    found = checkpoint(ROOT)
    print(f"当前权重：{found[0]}" if found else "当前只有本地示范和计算可用。")
    while True:
        try:
            text = input("你：").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not text:
            continue
        if text.lower() in {"退出", "exit", "quit"}:
            break
        if text in {"/model", "/auto"}:
            model_only = text == "/model"
            print("纯模型模式" if model_only else "辅助模式")
            continue
        if text == "/clear":
            chat.name = ""
            print("称呼已清除。")
            continue
        try:
            label, reply = chat.reply(text, model_only=model_only)
            print(f"{label}：{reply}")
        except (ValueError, OSError, RuntimeError, KeyError, EOFError) as exc:
            print(f"生成失败：{exc}")


if __name__ == "__main__":
    main()
