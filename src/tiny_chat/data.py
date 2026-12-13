from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .constants import DEFAULT_SYSTEM
from .tokenizer import CharTokenizer


@dataclass(frozen=True, kw_only=True)
class ChatExample:
    system: str
    user: str
    assistant: str

    def full_text(self) -> str:
        return (
            f"<|system|>\n{self.system}\n"
            f"<|user|>\n{self.user}\n"
            f"<|assistant|>\n{self.assistant}\n"
        )

    def prompt_text(self) -> str:
        return f"<|system|>\n{self.system}\n<|user|>\n{self.user}\n<|assistant|>\n"


def load_examples(path: Path) -> list[ChatExample]:
    examples: list[ChatExample] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"line {line_number} must contain a JSON object")
            system = payload.get("system", DEFAULT_SYSTEM)
            user = payload.get("user")
            assistant = payload.get("assistant")
            valid_values = all(
                isinstance(value, str) and value.strip() for value in (system, user, assistant)
            )
            if not valid_values:
                raise ValueError(
                    f"line {line_number} needs non-empty system, user, and assistant strings"
                )
            examples.append(ChatExample(system=system, user=user, assistant=assistant))
    if len(examples) < 2:
        raise ValueError("dataset must contain at least two valid conversations")
    return examples


class ChatDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        *,
        examples: list[ChatExample],
        tokenizer: CharTokenizer,
        block_size: int,
    ) -> None:
        self._items: list[tuple[torch.Tensor, torch.Tensor]] = []
        for example in examples:
            prompt_ids = tokenizer.encode(example.prompt_text(), add_bos=True)
            answer_ids = tokenizer.encode(example.assistant + "\n", add_end=True)
            all_ids = (prompt_ids + answer_ids)[: block_size + 1]
            if len(all_ids) < 3:
                continue
            input_ids = torch.tensor(all_ids[:-1], dtype=torch.long)
            labels = torch.tensor(all_ids[1:], dtype=torch.long)
            masked_through = min(len(prompt_ids) - 1, labels.numel())
            labels[:masked_through] = -100
            self._items.append((input_ids, labels))
        if not self._items:
            raise ValueError("no examples fit within block_size")

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._items[index]


def make_collate_fn(
    *, pad_id: int, block_size: int
) -> Callable[
    [list[tuple[torch.Tensor, torch.Tensor]]], tuple[torch.Tensor, torch.Tensor]
]:
    def collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_length = min(max(item[0].numel() for item in batch), block_size)
        inputs = torch.full((len(batch), max_length), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_length), -100, dtype=torch.long)
        for row, (input_ids, target_ids) in enumerate(batch):
            length = min(input_ids.numel(), max_length)
            inputs[row, :length] = input_ids[:length]
            labels[row, :length] = target_ids[:length]
        return inputs, labels

    return collate
