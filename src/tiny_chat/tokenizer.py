from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SPECIAL_TOKENS = ("<|pad|>", "<|unk|>", "<|bos|>", "<|end|>")


@dataclass(frozen=True, kw_only=True)
class CharTokenizer:
    tokens: tuple[str, ...]
    _token_to_id: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError("special tokens must be the first vocabulary entries")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("vocabulary contains duplicate tokens")
        object.__setattr__(
            self, "_token_to_id", {token: index for index, token in enumerate(self.tokens)}
        )

    @classmethod
    def build(cls, texts: list[str]) -> CharTokenizer:
        chars = sorted({char for text in texts for char in text})
        chars = [char for char in chars if char not in SPECIAL_TOKENS]
        return cls(tokens=(*SPECIAL_TOKENS, *chars))

    @classmethod
    def load(cls, path: Path) -> CharTokenizer:
        payload = json.loads(path.read_text(encoding="utf-8"))
        tokens = payload.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            raise ValueError(f"invalid tokenizer file: {path}")
        return cls(tokens=tuple(tokens))

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    @property
    def bos_id(self) -> int:
        return 2

    @property
    def end_id(self) -> int:
        return 3

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"tokens": self.tokens}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def encode(self, text: str, *, add_bos: bool = False, add_end: bool = False) -> list[int]:
        ids = [self._token_to_id.get(char, self.unk_id) for char in text]
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_end:
            ids.append(self.end_id)
        return ids

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        pieces: list[str] = []
        for index in ids:
            token = self.tokens[index] if 0 <= index < len(self.tokens) else "<|unk|>"
            if skip_special and token in SPECIAL_TOKENS:
                continue
            pieces.append(token)
        return "".join(pieces)
