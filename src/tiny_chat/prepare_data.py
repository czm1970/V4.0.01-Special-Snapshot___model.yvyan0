from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .constants import DEFAULT_SYSTEM

DATASET_URL = (
    "https://huggingface.co/datasets/hfl/alpaca_zh_51k/resolve/main/"
    "alpaca_data_51k.json"
)
DATASET_SHA256 = "de2853a6f56e361c840eb2675afcd15a8f54aece50afcc6975f61fbe67ad84ca"


@dataclass(frozen=True, kw_only=True)
class PrepareStats:
    source_rows: int
    accepted_rows: int
    duplicate_rows: int
    rejected_rows: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and sha256_file(destination) == DATASET_SHA256:
        print(f"Using verified download: {destination}")
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "tiny-chat-gpt/0.2"})
    print(f"Downloading about 18.7 MB to {destination} ...")
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as file:
        total = int(response.headers.get("Content-Length", "0"))
        downloaded = 0
        while chunk := response.read(1024 * 1024):
            file.write(chunk)
            downloaded += len(chunk)
            if total:
                print(f"  {downloaded * 100 / total:5.1f}%", end="\r")
    print()
    actual_hash = sha256_file(temporary)
    if actual_hash != DATASET_SHA256:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            f"dataset checksum mismatch: expected {DATASET_SHA256}, received {actual_hash}"
        )
    temporary.replace(destination)
    return destination


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return "\n".join(line.rstrip() for line in value.strip().splitlines()).strip()


def convert_records(
    records: Iterable[object],
    *,
    limit: int,
    seed: int,
    max_prompt_chars: int = 220,
    max_answer_chars: int = 340,
) -> tuple[list[dict[str, str]], PrepareStats]:
    if limit < 1:
        raise ValueError("limit must be positive")
    converted: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    source_rows = 0
    duplicate_rows = 0
    rejected_rows = 0
    for record in records:
        source_rows += 1
        if not isinstance(record, dict):
            rejected_rows += 1
            continue
        instruction = _clean_text(record.get("instruction"))
        extra_input = _clean_text(record.get("input"))
        answer = _clean_text(record.get("output"))
        user = instruction if not extra_input else f"{instruction}\n{extra_input}"
        if (
            not user
            or not answer
            or len(user) > max_prompt_chars
            or len(answer) > max_answer_chars
        ):
            rejected_rows += 1
            continue
        key = (user, answer)
        if key in seen:
            duplicate_rows += 1
            continue
        seen.add(key)
        converted.append({"system": DEFAULT_SYSTEM, "user": user, "assistant": answer})
    random.Random(seed).shuffle(converted)
    converted = converted[:limit]
    return converted, PrepareStats(
        source_rows=source_rows,
        accepted_rows=len(converted),
        duplicate_rows=duplicate_rows,
        rejected_rows=rejected_rows,
    )


def prepare_dataset(
    *, source: Path, output: Path, limit: int = 50_000, seed: int = 2026
) -> PrepareStats:
    verified_source = download_dataset(source)
    payload = json.loads(verified_source.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("upstream dataset must contain a JSON array")
    rows, stats = convert_records(payload, limit=limit, seed=seed)
    if len(rows) < min(limit, 10_000):
        raise ValueError(f"too few usable rows after cleaning: {len(rows)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    return stats
