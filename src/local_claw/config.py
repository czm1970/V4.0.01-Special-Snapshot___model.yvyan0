from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class RootGrant:
    alias: str
    path: Path


@dataclass(frozen=True, kw_only=True)
class AppConfig:
    roots: tuple[RootGrant, ...]


class ConfigStore:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.path = self.project_root / "config.json"

    def load(self) -> AppConfig:
        workspace = (self.project_root / "workspace").resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        roots: list[RootGrant] = [RootGrant(alias="workspace", path=workspace)]
        if not self.path.exists():
            return AppConfig(roots=tuple(roots))
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return AppConfig(roots=tuple(roots))
        for item in payload.get("roots", []):
            alias = item.get("alias")
            raw_path = item.get("path")
            if not isinstance(alias, str) or not isinstance(raw_path, str):
                continue
            candidate = Path(raw_path).expanduser().resolve()
            if candidate.is_dir() and alias != "workspace":
                roots.append(RootGrant(alias=alias, path=candidate))
        return AppConfig(roots=tuple(roots))

    def save(self, config: AppConfig) -> None:
        payload = {
            "roots": [
                {"alias": grant.alias, "path": str(grant.path)}
                for grant in config.roots
                if grant.alias != "workspace"
            ]
        }
        descriptor, name = tempfile.mkstemp(
            dir=self.path.parent, prefix=".config-", suffix=".tmp", text=True
        )
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


def add_root(config: AppConfig, path: Path) -> AppConfig:
    resolved = path.resolve()
    if any(grant.path == resolved for grant in config.roots):
        return config
    used = {grant.alias for grant in config.roots}
    index = 1
    while f"folder{index}" in used:
        index += 1
    return AppConfig(
        roots=(*config.roots, RootGrant(alias=f"folder{index}", path=resolved))
    )
