from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

from .config import RootGrant


class PathDeniedError(ValueError):
    pass


class WorkspacePolicy:
    def __init__(self, roots: tuple[RootGrant, ...]) -> None:
        self._roots = {grant.alias: grant.path.resolve() for grant in roots}

    @property
    def roots(self) -> dict[str, Path]:
        return dict(self._roots)

    def resolve(self, virtual_path: str, *, must_exist: bool = False) -> Path:
        if not isinstance(virtual_path, str) or not virtual_path.strip():
            raise PathDeniedError("路径不能为空")
        cleaned = virtual_path.strip().replace("\\", "/")
        if ":" in cleaned:
            alias, relative_text = cleaned.split(":", 1)
        else:
            alias, relative_text = "workspace", cleaned
        if alias not in self._roots:
            raise PathDeniedError(f"未授权的根目录：{alias}")
        relative_text = relative_text.lstrip("/") or "."
        relative = PurePosixPath(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise PathDeniedError("路径包含越界部分")
        if any(part in {"", "."} for part in relative.parts if part != "."):
            raise PathDeniedError("路径格式无效")
        root = self._roots[alias]
        candidate = (root / Path(*relative.parts)).resolve(strict=False)
        try:
            common = Path(os.path.commonpath((root, candidate)))
        except ValueError as exc:
            raise PathDeniedError("路径不在授权范围") from exc
        if common != root:
            raise PathDeniedError("路径越过了授权目录")
        if must_exist and not candidate.exists():
            raise FileNotFoundError(f"文件不存在：{virtual_path}")
        return candidate

    def describe(self) -> str:
        return "\n".join(f"- {alias}: {path}" for alias, path in self._roots.items())

