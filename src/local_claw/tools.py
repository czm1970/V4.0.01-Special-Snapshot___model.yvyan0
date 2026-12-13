from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from .audit import AuditLog
from .security import WorkspacePolicy

ApprovalCallback = Callable[[str, Path, str], bool]

TEXT_EXTENSIONS = {
    ".bat", ".c", ".cc", ".cpp", ".css", ".csv", ".h", ".hpp", ".html",
    ".ini", ".java", ".js", ".json", ".jsonl", ".md", ".ps1", ".py",
    ".rst", ".toml", ".ts", ".tsv", ".txt", ".xml", ".yaml", ".yml",
}
MAX_READ_BYTES = 512 * 1024
MAX_WRITE_BYTES = 2 * 1024 * 1024


class FileTools:
    def __init__(
        self,
        *,
        policy: WorkspacePolicy,
        audit: AuditLog,
        approve: ApprovalCallback,
    ) -> None:
        self.policy = policy
        self.audit = audit
        self.approve = approve

    def execute(self, name: str, arguments: dict[str, object]) -> str:
        handlers = {
            "list_directory": self.list_directory,
            "read_file": self.read_file,
            "search_files": self.search_files,
            "create_directory": self.create_directory,
            "write_file": self.write_file,
            "replace_text": self.replace_text,
        }
        handler = handlers.get(name)
        if handler is None:
            return f"工具错误：不存在工具 {name}"
        try:
            return handler(arguments)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError, ValueError) as exc:
            return f"工具错误：{exc}"
        except OSError as exc:
            return f"文件系统错误：{exc}"

    def list_directory(self, arguments: dict[str, object]) -> str:
        virtual = _required_string(arguments, "path")
        path = self.policy.resolve(virtual, must_exist=True)
        if not path.is_dir():
            raise NotADirectoryError(virtual)
        entries = sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
        lines = [
            f"[目录] {item.name}"
            if item.is_dir()
            else f"[文件] {item.name} ({item.stat().st_size} bytes)"
            for item in entries[:200]
        ]
        if len(entries) > 200:
            lines.append(f"……还有 {len(entries) - 200} 项未显示")
        return "\n".join(lines) if lines else "目录为空"

    def read_file(self, arguments: dict[str, object]) -> str:
        virtual = _required_string(arguments, "path")
        path = self.policy.resolve(virtual, must_exist=True)
        if not path.is_file():
            raise IsADirectoryError(virtual)
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            raise ValueError("V4.0.01 只读取已知文本格式")
        size = path.stat().st_size
        if size > MAX_READ_BYTES:
            raise ValueError(f"文件超过读取上限 {MAX_READ_BYTES} bytes")
        return path.read_text(encoding="utf-8", errors="replace")

    def search_files(self, arguments: dict[str, object]) -> str:
        virtual = _required_string(arguments, "path")
        query = _required_string(arguments, "query").lower()
        root = self.policy.resolve(virtual, must_exist=True)
        if not root.is_dir():
            raise NotADirectoryError(virtual)
        results: list[str] = []
        for current, directories, files in os.walk(root, followlinks=False):
            directories[:] = [name for name in directories if not name.startswith(".")]
            for name in (*directories, *files):
                if query in name.lower():
                    results.append(str(Path(current, name).relative_to(root)))
                    if len(results) >= 100:
                        return "\n".join(results) + "\n……结果已截断"
        return "\n".join(results) if results else "没有找到匹配文件"

    def create_directory(self, arguments: dict[str, object]) -> str:
        virtual = _required_string(arguments, "path")
        path = self.policy.resolve(virtual)
        if path.exists():
            return "目录已经存在" if path.is_dir() else "工具错误：同名文件已存在"
        if not self.approve("新建文件夹", path, ""):
            self.audit.record(action="create_directory", path=path, status="denied")
            return "用户拒绝了新建文件夹"
        path.mkdir(parents=True, exist_ok=False)
        self.audit.record(action="create_directory", path=path, status="approved")
        return f"已创建目录：{virtual}"

    def write_file(self, arguments: dict[str, object]) -> str:
        virtual = _required_string(arguments, "path")
        content = _required_string(arguments, "content", allow_empty=True)
        encoded = content.encode("utf-8")
        if len(encoded) > MAX_WRITE_BYTES:
            raise ValueError(f"写入内容超过上限 {MAX_WRITE_BYTES} bytes")
        path = self.policy.resolve(virtual)
        action = "覆盖文件" if path.exists() else "新建文件"
        preview = content[:1000]
        if not self.approve(action, path, preview):
            self.audit.record(action="write_file", path=path, status="denied")
            return f"用户拒绝了{action}"
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_text_atomic(path, content)
        self.audit.record(action="write_file", path=path, status="approved", detail=preview)
        return f"已写入：{virtual}"

    def replace_text(self, arguments: dict[str, object]) -> str:
        virtual = _required_string(arguments, "path")
        old = _required_string(arguments, "old")
        new = _required_string(arguments, "new", allow_empty=True)
        path = self.policy.resolve(virtual, must_exist=True)
        if path.stat().st_size > MAX_READ_BYTES:
            raise ValueError("文件太大，不能执行文本替换")
        text = path.read_text(encoding="utf-8", errors="strict")
        count = text.count(old)
        if count != 1:
            raise ValueError(f"old 必须在文件中恰好出现一次，实际出现 {count} 次")
        detail = f"把：\n{old[:500]}\n\n替换为：\n{new[:500]}"
        if not self.approve("修改文件", path, detail):
            self.audit.record(action="replace_text", path=path, status="denied")
            return "用户拒绝了修改文件"
        _write_text_atomic(path, text.replace(old, new, 1))
        self.audit.record(action="replace_text", path=path, status="approved", detail=detail)
        return f"已修改：{virtual}"


def _required_string(
    arguments: dict[str, object], key: str, *, allow_empty: bool = False
) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ValueError(f"参数 {key} 必须是字符串")
    return value


def _write_text_atomic(path: Path, content: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}-", suffix=".tmp", text=True
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
