from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_claw.audit import AuditLog
from local_claw.config import RootGrant
from local_claw.security import WorkspacePolicy
from local_claw.tools import FileTools


class FileToolsTests(unittest.TestCase):
    def test_write_requires_approval_and_read_returns_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            approvals: list[str] = []

            def approve(action: str, _path: Path, _preview: str) -> bool:
                approvals.append(action)
                return True

            tools = FileTools(
                policy=WorkspacePolicy((RootGrant(alias="workspace", path=root),)),
                audit=AuditLog(root / "log.jsonl"),
                approve=approve,
            )
            result = tools.execute(
                "write_file", {"path": "workspace:notes/hello.txt", "content": "你好"}
            )
            self.assertIn("已写入", result)
            self.assertEqual(approvals, ["新建文件"])
            self.assertEqual(
                tools.execute("read_file", {"path": "workspace:notes/hello.txt"}), "你好"
            )

    def test_denied_write_does_not_create_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            tools = FileTools(
                policy=WorkspacePolicy((RootGrant(alias="workspace", path=root),)),
                audit=AuditLog(root / "log.jsonl"),
                approve=lambda _action, _path, _preview: False,
            )
            result = tools.execute(
                "write_file", {"path": "workspace:blocked.txt", "content": "不能写入"}
            )
            self.assertIn("拒绝", result)
            self.assertFalse((root / "blocked.txt").exists())


if __name__ == "__main__":
    unittest.main()
