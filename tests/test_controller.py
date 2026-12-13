from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_claw.audit import AuditLog
from local_claw.config import RootGrant
from local_claw.controller import RuleController
from local_claw.security import WorkspacePolicy
from local_claw.tools import FileTools


class RuleControllerTests(unittest.TestCase):
    def build_controller(self, root: Path) -> RuleController:
        policy = WorkspacePolicy((RootGrant(alias="workspace", path=root),))
        tools = FileTools(
            policy=policy,
            audit=AuditLog(root / "audit.jsonl"),
            approve=lambda _action, _path, _preview: True,
        )
        return RuleController(tools=tools, policy=policy)

    def test_natural_conversation_remembers_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            controller = self.build_controller(Path(directory))
            self.assertIn("陈知墨", controller.handle("你好，我叫陈知墨").text)
            self.assertIn("陈知墨", controller.handle("你还记得我叫什么吗").text)

    def test_alternate_self_introduction_remembers_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            controller = self.build_controller(Path(directory))
            controller.handle("我的名字是小墨")
            self.assertIn("小墨", controller.handle("我的名字是什么？").text)

    def test_natural_conversation_handles_mood_and_unknown_question(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            controller = self.build_controller(Path(directory))
            self.assertIn("歇", controller.handle("我今天有点累").text)
            self.assertIn("超出了", controller.handle("火星上哪家餐厅最好？").text)

    def test_safe_arithmetic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            controller = self.build_controller(Path(directory))
            self.assertEqual(controller.handle("帮我算 (25+17)*3").text, "结果是 126")
            self.assertIn("安全", controller.handle("帮我算 2**99").text)

    def test_natural_file_creation_and_reading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            controller = self.build_controller(Path(directory))
            written = controller.handle("在工作区里新建 hello.txt，内容是你好")
            read = controller.handle("读取工作区里的 hello.txt")
            self.assertIn("已写入", written.text)
            self.assertEqual(read.text, "你好")

    def test_natural_directory_listing_and_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            controller = self.build_controller(Path(directory))
            created = controller.handle("在工作区里新建一个叫资料的文件夹")
            listing = controller.handle("帮我看看工作区里有什么")
            self.assertIn("已创建", created.text)
            self.assertIn("资料", listing.text)

    def test_natural_file_search(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "数学作业.txt").write_text("完成", encoding="utf-8")
            controller = self.build_controller(root)
            reply = controller.handle("帮我在工作区里找名字带作业的文件")
            self.assertIn("数学作业.txt", reply.text)


if __name__ == "__main__":
    unittest.main()
