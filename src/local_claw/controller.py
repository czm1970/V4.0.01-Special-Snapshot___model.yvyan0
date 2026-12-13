from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath
from typing import Callable

from .security import WorkspacePolicy
from .tools import FileTools


HELP = """你可以直接用自然语言和我说话，例如：
你好，我叫陈知墨
你还记得我叫什么吗
我今天有点累
讲个笑话
帮我算 (25+17)*3
现在几点了

也可以自然地处理文件：
帮我看看工作区里有什么
读取工作区里的 README.txt
在工作区里新建一个叫资料的文件夹
在工作区里新建 hello.txt，内容是你好
帮我在工作区里找名字带作业的文件

我使用传统句式分析，不使用任何大模型。新建和修改文件前一定会弹窗确认。"""


@dataclass(frozen=True, kw_only=True)
class CommandReply:
    text: str


BinaryOperation = Callable[[int | float, int | float], int | float]
_BINARY_OPERATIONS: dict[type[ast.operator], BinaryOperation] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


class RuleController:
    def __init__(self, *, tools: FileTools, policy: WorkspacePolicy) -> None:
        self.tools = tools
        self.policy = policy
        self.user_name: str | None = None
        self.joke_index = 0

    def handle(self, raw_text: str) -> CommandReply:
        text = raw_text.strip()
        if not text:
            return CommandReply(text="你还没有输入内容呢。")

        file_reply = self._handle_file_request(text)
        if file_reply is not None:
            return file_reply

        if any(
            phrase in text
            for phrase in ("我叫什么", "我的名字是什么", "你记得我的名字", "记得我吗")
        ):
            if self.user_name:
                return CommandReply(text=f"当然记得，你叫{self.user_name}。")
            return CommandReply(text="你还没告诉我名字。你可以说：我叫陈知墨。")
        name_match = re.search(r"(?:我叫|我的名字是|叫我)\s*([\u4e00-\u9fffA-Za-z0-9_]{1,20})", text)
        if name_match:
            self.user_name = name_match.group(1)
            return CommandReply(text=f"记住了，你叫{self.user_name}。很高兴认识你！")

        if text in {"帮助", "help", "?", "？", "你会什么", "你能做什么"}:
            return CommandReply(text=HELP)
        if _contains_any(text, ("你好", "您好", "hello", "hi", "嗨")):
            suffix = f"，{self.user_name}" if self.user_name else ""
            return CommandReply(text=f"你好{suffix}！今天想聊点什么，还是整理一下文件？")
        if _contains_any(text, ("你是谁", "你叫什么", "介绍一下自己")):
            return CommandReply(
                text="我是 V4.0.01，本地聊天与文件助手，当前使用规则模式。"
                "我的语言能力来自传统句式、关键词和上下文规则。"
            )
        if _contains_any(text, ("谢谢", "多谢", "感谢")):
            return CommandReply(text="不客气！能帮上忙就好。")
        if _contains_any(text, ("再见", "拜拜", "晚安")):
            return CommandReply(text="好，回头见。你的聊天内容一直留在本机。")

        calculation = _extract_calculation(text)
        if calculation is not None:
            try:
                value = _safe_calculate(calculation)
            except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
                return CommandReply(text="这个算式我没能安全算出来，请只使用数字和 + - * / // % ** 括号。")
            return CommandReply(text=f"结果是 {value:g}" if isinstance(value, float) else f"结果是 {value}")

        now = datetime.now()
        if _contains_any(text, ("几点", "时间")):
            return CommandReply(text=f"现在是 {now:%H:%M:%S}。")
        if _contains_any(text, ("几号", "日期", "星期几", "今天星期")):
            weekdays = "一二三四五六日"
            return CommandReply(text=f"今天是 {now:%Y年%m月%d日}，星期{weekdays[now.weekday()]}。")

        if _contains_any(text, ("难过", "伤心", "不开心", "糟糕")):
            return CommandReply(text="听起来你现在不太好受。愿意说说发生了什么吗？")
        if _contains_any(text, ("累", "困", "疲惫")):
            return CommandReply(text="那先歇一会儿吧。喝点水、活动一下，再继续也不迟。")
        if _contains_any(text, ("开心", "高兴", "太好了")):
            return CommandReply(text="听着就让人高兴！是什么好事？")
        if _contains_any(text, ("无聊", "没意思")):
            return CommandReply(text="我们可以算点东西、讲个笑话，或者整理工作区。")
        if "笑话" in text:
            jokes = (
                "程序员去买菜，妻子说：买一斤包子，如果看到西瓜就买两个。结果他带回了两个包子。",
                "电脑为什么很冷？因为它开了太多窗口。",
                "有一只北极熊很无聊，于是开始拔自己的毛，最后它说：好冷啊。",
            )
            joke = jokes[self.joke_index % len(jokes)]
            self.joke_index += 1
            return CommandReply(text=joke)

        knowledge = _knowledge_reply(text)
        if knowledge is not None:
            return CommandReply(text=knowledge)
        if text.endswith(("吗", "呢", "？", "?")):
            return CommandReply(
                text="这个问题超出了我的传统规则知识库。你可以换一种更具体的问法，我会诚实告诉你能不能回答。"
            )
        if _contains_any(text, ("我觉得", "我想", "我希望", "我喜欢", "我讨厌")):
            return CommandReply(text="我听到了。你愿意再说具体一点吗？")
        return CommandReply(text="我大概听到了你的意思，但还不能可靠回答。你可以继续说具体一些。")

    def _handle_file_request(self, text: str) -> CommandReply | None:
        if text in {"授权目录", "已授权目录", "我授权了哪些文件夹"}:
            return CommandReply(text=self.policy.describe())

        if re.search(r"(?:看看|查看|列出).*(?:工作区|folder\d+).*(?:有什么|有哪些|内容)", text):
            return self._execute("list_directory", {"path": _mentioned_root(text)})
        fixed_list = re.fullmatch(r"(?:列出|查看目录|ls)(?:\s+(.+))?", text)
        if fixed_list:
            return self._execute("list_directory", {"path": fixed_list.group(1) or "workspace:"})

        natural_read = re.fullmatch(
            r"(?:请|帮我)?\s*(?:读取|打开|看看)(?:一下)?\s*(?:文件)?\s*(.+?)(?:的内容)?[。！]?$",
            text,
        )
        if natural_read and _looks_like_file_reference(natural_read.group(1)):
            return self._execute("read_file", {"path": _natural_path(natural_read.group(1))})

        create_directory = re.fullmatch(
            r"(?:请|帮我)?\s*(?:在)?\s*(工作区|folder\d+)\s*(?:里|中|下)?\s*"
            r"(?:新建|创建)(?:一个)?(?:叫|叫做|名为)?\s*[“\"]?(.+?)[”\"]?\s*(?:的)?文件夹[。！]?",
            text,
        )
        if create_directory:
            root, name = create_directory.groups()
            return self._execute(
                "create_directory", {"path": f"{_root_alias(root)}:{name.strip()}"}
            )

        create_file = re.fullmatch(
            r"(?:请|帮我)?\s*(?:在)?\s*(工作区|folder\d+)\s*(?:里|中|下)?\s*"
            r"(?:新建|创建)(?:一个)?\s*[“\"]?(.+?\.[A-Za-z0-9]+)[”\"]?\s*[，,]?\s*"
            r"内容(?:是|为)\s*(.*)",
            text,
        )
        if create_file:
            root, name, content = create_file.groups()
            return self._execute(
                "write_file",
                {"path": f"{_root_alias(root)}:{name.strip()}", "content": content},
            )

        search = re.fullmatch(
            r"(?:请|帮我)?\s*在\s*(工作区|folder\d+)\s*(?:里|中)?\s*"
            r"(?:找|查找|搜索)(?:名字(?:里)?(?:带|包含|有))?\s*(.+?)(?:的)?文件[。！]?",
            text,
        )
        if search:
            root, query = search.groups()
            return self._execute(
                "search_files", {"path": f"{_root_alias(root)}:", "query": query.strip()}
            )

        return self._handle_explicit_file_command(text)

    def _handle_explicit_file_command(self, text: str) -> CommandReply | None:
        command, separator, remainder = text.partition(" ")
        argument = remainder.strip() if separator else ""
        if command in {"读取", "read"} and argument:
            return self._execute("read_file", {"path": _natural_path(argument)})
        if command in {"新建文件夹", "mkdir"} and argument:
            return self._execute("create_directory", {"path": _natural_path(argument)})
        if command in {"搜索", "search"}:
            parts = [part.strip() for part in argument.split("::", 1)]
            if len(parts) == 2 and all(parts):
                return self._execute("search_files", {"path": parts[0], "query": parts[1]})
        if command in {"写入", "新建文件", "write"}:
            parts = [part.strip() for part in argument.split("::", 1)]
            if len(parts) == 2 and parts[0]:
                return self._execute("write_file", {"path": parts[0], "content": parts[1]})
        if command in {"替换", "replace"}:
            parts = [part.strip() for part in argument.split("::", 2)]
            if len(parts) == 3 and parts[0] and parts[1]:
                return self._execute(
                    "replace_text", {"path": parts[0], "old": parts[1], "new": parts[2]}
                )
        return None

    def _execute(self, name: str, arguments: dict[str, object]) -> CommandReply:
        return CommandReply(text=self.tools.execute(name, arguments))


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in phrases)


def _mentioned_root(text: str) -> str:
    match = re.search(r"(folder\d+)", text)
    return f"{match.group(1)}:" if match else "workspace:"


def _root_alias(natural_root: str) -> str:
    return "workspace" if natural_root == "工作区" else natural_root


def _natural_path(text: str) -> str:
    cleaned = text.strip(" \t\r\n。！？，,‘’“”\"'")
    cleaned = re.sub(r"^工作区(?:里|中|下|里面)?(?:的)?\s*", "workspace:", cleaned)
    cleaned = re.sub(r"^(folder\d+)(?:里|中|下|里面)?(?:的)?\s*", r"\1:", cleaned)
    cleaned = cleaned.replace("\\", "/")
    if ":" not in cleaned:
        cleaned = f"workspace:{cleaned}"
    alias, relative = cleaned.split(":", 1)
    relative = str(PurePosixPath(relative.strip().lstrip("/")))
    return f"{alias}:{relative}"


def _looks_like_file_reference(text: str) -> bool:
    return bool(re.search(r"\.[A-Za-z0-9]{1,10}(?:\s*的内容)?[。！]?$", text.strip()))


def _extract_calculation(text: str) -> str | None:
    cleaned = text.strip().replace("×", "*").replace("÷", "/").replace("＾", "**").replace("^", "**")
    cleaned = re.sub(r"^(?:请问|帮我)?(?:计算|算一下|算算|算)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*(?:等于多少|是多少|等于几)[？?]?$", "", cleaned)
    if re.fullmatch(r"[0-9.\s+\-*/%()]+", cleaned) and any(char in cleaned for char in "+-*/%"):
        return cleaned
    return None


def _safe_calculate(expression: str) -> int | float:
    if len(expression) > 100:
        raise ValueError("算式过长")
    node = ast.parse(expression, mode="eval")

    def evaluate(current: ast.AST) -> int | float:
        if isinstance(current, ast.Expression):
            return evaluate(current.body)
        if isinstance(current, ast.Constant) and type(current.value) in {int, float}:
            value = current.value
            if abs(value) > 1_000_000_000_000:
                raise ValueError("数字过大")
            return value
        if isinstance(current, ast.UnaryOp) and isinstance(current.op, (ast.UAdd, ast.USub)):
            value = evaluate(current.operand)
            return value if isinstance(current.op, ast.UAdd) else -value
        if isinstance(current, ast.BinOp) and type(current.op) in _BINARY_OPERATIONS:
            left = evaluate(current.left)
            right = evaluate(current.right)
            if isinstance(current.op, ast.Pow) and abs(right) > 10:
                raise ValueError("指数过大")
            result = _BINARY_OPERATIONS[type(current.op)](left, right)
            if abs(result) > 1_000_000_000_000:
                raise ValueError("结果过大")
            return result
        raise ValueError("算式含有不允许的内容")

    return evaluate(node)


def _knowledge_reply(text: str) -> str | None:
    facts = (
        (("中国首都", "中国的首都", "北京是首都"), "中国的首都是北京。"),
        (("法国首都", "法国的首都"), "法国的首都是巴黎。"),
        (("地球卫星", "地球的卫星"), "地球唯一的天然卫星是月球。"),
        (("水的化学式",), "水的化学式是 H₂O。"),
        (("光速",), "真空中的光速约为每秒 299,792,458 米。"),
    )
    for phrases, answer in facts:
        if _contains_any(text, phrases):
            return answer
    return None
