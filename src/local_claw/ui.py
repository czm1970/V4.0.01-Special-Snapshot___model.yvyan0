from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from .audit import AuditLog
from .config import ConfigStore, add_root
from .controller import HELP, RuleController
from .security import WorkspacePolicy
from .tools import FileTools


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_session(path: Path, modified: int):
    from tiny_chat.cli import ChatSession
    return ChatSession(path)


def generate_reply(folder: Path, text: str) -> str:
    for name in ("best.pt", "latest.pt"):
        path = folder / name
        if path.is_file():
            session = load_session(path, path.stat().st_mtime_ns)
            return session.reply(text) or "（没有生成内容）"
    raise FileNotFoundError(f"请先训练模型，未找到检查点 {folder}")


class LocalClawApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("V4.0.01 · 本地聊天与文件助手")
        self.root.geometry("980x720")
        self.root.minsize(760, 560)
        self.store = ConfigStore(project_root())
        self.config = self.store.load()
        self.controller = self._build_controller()
        self._build_ui()
        self._refresh_roots()
        self._append(
            "程序",
            "V4.0.01 已打开：请在右上角选择模式。文件操作仅在助手模式下可用。",
        )

    def _build_controller(self) -> RuleController:
        policy = WorkspacePolicy(self.config.roots)
        tools = FileTools(
            policy=policy,
            audit=AuditLog(project_root() / "operation-log.jsonl"),
            approve=self._approve,
        )
        return RuleController(tools=tools, policy=policy)

    def _build_ui(self) -> None:
        toolbar = ttk.Frame(self.root, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Button(toolbar, text="授权文件夹", command=self._grant_folder).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="打开工作区", command=self._open_workspace).pack(side=tk.LEFT, padx=6)
        ttk.Button(toolbar, text="使用示例", command=lambda: self._append("帮助", HELP)).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="清空", command=self._clear_chat).pack(side=tk.LEFT, padx=6)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.mode = ttk.Combobox(toolbar, state="readonly", width=18,
                                 values=("助手与文件", "模型 · 示例", "模型 · 中文指令"))
        self.mode.current(0)
        self.mode.pack(side=tk.RIGHT)

        main = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=8)
        side = ttk.Frame(main, width=245, padding=8)
        chat = ttk.Frame(main, padding=(8, 8, 0, 8))
        main.add(side, weight=1)
        main.add(chat, weight=4)
        ttk.Label(side, text="已授权目录").pack(anchor=tk.W)
        self.roots_list = tk.Listbox(side, height=16)
        self.roots_list.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        ttk.Label(
            side,
            text="读取无需确认；新建和修改每次确认。\n不能删除、移动或运行命令。",
            wraplength=220,
            foreground="#666666",
        ).pack(anchor=tk.W, pady=10)

        self.transcript = scrolledtext.ScrolledText(
            chat, wrap=tk.WORD, state=tk.DISABLED, font=("Microsoft YaHei UI", 11)
        )
        self.transcript.pack(fill=tk.BOTH, expand=True)
        input_frame = ttk.Frame(chat)
        input_frame.pack(fill=tk.X, pady=(8, 0))
        self.input_box = tk.Text(input_frame, height=4, wrap=tk.WORD, font=("Microsoft YaHei UI", 11))
        self.input_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.input_box.bind("<Control-Return>", lambda _event: self._send())
        ttk.Button(input_frame, text="发送\nCtrl+Enter", command=self._send).pack(
            side=tk.RIGHT, fill=tk.Y, padx=(8, 0)
        )

    def _send(self) -> None:
        text = self.input_box.get("1.0", tk.END).strip()
        if not text or self.pending is not None:
            return
        self.input_box.delete("1.0", tk.END)
        self._append("你", text)
        mode = self.mode.current()
        if mode == 0:
            self._append("助手", self.controller.handle(text).text)
            return
        folder = "tiny-chat" if mode == 1 else "tiny-chat-full"
        self.mode.configure(state="disabled")
        self.root.title("V4.0.01 · 正在生成…")
        self.pending = self.worker.submit(generate_reply, project_root() / "checkpoints" / folder, text)
        self.root.after(100, self._poll_reply)

    def _poll_reply(self) -> None:
        if not self.pending.done():
            self.root.after(100, self._poll_reply)
            return
        try:
            self._append("模型", self.pending.result())
        except Exception as exc:
            self._append("程序", f"生成失败，请检查安装和训练状态。{exc}")
        finally:
            self.pending = None
            self.mode.configure(state="readonly")
            self.root.title("V4.0.01 · 本地聊天与文件助手")

    def _append(self, role: str, text: str) -> None:
        self.transcript.configure(state=tk.NORMAL)
        self.transcript.insert(tk.END, f"{role}：{text}\n\n")
        self.transcript.configure(state=tk.DISABLED)
        self.transcript.see(tk.END)

    def _approve(self, action: str, path: Path, preview: str) -> bool:
        shown = preview if len(preview) <= 1600 else preview[:1600] + "\n……"
        message = f"操作：{action}\n路径：{path}\n"
        if shown:
            message += f"\n内容预览：\n{shown}"
        return messagebox.askyesno("确认文件操作", message)

    def _grant_folder(self) -> None:
        selected = filedialog.askdirectory(title="选择允许 V4.0.01 访问的文件夹")
        if not selected:
            return
        path = Path(selected)
        if not messagebox.askyesno(
            "授权文件夹",
            f"允许 V4.0.01 读取此文件夹，并在逐次确认后新建或修改文件？\n\n{path}",
        ):
            return
        self.config = add_root(self.config, path)
        self.store.save(self.config)
        self.controller = self._build_controller()
        self._refresh_roots()

    def _refresh_roots(self) -> None:
        self.roots_list.delete(0, tk.END)
        for grant in self.config.roots:
            self.roots_list.insert(tk.END, f"{grant.alias}: {grant.path}")

    def _open_workspace(self) -> None:
        workspace = self.config.roots[0].path
        if os.name == "nt":
            os.startfile(workspace)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(workspace)])

    def _clear_chat(self) -> None:
        self.transcript.configure(state=tk.NORMAL)
        self.transcript.delete("1.0", tk.END)
        self.transcript.configure(state=tk.DISABLED)


def main() -> None:
    root = tk.Tk()
    LocalClawApp(root)
    root.mainloop()
