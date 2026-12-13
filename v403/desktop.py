"""Optional V4.0.03 modes alongside the original Local Claw tools."""
from __future__ import annotations

import tkinter as tk

from local_claw.ui import LocalClawApp

from .chat import Chat

TITLE = "V4.0.03 · 本地聊天与文件助手"


class Desktop(LocalClawApp):
    def __init__(self, root: tk.Tk) -> None:
        super().__init__(root)
        self.chat = Chat()
        self.first_new = len(self.mode["values"])
        self.mode.configure(values=(*self.mode["values"], "V4.0.03 · 辅助聊天", "V4.0.03 · 纯模型"))
        self.mode.current(self.first_new)
        self.root.title(TITLE)
        self._clear_chat()
        self._append("程序", "辅助聊天会标出回答来源。选择“纯模型”测试权重，选择“助手与文件”处理文件。")

    def _send(self) -> None:
        mode = self.mode.current()
        if mode < self.first_new:
            super()._send()
            return
        text = self.input_box.get("1.0", tk.END).strip()
        if not text or self.pending is not None:
            return
        self.input_box.delete("1.0", tk.END)
        self._append("你", text)
        self.mode.configure(state="disabled")
        self.root.title("V4.0.03 · 正在生成…")
        self.pending = self.worker.submit(self.chat.reply, text, model_only=mode > self.first_new)
        self.root.after(80, self._poll_reply)

    def _poll_reply(self) -> None:
        if self.mode.current() < self.first_new:
            super()._poll_reply()
            if self.pending is None:
                self.root.title(TITLE)
            return
        if not self.pending.done():
            self.root.after(80, self._poll_reply)
            return
        try:
            label, text = self.pending.result()
            self._append(label, text)
        except Exception as exc:
            self._append("程序", f"生成失败：{exc}")
        finally:
            self.pending = None
            self.mode.configure(state="readonly")
            self.root.title(TITLE)

    def _clear_chat(self) -> None:
        if self.pending is not None:
            return
        super()._clear_chat()
        self.chat.name = ""
        self.controller.user_name = None


if __name__ == "__main__":
    window = tk.Tk()
    Desktop(window)
    window.mainloop()
