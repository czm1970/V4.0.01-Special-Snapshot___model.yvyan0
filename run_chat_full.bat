@echo off
"%~dp0src\windows_runtime.bat" -m tiny_chat chat --checkpoint checkpoints\tiny-chat-full\best.pt --temperature 0.7 --top-k 30
