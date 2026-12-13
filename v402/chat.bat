@echo off
"%~dp0..\src\windows_runtime.bat" -m tiny_chat chat --checkpoint checkpoints/tiny-chat-v402/best.pt --temperature 0.7 --top-k 30
