@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src"
.venv\Scripts\python.exe -m tiny_chat train --data data\example_chat.jsonl --output checkpoints\tiny-chat
pause
