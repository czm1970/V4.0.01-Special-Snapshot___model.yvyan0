@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src"
.venv\Scripts\python.exe -m tiny_chat chat --checkpoint checkpoints\tiny-chat\latest.pt
pause
