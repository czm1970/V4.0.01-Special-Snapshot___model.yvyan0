@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=src"
if exist ".venv\Scripts\python.exe" (
  .venv\Scripts\python.exe -m local_claw
) else (
  py -m local_claw
)
if errorlevel 1 pause
