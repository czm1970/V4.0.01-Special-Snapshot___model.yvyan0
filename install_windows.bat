@echo off
setlocal
cd /d "%~dp0"
py -3.12 --version >nul 2>&1
if errorlevel 1 (
  set "PY_LAUNCH=py"
) else (
  set "PY_LAUNCH=py -3.12"
)
%PY_LAUNCH% -m venv .venv
if errorlevel 1 goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto :error
python -m pip install --no-deps -e .
if errorlevel 1 goto :error
echo.
echo Installation completed.
echo Run: run_check.bat
pause
exit /b 0
:error
echo.
echo Installation failed. Copy the full error message and send it to ChatGPT.
pause
exit /b 1
