@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0.." || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
set "V4_PY="
set "V4_BASE="
set "V4_ENV=%LOCALAPPDATA%\Model4\venv"

rem Prefer the active interpreter. A failed pip install can leave a broken .venv.
call :probe python
if exist ".venv\Scripts\python.exe" call :probe ".venv\Scripts\python.exe"
if defined LOCALAPPDATA if exist "%V4_ENV%\Scripts\python.exe" call :probe "%V4_ENV%\Scripts\python.exe"
call :probe py -3.12
call :probe py

if not defined V4_BASE (
    echo Python 3.10-3.14 is required. Install Python 3.12 with Tk and the py launcher.
    goto failed
)
if /i "%~1"=="install" goto install
if /i "%~2"=="local_claw" goto desktop
if not defined V4_PY (
    echo PyTorch 2.7+ not found. Activate the environment with PyTorch or run install_windows.bat.
    goto failed
)
%V4_PY% %*
set "V4_RESULT=%errorlevel%"
pause
exit /b %V4_RESULT%

:desktop
rem The rule-based assistant can also run without PyTorch.
if not defined V4_PY set V4_PY=%V4_BASE%
%V4_PY% %*
if errorlevel 1 goto failed
exit /b 0

:install
if defined V4_PY (
    echo Using existing PyTorch.
    goto verify
)
if not defined LOCALAPPDATA (
    echo LOCALAPPDATA is missing. Activate a Python environment with PyTorch.
    goto failed
)
rem Keep PyTorch headers out of deeply nested GitHub ZIP folders.
if exist "%V4_ENV%\Scripts\python.exe" (
    "%V4_ENV%\Scripts\python.exe" -m pip --version >nul 2>&1
    if not errorlevel 1 goto packages
)
echo Creating environment in "%V4_ENV%"
%V4_BASE% -m venv "%V4_ENV%"
if errorlevel 1 goto failed
:packages
set V4_PY="%V4_ENV%\Scripts\python.exe"
%V4_PY% -m pip install "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed
%V4_PY% -m pip install --no-deps -e .
if errorlevel 1 goto failed
:verify
%V4_PY% -c "import sys, torch, tiny_chat; print('Python:', sys.executable); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
if errorlevel 1 goto failed
echo Ready. Run run_check.bat to check the GPU.
pause
exit /b 0

:probe
if defined V4_PY exit /b 0
%* -c "import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] < (3, 15)))" >nul 2>&1
if not "%errorlevel%"=="0" exit /b 0
if not defined V4_BASE set V4_BASE=%*
%* -c "import sys, torch; sys.exit(tuple(map(int, torch.__version__.split('.')[:2])) < (2, 7))" >nul 2>&1
if "%errorlevel%"=="0" set V4_PY=%*
exit /b 0

:failed
pause
exit /b 1
