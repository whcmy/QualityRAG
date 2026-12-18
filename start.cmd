@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
if exist ".venv\Scripts\python.exe" goto run
py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || python -m venv .venv
if errorlevel 1 goto failed
:run
if exist ".venv\ready-v2.txt" goto server
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo OK > ".venv\ready-v2.txt"
:server
".venv\Scripts\python.exe" start.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup failed. Use 64-bit Python 3.11 or 3.12. See README.md.
pause
exit /b 1
