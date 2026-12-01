@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
python -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 goto use_launcher
python server.py --open %*
goto done
:use_launcher
py -3 server.py --open %*
:done
if errorlevel 1 pause
