@echo off
setlocal
title Game Item Probability Visualizer

cd /d "%~dp0"

set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "PYTHONIOENCODING=utf-8"

echo ============================================
echo   Game Item Probability Visualizer
echo ============================================
echo.

set "PYTHON_CMD="
where python >nul 2>nul
if %errorlevel%==0 set "PYTHON_CMD=python"
if not defined PYTHON_CMD (
    where py >nul 2>nul
    if %errorlevel%==0 set "PYTHON_CMD=py"
)
if not defined PYTHON_CMD (
    echo [ERROR] Python not found.
    echo Install Python 3.9+ and check "Add Python to PATH".
    pause
    exit /b 1
)

echo [OK] Python: %PYTHON_CMD%
%PYTHON_CMD% --version
echo.

%PYTHON_CMD% -c "import streamlit, pandas, plotly, openpyxl" >nul 2>nul
if errorlevel 1 (
    echo [INFO] Missing dependencies. Installing...
    %PYTHON_CMD% -m pip install --upgrade pip
    %PYTHON_CMD% -m pip install streamlit pandas plotly openpyxl
    if errorlevel 1 (
        echo [ERROR] Install failed. Run manually:
        echo    %PYTHON_CMD% -m pip install streamlit pandas plotly openpyxl
        pause
        exit /b 1
    )
)

REM Skip Streamlit first-run email prompt
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    echo [general]> "%USERPROFILE%\.streamlit\credentials.toml"
    echo email = "">> "%USERPROFILE%\.streamlit\credentials.toml"
)

if not exist "app.py" (
    echo [ERROR] app.py not found in current folder.
    pause
    exit /b 1
)

set "HAS_XLSX=0"
for %%F in (*.xlsx) do set "HAS_XLSX=1"
if "%HAS_XLSX%"=="0" echo [WARN] No .xlsx found. Need items.xlsx or similar.

set "HAS_TXT=0"
for %%F in (*.txt) do set "HAS_TXT=1"
if "%HAS_TXT%"=="0" (
    echo [WARN] No .txt record files found in this folder:
    echo        %CD%
    echo        Put record txt files here, then run again.
    echo.
    pause
    exit /b 1
)

echo [OK] .txt files in current folder:
dir /b *.txt
echo.

echo [START] Launching Streamlit...
echo         If browser does not open, visit http://localhost:8501
echo         Close this window to stop.
echo.
%PYTHON_CMD% -m streamlit run app.py

echo.
echo [INFO] Streamlit exited.
pause