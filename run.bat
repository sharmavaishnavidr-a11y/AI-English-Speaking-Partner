@echo off
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    py -m streamlit run speak.py
) else (
    python -m streamlit run speak.py
)

if %errorlevel% neq 0 (
    echo.
    echo Failed to start English.ai. Check that dependencies are installed:
    echo   python -m pip install -r requirements.txt
    pause
)
