@echo off
title Coffee Care - Diagnostic Web App
echo =======================================================
echo   Starting Coffee Leaf Disease Diagnostic System...
echo =======================================================
echo.

cd /d "%~dp0"

:: Test if streamlit is importable via python
python -c "import streamlit" 2>nul
if %errorlevel% neq 0 (
    echo Streamlit is not installed yet.
    echo Installing dependencies from requirements.txt...
    python -m pip install -r requirements.txt
)

echo.
echo Launching Streamlit web application on http://localhost:8501 ...
echo (Press Ctrl+C in this window anytime to stop the server)
echo.

python -m streamlit run app.py

pause
