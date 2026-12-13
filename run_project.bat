@echo off
title Question 3 - K-Means & Expectation Maximization (GMM) Clustering Studio
color 0F
echo ============================================================================
echo   QUESTION 3 // K-MEANS & EXPECTATION MAXIMIZATION (EM / GMM) STUDIO
echo ============================================================================
echo.
echo [1/3] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not added to PATH.
    pause
    exit /b 1
)

echo [2/3] Installing required packages (Flask, Pandas, Scikit-Learn, OpenPyXL)...
python -m pip install -r requirements.txt --quiet

echo [3/3] Starting local web server at http://127.0.0.1:5000 ...
start "" http://127.0.0.1:5000
python app.py
pause
