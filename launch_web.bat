@echo off
echo ================================================
echo   Forest RAG System - Web Interface Launcher
echo ================================================
echo.

REM Check if templates folder exists
if not exist templates (
    echo Creating templates folder...
    mkdir templates
)

REM Check if uploads folder exists
if not exist uploads (
    echo Creating uploads folder...
    mkdir uploads
)

REM Check if database exists
if not exist database\forest_species.db (
    echo Database not found!
    echo Please run setup scripts first.
    pause
    exit /b 1
)

echo All checks passed!
echo.
echo Starting web server...
echo Access at: http://localhost:5000
echo Press Ctrl+C to stop
echo.

python app.py
pause