@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The project Python environment was not found in .venv.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -B -m scripts.demo_prediction --window
if errorlevel 1 pause
