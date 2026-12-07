@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment ".venv" not found.
    echo Run setup from README.md first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" "main.py" %*
set EXIT_CODE=%ERRORLEVEL%
if not "%EXIT_CODE%"=="0" (
    echo.
    echo Multi_AI_Sec exited with error code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
