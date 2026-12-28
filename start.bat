@echo off
setlocal

rem switch to this script's directory so double-click also finds app.py
cd /d "%~dp0"

rem prefer the fixed Python on this machine, else fall back to PATH python
set "PY_EXE=C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

rem auto-install missing deps (flask/numpy for runtime, scikit-learn/joblib for rerankers)
"%PY_EXE%" -c "import flask, numpy, sklearn, joblib" 2>nul
if errorlevel 1 (
    echo [init] installing dependencies: flask numpy scikit-learn ...
    "%PY_EXE%" -m pip install flask numpy scikit-learn
)

rem open the browser after a short delay via PowerShell, kept in current console
set "PS_EXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
start "" /b "%PS_EXE%" -WindowStyle Hidden -Command "Start-Sleep -Seconds 3; Start-Process 'http://127.0.0.1:5000'"

echo.
echo ================================================
echo   same-word-ai server starting
echo   visit: http://127.0.0.1:5000
echo   press Ctrl+C in this window to stop
echo ================================================
echo.

"%PY_EXE%" app.py

echo.
pause
