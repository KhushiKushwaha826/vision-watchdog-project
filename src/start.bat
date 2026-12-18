@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:5000"
python src\app.py
pause