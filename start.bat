@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo Запуск backend...
start cmd /k "cd backend && .\venv\Scripts\activate && uvicorn main:app --reload --port 8000"

echo Запуск frontend...
start cmd /k "python -m http.server 5500"

timeout /t 2 /nobreak >nul
start http://127.0.0.1:5500/
