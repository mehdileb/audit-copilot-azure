@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv || py -3 -m venv .venv || exit /b 1
.venv\Scripts\python.exe -m pip install -r requirements.txt || exit /b 1
if not exist .env copy .env.example .env
.venv\Scripts\python.exe src\download_reports.py
.venv\Scripts\python.exe src\check_documents.py
