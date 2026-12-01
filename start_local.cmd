@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" src_code\main.py
) else (
  py src_code\main.py
)
pause
