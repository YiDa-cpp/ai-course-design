@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Python not found. Please install Python 3.10-3.12 first.
  pause
  exit /b 1
)
%PY% start.py %*
set rc=%errorlevel%
if not "%rc%"=="0" pause
exit /b %rc%
