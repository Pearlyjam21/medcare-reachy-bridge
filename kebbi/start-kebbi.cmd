@echo off
rem Runs 小慈 for Kebbi on this laptop; keep this window open. Add --still to keep every motor still.
chcp 65001 >nul
cd /d "%~dp0"
"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe" reverse tcp:8765 tcp:8765 >nul 2>&1
set USERPROFILE=%~dp0home
set PYTHONUTF8=1
venv\Scripts\python.exe -m host %*
