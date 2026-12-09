@echo off
setlocal
cd /d "%~dp0"
set "PS_ARGS="
if /i "%~1"=="--no-pause" set "PS_ARGS=-NoPause"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_env_rocm.ps1" %PS_ARGS%
exit /b %errorlevel%
