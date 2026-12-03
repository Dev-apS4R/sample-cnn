@echo off
title NeoVision Console
cd /d "%~dp0"
echo.
echo   NeoVision - dash-cam sign, signal and manoeuvre reader
echo   ------------------------------------------------------
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo   Python was not found on PATH.
  echo   Install Python 3.10 or later and tick "Add python.exe to PATH".
  echo.
  pause
  exit /b 1
)
python -c "import cv2, numpy" 2>nul
if errorlevel 1 (
  echo   Missing packages. Running setup once...
  call "%~dp0setup.bat"
)
echo   Starting. Your browser should open at http://127.0.0.1:8731/
echo   Close this window to stop.
echo.
python "app\server.py"
pause
