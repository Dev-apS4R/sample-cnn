@echo off
cd /d "%~dp0"
if "%~1"=="" (
  echo Drag a video file onto this .bat, or run:
  echo    python -m nv.analyze "C:\path\to\drive.mp4"
  pause
  exit /b 1
)
python -m nv.analyze "%~1"
pause
