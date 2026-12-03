@echo off
cd /d "%~dp0"
echo Installing what NeoVision needs to RUN (not to train)...
python -m pip install --upgrade pip
python -m pip install numpy opencv-python
echo.
echo Optional but recommended - about 5x faster on your CPU:
python -m pip install onnxruntime
echo.
echo Done.
pause
