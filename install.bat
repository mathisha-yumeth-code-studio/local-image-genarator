@echo off
REM Windows: create venv, install the right PyTorch + deps, download SD 1.5 + Tiny SD.
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv || python -m venv .venv
  if errorlevel 1 ( echo Python 3.10+ is required: https://www.python.org/downloads/ & pause & exit /b 1 )
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python run.py setup %*
if errorlevel 1 ( pause & exit /b 1 )
python run.py bootstrap
if errorlevel 1 ( pause & exit /b 1 )
echo.
echo Installed. Start with start.bat
pause
