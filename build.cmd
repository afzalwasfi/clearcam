@echo off
rem Builds dist\ClearCam and dist\ClearCam-windows.zip
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv || exit /b 1
.venv\Scripts\python.exe -m pip install -q -r requirements.txt pyinstaller==6.22.3 || exit /b 1
.venv\Scripts\python.exe -m PyInstaller --noconfirm ClearCam.spec || exit /b 1
.venv\Scripts\python.exe -c "import shutil; shutil.make_archive('dist/ClearCam-windows', 'zip', 'dist', 'ClearCam')"
