@echo off
rem Builds dist\ClearCam, dist\ClearCam-windows.zip and dist\ClearCam-Setup.exe
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv || exit /b 1
.venv\Scripts\python.exe -m pip install -q -r requirements.txt pyinstaller==6.22.3 || exit /b 1
.venv\Scripts\python.exe -m PyInstaller --noconfirm ClearCam.spec || exit /b 1
.venv\Scripts\python.exe -c "import shutil; shutil.make_archive('dist/ClearCam-windows', 'zip', 'dist', 'ClearCam')" || exit /b 1
set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
"%ISCC%" /Q installer\ClearCam.iss
