@echo off
setlocal
rem AUC plugin (sea lions and fur seals) for Agisoft Metashape Professional.
rem Double-click this file (no "Run as administrator" needed: Windows asks for the rights only when the
rem packages go into Metashape's folder). It registers the plugin for this Windows user and installs into
rem Metashape's own Python one onnxruntime build (and numpy, opencv if missing):
rem   1 - NVIDIA GPU (CUDA), 2 - any DirectX 12 GPU (DirectML), 3 - CPU only.
rem   install_metashape.bat            asks, with the build recommended for this computer
rem   install_metashape.bat 1          without the question (also 2, 3; 0 - keep the installed build)
rem   install_metashape.bat check      only checks, changes nothing
rem   options: --yes (no questions), --reinstall
rem Metashape is found from the registry or Program Files; elsewhere - set MSPY to its python.exe first:
rem   set "MSPY=D:\Agisoft\Metashape Pro\python\python.exe"
rem Without the internet: the folder "wheels" next to this file (README, Installation).
cd /d "%~dp0"
if defined MSPY if not exist "%MSPY%" set "MSPY="
if not defined MSPY call :from_registry "HKLM\SOFTWARE\Agisoft\Metashape Pro\Install"
if not defined MSPY call :from_registry "HKCU\SOFTWARE\Agisoft\Metashape Pro\Install"
if not defined MSPY call :try "%ProgramW6432%\Agisoft\Metashape Pro\python\python.exe"
if not defined MSPY call :try "%ProgramFiles%\Agisoft\Metashape Pro\python\python.exe"
if not defined MSPY call :try "%ProgramFiles%\Agisoft\Metashape Professional\python\python.exe"
if not defined MSPY call :ask
if not defined MSPY goto :nopython
"%MSPY%" -I "%~dp0tools\install.py" %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%

:from_registry
for /f "tokens=2,*" %%A in ('reg query "%~1" /v InstallDir 2^>nul ^| findstr /i /c:"InstallDir"') do call :try "%%~B\python\python.exe"
exit /b 0

:try
if not defined MSPY if exist "%~1" set "MSPY=%~1"
exit /b 0

:ask
echo Metashape Professional was not found (its python.exe).
set "MSD="
set /p "MSD=Paste the Metashape folder (where metashape.exe is) and press Enter, or just Enter to stop: "
if not defined MSD exit /b 0
set "MSD=%MSD:"=%"
call :try "%MSD%\python\python.exe"
exit /b 0

:nopython
echo.
echo Metashape Professional's python.exe was not found. Metashape Standard has no Python: the plugin needs
echo Metashape Professional. If it is installed elsewhere: set "MSPY=<its folder>\python\python.exe" and run
echo this file from the same command window.
pause
exit /b 1
