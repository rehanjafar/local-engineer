@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 goto fallback
if "%~1"=="" (
  py -3 -B -m engineer doctor
) else (
  py -3 -B -m engineer %*
)
exit /b %errorlevel%
:fallback
if "%~1"=="" (
  python -B -m engineer doctor
) else (
  python -B -m engineer %*
)
exit /b %errorlevel%
