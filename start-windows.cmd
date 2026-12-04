@echo off
setlocal
cd /d "%~dp0" || exit /b 1
where py >nul 2>nul
if errorlevel 1 goto fallback
py -3 -I -c "import sys;raise SystemExit(not(sys.version_info >= (3,11)))" >nul 2>nul
if errorlevel 1 goto fallback
if "%~1"=="" (
  py -3 -B -m engineer doctor
) else (
  py -3 -B -m engineer %*
)
exit /b %errorlevel%
:fallback
python -I -c "import sys;raise SystemExit(not(sys.version_info >= (3,11)))" >nul 2>nul
if errorlevel 1 (
  echo Local Engineer requires Python 3.11 or newer. 1>&2
  exit /b 1
)
if "%~1"=="" (
  python -B -m engineer doctor
) else (
  python -B -m engineer %*
)
exit /b %errorlevel%
