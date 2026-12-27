@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Studio Liniya - appeals

set "PYTHON="
where py >nul 2>nul && set "PYTHON=py -3"
if not defined PYTHON (
    where python >nul 2>nul && set "PYTHON=python"
)

if not defined PYTHON goto no_python

%PYTHON% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 goto old_python

%PYTHON% app.py %*
set "EXITCODE=%ERRORLEVEL%"
if not "%EXITCODE%"=="0" goto failed

endlocal & exit /b 0

:no_python
echo.
echo Python was not found. Install Python 3.10 or newer:
echo   https://www.python.org/downloads/
echo Tick "Add Python to PATH" during installation.
echo.
pause
endlocal & exit /b 1

:old_python
echo.
echo Python 3.10 or newer is required. Current version:
%PYTHON% --version
echo.
pause
endlocal & exit /b 1

:failed
echo.
echo The server stopped with code %EXITCODE%. See the message above.
echo.
pause
endlocal & exit /b %EXITCODE%
