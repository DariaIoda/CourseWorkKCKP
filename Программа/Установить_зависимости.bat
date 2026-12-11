@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 (
    py -3 -m venv .venv
) else (
    python -m venv .venv
)
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Установка завершена. Откройте Запуск.bat.
pause
exit /b 0
:failed
echo.
echo Установите Python 3.10+ с компонентом Tcl/Tk и повторите запуск.
pause
exit /b 1
