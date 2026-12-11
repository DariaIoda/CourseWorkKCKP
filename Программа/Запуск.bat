@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" gui.py
    if errorlevel 1 pause
    exit /b
)
if exist "C:\AI\Envs\computer\Scripts\python.exe" (
    "C:\AI\Envs\computer\Scripts\python.exe" gui.py
    if errorlevel 1 pause
    exit /b
)
where py >nul 2>nul
if not errorlevel 1 (
    py -3 gui.py
) else (
    python gui.py
)
if errorlevel 1 (
    echo.
    echo Нужны Python 3.10+ с Tkinter и пакеты NumPy, SciPy.
    echo Запустите Установить_зависимости.bat, затем Запуск.bat.
    pause
)
