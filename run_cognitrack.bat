@echo off
title CogniTrack - Dashboard Grafico
cd /d "%~dp0"

echo ======================================================================
echo  Iniciando Interfaz Grafica de CogniTrack...
echo ======================================================================
echo.

if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

"%PYTHON_EXE%" gui_main.py

if %errorlevel% neq 0 (
    echo.
    echo [INFO] Intentando iniciar modo de visualizacion alternativo...
    "%PYTHON_EXE%" main.py --source 0 --show-mesh
    if %errorlevel% neq 0 (
        echo.
        echo [ERROR] No se pudo iniciar CogniTrack.
        pause
    )
)
