@echo off
title CogniTrack - Dashboard Grafico
cd /d "%~dp0"

echo ======================================================================
echo  Iniciando Interfaz Grafica de CogniTrack...
echo ======================================================================
echo.

python gui_main.py

if %errorlevel% neq 0 (
    echo.
    echo [INFO] Intentando iniciar modo de visualizacion alternativo...
    python main.py --source 0 --show-mesh
    if %errorlevel% neq 0 (
        echo.
        echo [ERROR] No se pudo iniciar CogniTrack.
        pause
    )
)
