@echo off
chcp 65001 >nul
title PRO PHOTO - Mejorar fotos
set PYTHONUTF8=1
set "BASE=%~dp0"
if not exist "%BASE%.venv\instalado.ok" (
  echo  Primero abri instalar.bat ^(solo una vez^).
  pause
  exit /b 1
)
"%BASE%.venv\Scripts\python.exe" "%BASE%motor\mejorar.py" --carpeta-por-defecto "%BASE%fotos" %*
echo.
pause
