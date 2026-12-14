@echo off
chcp 65001 >nul
title PRO PHOTO - Instalacion
cd /d "%~dp0"
echo.
echo  PRO PHOTO - Instalacion (solo la primera vez)
echo  ============================================
echo.
set "PY="
for %%V in (3.13 3.12 3.11 3.14) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (
  py -3 -c "import sys;exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  python -c "import sys;exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo  No encontre Python 3.10 o mas nuevo. Lo instalo ahora con winget...
  winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
  echo.
  echo  Listo. CERRA esta ventana y abri instalar.bat de nuevo.
  echo  Si winget no funciono: descarga Python de https://www.python.org/downloads/
  echo  y al instalar marca la casilla "Add python.exe to PATH".
  pause
  exit /b 1
)
echo  Usando:
%PY% -V

rem Si una instalacion anterior quedo a medias, se borra y se empieza de cero
if exist ".venv" if not exist ".venv\instalado.ok" (
  echo  Limpiando una instalacion anterior incompleta...
  rmdir /s /q ".venv"
)
if not exist ".venv\Scripts\python.exe" (
  echo  Creando entorno...
  %PY% -m venv .venv || (echo  No pude crear el entorno. & pause & exit /b 1)
)
echo  Instalando componentes (tarda unos minutos la primera vez)...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 (
  echo.
  echo  Fallo la instalacion de componentes.
  echo  1. Revisa que tengas internet y volve a abrir instalar.bat
  echo  2. Si sigue fallando, saca una captura de esta ventana y mandamela.
  pause
  exit /b 1
)
echo.
echo  Probando el motor...
".venv\Scripts\python.exe" -c "import sys;sys.path.insert(0,'motor');import motor,numpy as n;o=motor.mejorar(n.full((300,400,3),0.3,n.float32))[0];print('  Motor OK')" || (echo  El motor no arranco. Mandame una captura de esta ventana. & pause & exit /b 1)
echo ok> ".venv\instalado.ok"
echo.
echo  ============================================
echo  Todo listo. Ahora arrastra fotos sobre MEJORAR.bat
echo  ============================================
pause
