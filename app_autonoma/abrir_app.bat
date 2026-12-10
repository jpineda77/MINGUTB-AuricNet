@echo off
rem Abre la app en el navegador levantando un servidor local minimo.
cd /d "%~dp0"
start "" http://localhost:8777/index.html
python -m http.server 8777 --bind 127.0.0.1
