#!/bin/bash
# Abre la app en el navegador.
#
# El navegador no deja que una pagina local lea el archivo del modelo
# (modelos/*.onnx) cuando se abre con doble clic: es una medida de seguridad del
# propio navegador, no un problema de la app. Esto levanta un servidor minimo en
# esta carpeta -nada que instalar, viene con el sistema- y abre la pagina.
cd "$(dirname "$0")" || exit 1

PUERTO=8777
while lsof -i :$PUERTO >/dev/null 2>&1; do PUERTO=$((PUERTO+1)); done

echo "Sirviendo la app en http://localhost:$PUERTO"
echo "Cierra esta ventana cuando termines."
echo

python3 -m http.server $PUERTO --bind 127.0.0.1 >/dev/null 2>&1 &
SERVIDOR=$!
trap 'kill $SERVIDOR 2>/dev/null' EXIT INT TERM

sleep 1
open "http://localhost:$PUERTO/index.html"
wait $SERVIDOR
