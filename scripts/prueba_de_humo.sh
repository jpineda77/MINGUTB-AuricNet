#!/usr/bin/env bash
# Prueba de humo: ejecuta de punta a punta lo que un visitante deberia poder
# ejecutar, y falla ruidosamente en el primer paso que no funcione.
#
#   bash scripts/prueba_de_humo.sh
#
# Tarda entre uno y tres minutos. No necesita la base Chapman-Shaoxing.
# No entrena nada. No usa red, salvo si levanta la aplicacion.
#
# Si esta prueba pasa en su maquina, todo lo que afirma docs/03-GUIA-DE-PRUEBAS.md
# es verificable en su maquina. Si falla, la salida le dice en que paso.

set -u -o pipefail

cd "$(dirname "$0")/.." || exit 1
RAIZ="$PWD"
PY="${PYTHON:-python3}"

VERDE=$'\033[32m'; ROJO=$'\033[31m'; GRIS=$'\033[90m'; FIN=$'\033[0m'
if [ ! -t 1 ]; then VERDE=""; ROJO=""; GRIS=""; FIN=""; fi

PASOS=0
FALLOS=0
FALLIDOS=()

ejecutar() {
  local nombre="$1"; shift
  PASOS=$((PASOS + 1))
  printf '\n%s[%d] %s%s\n' "$GRIS" "$PASOS" "$nombre" "$FIN"
  printf '%s    $ %s%s\n' "$GRIS" "$*" "$FIN"
  local salida
  if salida=$("$@" 2>&1); then
    printf '    %sOK%s  %s\n' "$VERDE" "$FIN" "$(echo "$salida" | tail -1 | cut -c1-90)"
  else
    FALLOS=$((FALLOS + 1))
    FALLIDOS+=("$nombre")
    printf '    %sFALLO%s\n' "$ROJO" "$FIN"
    echo "$salida" | tail -20 | sed 's/^/        /'
  fi
}

echo "========================================================================"
echo "Prueba de humo"
echo "========================================================================"
echo "  repositorio: $RAIZ"
echo "  interprete:  $($PY --version 2>&1)"

ejecutar "El entorno tiene lo que hace falta" \
  "$PY" scripts/verificar_entorno.py

ejecutar "Experimento 1: leer un ECG" \
  "$PY" experimentos/01_ver_un_ecg.py

ejecutar "Experimento 2: filtros" \
  "$PY" experimentos/02_probar_filtros.py

ejecutar "Experimento 3: detector de QRS" \
  "$PY" experimentos/03_detector_paso_a_paso.py

ejecutar "Experimento 4: los 13 descriptores" \
  "$PY" experimentos/04_descriptores_hrv.py

ejecutar "Experimento 5: digitalizar una hoja" \
  "$PY" experimentos/05_digitalizar_una_hoja.py

ejecutar "Experimento 6: clasificar un registro" \
  "$PY" experimentos/06_clasificar_un_registro.py

ejecutar "Experimento 7: barrido de umbral" \
  "$PY" experimentos/07_barrer_el_umbral.py

ejecutar "Experimento 8: ablacion de balanceo (tabla)" \
  "$PY" experimentos/08_comparar_balanceo.py --solo-tabla

ejecutar "Experimento 9: los 20 ECG de demostracion" \
  "$PY" experimentos/09_lote_de_demostracion.py --via directo

ejecutar "Control de divulgacion (simulado, no escribe)" \
  "$PY" scripts/control_de_divulgacion.py --simular

ejecutar "Tabla de arquitectura, generada desde los pesos" \
  "$PY" scripts/tabla_arquitectura.py

# ---------------------------------------------------------------------------
# La aplicacion: se levanta, se le pregunta por su salud y se apaga.
# ---------------------------------------------------------------------------
PASOS=$((PASOS + 1))
printf '\n%s[%d] La aplicacion arranca y responde%s\n' "$GRIS" "$PASOS" "$FIN"
PUERTO="${PUERTO:-5099}"
"$PY" -m webapp.app --port "$PUERTO" \
      --run-dir modelos/entregable \
      --run-dir-imagen modelos/derivacion_ii >/tmp/humo_app.log 2>&1 &
APP_PID=$!
SALUD=""
for _ in $(seq 1 30); do
  sleep 1
  if SALUD=$(curl -s --max-time 2 "http://127.0.0.1:$PUERTO/api/salud" 2>/dev/null) \
     && [ -n "$SALUD" ]; then
    break
  fi
done
if [ -n "$SALUD" ]; then
  printf '    %sOK%s  %s\n' "$VERDE" "$FIN" "$(echo "$SALUD" | cut -c1-120)"
else
  FALLOS=$((FALLOS + 1))
  FALLIDOS+=("La aplicacion arranca y responde")
  printf '    %sFALLO%s  no respondio en 30 s\n' "$ROJO" "$FIN"
  tail -20 /tmp/humo_app.log | sed 's/^/        /'
fi
kill "$APP_PID" 2>/dev/null
wait "$APP_PID" 2>/dev/null

# ---------------------------------------------------------------------------
echo
echo "========================================================================"
if [ "$FALLOS" -eq 0 ]; then
  printf '%sTodo paso: %d de %d pasos.%s\n' "$VERDE" "$PASOS" "$PASOS" "$FIN"
  echo "Las figuras quedaron en salidas/."
  echo "========================================================================"
  exit 0
fi
printf '%sFallaron %d de %d pasos:%s\n' "$ROJO" "$FALLOS" "$PASOS" "$FIN"
for f in "${FALLIDOS[@]}"; do echo "  - $f"; done
echo
echo "Siguiente paso: docs/10-SOLUCION-DE-PROBLEMAS.md"
echo "Si abre un issue, pegue la salida de: $PY scripts/verificar_entorno.py"
echo "========================================================================"
exit 1
