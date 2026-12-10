#!/usr/bin/env bash
# =============================================================================
# Arma el repositorio completo en la maquina del investigador.
#
# Se ejecuta con doble clic en macOS, o desde la terminal:
#
#     bash scripts/armar_repositorio.command
#
# Por que hace falta este script
# ------------------------------
# El repositorio que usted clona trae el codigo, los modelos, las tablas
# derivadas y el material de demostracion: unos 30 MB. El material clinico
# pesa casi un gigabyte y vive en la maquina del investigador, no en la nube.
# Este script lo trae, le aplica el control de divulgacion y lo deja listo
# para publicar, sin que usted tenga que recordar que carpeta va donde ni,
# sobre todo, que carpeta NO va.
#
# Lo que este script NO copia, nunca, por diseno
# ----------------------------------------------
#   ccjn_LLAVE_NO_DISTRIBUIR/                 <- la llave de seudonimizacion
#   revision_cardiologo/LLAVE_INVESTIGADOR_NO_COMPARTIR/
#
# Esas dos carpetas contienen la correspondencia entre seudonimo y paciente.
# No salen de la institucion. El script verifica explicitamente que no hayan
# entrado por accidente y se detiene si las encuentra.
# =============================================================================

set -u -o pipefail

cd "$(dirname "$0")/.." || exit 1
REPO="$PWD"

# Origen: la carpeta MAESTRIA del investigador. Se puede cambiar con la
# variable de entorno ORIGEN.
ORIGEN="${ORIGEN:-$HOME/Desktop/PERSONAL/MAESTRIA}"
MODO="${1:-release}"

VERDE=$'\033[32m'; ROJO=$'\033[31m'; AMBAR=$'\033[33m'; GRIS=$'\033[90m'; FIN=$'\033[0m'
if [ ! -t 1 ]; then VERDE=""; ROJO=""; AMBAR=""; GRIS=""; FIN=""; fi

ok()    { printf '  %sOK%s    %s\n' "$VERDE" "$FIN" "$1"; }
mal()   { printf '  %sERROR%s %s\n' "$ROJO" "$FIN" "$1"; }
avisar(){ printf '  %sAVISO%s %s\n' "$AMBAR" "$FIN" "$1"; }
det()   { printf '        %s%s%s\n' "$GRIS" "$1" "$FIN"; }
titulo(){ printf '\n%s\n%s\n' "$1" "$(printf '%*s' "${#1}" '' | tr ' ' '-')"; }

echo "========================================================================"
echo "Armar el repositorio JPINEDAMAESTRIA"
echo "========================================================================"
echo "  repositorio: $REPO"
echo "  origen:      $ORIGEN"
echo "  modo:        $MODO"

case "$MODO" in
  release|repositorio) ;;
  *)
    mal "modo desconocido: $MODO"
    echo
    echo "  bash scripts/armar_repositorio.command release"
    echo "      (recomendado) deja el material clinico en archivos .zip"
    echo "      aparte, para subirlos como adjuntos de una Release de"
    echo "      GitHub. Un adjunto de Release se puede BORRAR de verdad; lo"
    echo "      que entra al historial de Git sobrevive en cada clon y en"
    echo "      cada bifurcacion, para siempre."
    echo
    echo "  bash scripts/armar_repositorio.command repositorio"
    echo "      copia el material dentro de datos/, para versionarlo con"
    echo "      Git LFS. Casi un gigabyte, irreversible."
    exit 2
    ;;
esac

# -----------------------------------------------------------------------------
titulo "1. Comprobando el origen"
# -----------------------------------------------------------------------------
if [ ! -d "$ORIGEN" ]; then
  mal "no encuentro $ORIGEN"
  det "Si su carpeta MAESTRIA esta en otro sitio:"
  det "  ORIGEN=/ruta/a/MAESTRIA bash scripts/armar_repositorio.command"
  exit 1
fi
ok "$ORIGEN"

FALTA=0
comprobar() {
  if [ -e "$ORIGEN/$1" ]; then
    ok "$1"
  else
    mal "falta $1"
    FALTA=1
  fi
}
comprobar "ccjn_anonimo/ecg"
comprobar "ccjn_anonimo/cohorte_ccjn.csv"
comprobar "revision_cardiologo/PARA_EL_CARDIOLOGO/ecg"
comprobar "revision_cardiologo/resultados"
comprobar "af_detection/artifacts"
[ "$FALTA" -eq 1 ] && { mal "falta material; no sigo"; exit 1; }

N_HOJAS=$(find "$ORIGEN/ccjn_anonimo/ecg" -name '*.pdf' | wc -l | tr -d ' ')
N_CIEGA=$(find "$ORIGEN/revision_cardiologo/PARA_EL_CARDIOLOGO/ecg" -name '*.pdf' | wc -l | tr -d ' ')
ok "hojas de la cohorte: $N_HOJAS"
ok "hojas de la lectura ciega: $N_CIEGA"
[ "$N_HOJAS" -ne 528 ] && avisar "se esperaban 528 hojas"
[ "$N_CIEGA" -ne 124 ] && avisar "se esperaban 124 hojas en la lectura ciega"

# -----------------------------------------------------------------------------
titulo "2. Material liviano: tablas y resultados de la lectura ciega"
# -----------------------------------------------------------------------------
mkdir -p "$REPO/datos/ccjn/tablas" "$REPO/datos/lectura_ciega/resultados"

for f in "$ORIGEN/revision_cardiologo/resultados"/*; do
  [ -f "$f" ] || continue
  cp -p "$f" "$REPO/datos/lectura_ciega/resultados/"
  ok "lectura_ciega/resultados/$(basename "$f")"
done

for f in "$ORIGEN/revision_cardiologo/PARA_EL_CARDIOLOGO/INSTRUCTIVO DE LECTURA.pdf" \
         "$ORIGEN/revision_cardiologo/PARA_EL_CARDIOLOGO/FORMATO DE LECTURA - 124 ECG CCJN.xlsx"; do
  if [ -f "$f" ]; then
    cp -p "$f" "$REPO/datos/lectura_ciega/"
    ok "lectura_ciega/$(basename "$f")"
  fi
done

# Las corridas: solo las metricas y las predicciones, no los puntos de
# control. Los dos modelos desplegados ya estan en modelos/.
mkdir -p "$REPO/resultados/corridas"
N_COR=0
for d in "$ORIGEN/af_detection/artifacts"/*/; do
  nombre=$(basename "$d")
  destino="$REPO/resultados/corridas/$nombre"
  mkdir -p "$destino"
  for f in metrics_test.json report_test.txt training.json splits.json; do
    [ -f "$d$f" ] && cp -p "$d$f" "$destino/"
  done
  # Si la carpeta quedo vacia, se descarta.
  if [ -z "$(ls -A "$destino")" ]; then rmdir "$destino"; else N_COR=$((N_COR + 1)); fi
done
ok "resultados/corridas/: $N_COR corridas (metricas y configuracion, sin pesos)"
for f in "$ORIGEN/af_detection/artifacts"/*.csv; do
  [ -f "$f" ] && cp -p "$f" "$REPO/resultados/" && ok "resultados/$(basename "$f")"
done

# -----------------------------------------------------------------------------
titulo "3. Control de divulgacion sobre las tablas"
# -----------------------------------------------------------------------------
PY="${PYTHON:-python3}"
if "$PY" "$REPO/scripts/control_de_divulgacion.py" >/tmp/cd.log 2>&1; then
  ok "edades agrupadas y k-anonimidad verificada"
  grep -E 'agrupadas|k minimo|suprimidas|unica' /tmp/cd.log | sed 's/^ */        /'
else
  mal "el control de divulgacion fallo; mire /tmp/cd.log"
  exit 1
fi

# -----------------------------------------------------------------------------
titulo "4. Material pesado: las hojas"
# -----------------------------------------------------------------------------
TRABAJO="$REPO/.armado"
rm -rf "$TRABAJO"
mkdir -p "$TRABAJO/hojas_cohorte" "$TRABAJO/hojas_lectura_ciega"

echo "  copiando $N_HOJAS hojas de la cohorte..."
cp -p "$ORIGEN/ccjn_anonimo/ecg"/*.pdf "$TRABAJO/hojas_cohorte/"
ok "$(find "$TRABAJO/hojas_cohorte" -name '*.pdf' | wc -l | tr -d ' ') hojas copiadas"

echo "  copiando $N_CIEGA hojas de la lectura ciega..."
cp -p "$ORIGEN/revision_cardiologo/PARA_EL_CARDIOLOGO/ecg"/*.pdf "$TRABAJO/hojas_lectura_ciega/"
ok "$(find "$TRABAJO/hojas_lectura_ciega" -name '*.pdf' | wc -l | tr -d ' ') hojas copiadas"

echo "  tapando la linea de edad en las hojas de la cohorte..."
if "$PY" "$REPO/scripts/control_de_divulgacion.py" \
        --hojas "$TRABAJO/hojas_cohorte" >/tmp/cd_hojas.log 2>&1; then
  grep -E 'tratadas|contacto|fallos' /tmp/cd_hojas.log | sed 's/^ */        /'
  if [ -d "$TRABAJO/hojas_control_divulgacion" ]; then
    rm -rf "$TRABAJO/hojas_cohorte"
    mv "$TRABAJO/hojas_control_divulgacion" "$TRABAJO/hojas_cohorte"
    ok "las hojas publicadas son las tratadas"
  fi
else
  mal "no pude tratar las hojas; mire /tmp/cd_hojas.log"
  exit 1
fi

# -----------------------------------------------------------------------------
titulo "5. Verificacion de seguridad (se detiene si algo falla)"
# -----------------------------------------------------------------------------
PROHIBIDO=$(find "$REPO" \( -iname '*LLAVE*' -o -iname '*NO_DISTRIBUIR*' \
                -o -iname '*NO_COMPARTIR*' -o -iname 'correspondencia.csv' \
                -o -iname 'sal.txt' \) -not -path '*/.git/*' 2>/dev/null)
if [ -n "$PROHIBIDO" ]; then
  mal "HAY MATERIAL QUE NO PUEDE PUBLICARSE DENTRO DEL REPOSITORIO:"
  echo "$PROHIBIDO" | sed 's/^/        /'
  mal "Borrelo y vuelva a ejecutar. NO publique nada hasta entonces."
  exit 1
fi
ok "no hay llaves ni correspondencias dentro del repositorio"

if "$PY" - "$TRABAJO/hojas_cohorte" "$TRABAJO/hojas_lectura_ciega" <<'FIN_PY'
import sys, re, pathlib
try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        print("        pymupdf no instalado: NO pude reverificar las hojas")
        sys.exit(3)

ced = re.compile(r'\b\d{6,11}\b')
fecha = re.compile(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b')
nombre = re.compile(r'\b[A-ZÁÉÍÓÚÑ]{3,}\s+[A-ZÁÉÍÓÚÑ]{3,}\b')

total = con_texto = sospechosas = 0
for carpeta in sys.argv[1:]:
    for p in sorted(pathlib.Path(carpeta).glob('*.pdf')):
        total += 1
        d = fitz.open(p)
        t = "".join(pg.get_text() for pg in d)
        d.close()
        if t.strip():
            con_texto += 1
            if ced.search(t) or fecha.search(t) or nombre.search(t):
                sospechosas += 1
                if sospechosas <= 5:
                    print(f"        SOSPECHOSA {p.name}")
print(f"        hojas revisadas: {total}")
print(f"        con capa de texto: {con_texto}")
print(f"        con patron identificable: {sospechosas}")
sys.exit(1 if sospechosas else 0)
FIN_PY
then
  ok "ninguna hoja tiene un patron identificable en su capa de texto"
else
  codigo=$?
  if [ "$codigo" -eq 3 ]; then
    avisar "no pude reverificar las hojas (falta pymupdf)"
    det "pip install pymupdf  y vuelva a ejecutar antes de publicar"
  else
    mal "hay hojas con patrones identificables. NO publique."
    exit 1
  fi
fi

if [ -f "$TRABAJO/verificacion_control_divulgacion.png" ]; then
  cp -p "$TRABAJO/verificacion_control_divulgacion.png" "$REPO/docs/evidencias/"
  ok "docs/evidencias/verificacion_control_divulgacion.png"
  det "ABRALA Y MIRELA antes de publicar: ahi se ve si el sello quedo tapado."
fi

# -----------------------------------------------------------------------------
titulo "6. Empaquetando"
# -----------------------------------------------------------------------------
if [ "$MODO" = "release" ]; then
  mkdir -p "$REPO/para_la_release"
  ( cd "$TRABAJO" && zip -q -r "$REPO/para_la_release/hojas-cohorte-ccjn-528.zip" hojas_cohorte )
  ( cd "$TRABAJO" && zip -q -r "$REPO/para_la_release/hojas-lectura-ciega-124.zip" hojas_lectura_ciega )
  ok "para_la_release/hojas-cohorte-ccjn-528.zip     $(du -h "$REPO/para_la_release/hojas-cohorte-ccjn-528.zip" | cut -f1)"
  ok "para_la_release/hojas-lectura-ciega-124.zip    $(du -h "$REPO/para_la_release/hojas-lectura-ciega-124.zip" | cut -f1)"
  cat > "$REPO/para_la_release/LEEME.txt" <<'FIN_TXT'
Estos dos archivos NO van en el repositorio de Git. Van como adjuntos de una
Release de GitHub:

  1. En el repositorio, pestana "Releases" -> "Draft a new release".
  2. Etiqueta: v1.0.0.  Titulo: "Material del trabajo de grado".
  3. Arrastre los dos .zip a la zona de adjuntos.
  4. En el cuerpo de la Release, pegue el contenido de
     docs/08-ETICA-Y-PRIVACIDAD.md, seccion "Condiciones de uso".
  5. Publique.

Por que una Release y no el repositorio: un adjunto de Release se puede
borrar y deja de estar disponible. Un archivo que entra al historial de Git
sobrevive en cada clon y en cada bifurcacion que alguien haya hecho, y no se
puede retirar. Con material clinico, esa diferencia importa.

Despues de publicar, enlace la Release desde docs/07-LOS-DATOS.md.
FIN_TXT
  ok "para_la_release/LEEME.txt"
  avisar "para_la_release/ esta excluido por .gitignore: no entra al repositorio"
else
  mkdir -p "$REPO/datos/ccjn/hojas" "$REPO/datos/lectura_ciega/ecg"
  cp -p "$TRABAJO/hojas_cohorte"/*.pdf "$REPO/datos/ccjn/hojas/"
  cp -p "$TRABAJO/hojas_lectura_ciega"/*.pdf "$REPO/datos/lectura_ciega/ecg/"
  ok "datos/ccjn/hojas/            $(du -sh "$REPO/datos/ccjn/hojas" | cut -f1)"
  ok "datos/lectura_ciega/ecg/     $(du -sh "$REPO/datos/lectura_ciega/ecg" | cut -f1)"
  avisar "esto entrara al historial de Git y no se podra retirar"
  det "1. Borre de .gitignore las lineas datos/ccjn/hojas/ y"
  det "   datos/lectura_ciega/ecg/ (estan excluidas a proposito)."
  det "2. git lfs install && git lfs track '*.pdf'   ANTES del primer git add."
fi

rm -rf "$TRABAJO"

# -----------------------------------------------------------------------------
titulo "7. Resumen"
# -----------------------------------------------------------------------------
echo "  Tamano del repositorio sin el material pesado:"
du -sh "$REPO" 2>/dev/null | sed 's/^/    /'
echo
echo "  Siguiente paso:"
echo "    bash scripts/prueba_de_humo.sh"
echo
echo "  Y antes de publicar, la lista de comprobacion de"
echo "    docs/08-ETICA-Y-PRIVACIDAD.md, seccion \"Lista de comprobacion antes"
echo "    de publicar\", punto por punto. El paso 6 (mirar la hoja de contacto"
echo "    con los ojos) no se puede automatizar y es el que mas importa."
echo "========================================================================"
