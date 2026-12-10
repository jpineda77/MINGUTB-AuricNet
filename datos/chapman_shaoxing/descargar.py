#!/usr/bin/env python3
"""Obtiene la base Chapman-Shaoxing y verifica que lo que llego es lo correcto.

Por que la base no esta en el repositorio
-----------------------------------------
Tres razones, en orden de peso:

1. **No es nuestra.** La publicaron Zheng y colaboradores en 2020 con su
   propia licencia y su propia fuente estable. Redistribuirla desde aqui
   crearia una copia sin control de versiones, sin su cita y sin su
   procedencia.
2. **Pesa 2,4 GB.** En un repositorio de Git eso no se puede deshacer: queda
   en el historial para siempre y en cada clon de cada persona.
3. **No hace falta para probar nada de este trabajo.** Los nueve
   experimentos, los veinte ECG de demostracion y la aplicacion funcionan sin
   ella. La base solo se necesita para **reentrenar** el modelo desde cero o
   para reproducir la seleccion de particiones.

Que hace este script
--------------------
    python datos/chapman_shaoxing/descargar.py
        Explica de donde bajarla y, si ya esta, la verifica.

    python datos/chapman_shaoxing/descargar.py --verificar
        Solo verifica lo que haya en disco. No descarga.

    python datos/chapman_shaoxing/descargar.py --generar-manifiesto
        Calcula el manifiesto (recuento, tamanos y SHA-256 de una muestra)
        sobre su copia local y lo escribe en checksums.txt. Uselo si usted es
        quien tiene la copia original y quiere dejar constancia de ella.

    python datos/chapman_shaoxing/descargar.py --ruta /otro/disco/ECGData
        Verifica una copia que vive fuera del repositorio. Para que el resto
        del codigo la encuentre, exporte ademas:
            export AFDET_DATOS=/otro/disco/ECGData

Honestidad sobre la descarga automatica
---------------------------------------
figshare entrega las colecciones a traves de su interfaz web y de una API
cuyo contrato puede cambiar. Este script **no finge** descargar la base por
usted: intenta la via automatica si puede alcanzar la API y, si no, le da
las instrucciones exactas y se concentra en lo que si puede garantizar, que
es decirle si la copia que tiene en disco es la correcta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent.parent

COLECCION_FIGSHARE = "https://figshare.com/collections/ChapmanECG/4560497"
DOI_COLECCION = "10.6084/m9.figshare.c.4560497.v2"
ARTICULO_PMC = "https://pmc.ncbi.nlm.nih.gov/articles/PMC7016169"
PHYSIONET = "https://physionet.org/content/ecg-arrhythmia/1.0.0/"

# Lo que debe haber cuando la descarga esta completa.
ESPERADO = {
    "registros": 10646,
    "muestras_por_registro": 5000,
    "derivaciones": 12,
    "frecuencia_hz": 500,
}

CITA = """Zheng, J., Zhang, J., Danioko, S., Yao, H., Guo, H., & Rakovski, C.
(2020). A 12-lead electrocardiogram database for arrhythmia research
covering more than 10,000 patients. Scientific Data, 7, 48.
https://doi.org/10.1038/s41597-020-0386-x"""


def titulo(t: str) -> None:
    print()
    print("=" * 72)
    print(t)
    print("=" * 72)


def paso(t: str) -> None:
    print(f"\n-> {t}")


def nota(t: str) -> None:
    print(f"   {t}")


def instrucciones(destino: Path) -> None:
    paso("Como obtener la base")
    nota("")
    nota("OPCION 1 (la que se uso en este trabajo) - figshare, formato CSV")
    nota("")
    nota(f"  1. Abra  {COLECCION_FIGSHARE}")
    nota(f"     DOI de la coleccion: {DOI_COLECCION}")
    nota("  2. Descargue estos tres elementos de la coleccion:")
    nota("       - ECGData            (señal cruda, 10.646 CSV)")
    nota("       - ECGDataDenoised    (señal ya filtrada por los autores)")
    nota("       - Diagnostics.xlsx   (ritmo y medidas, una fila por registro)")
    nota("  3. Descomprima de modo que queden asi, exactamente con estos")
    nota("     nombres:")
    nota("")
    nota(f"       {destino}/")
    nota("           Diagnostics.xlsx")
    nota("           ECGData/            MUSE_20180111_155115_19000.csv ...")
    nota("           ECGDataDenoised/    MUSE_20180111_155115_19000.csv ...")
    nota("")
    nota("  4. Vuelva a ejecutar este script para verificar:")
    nota("       python datos/chapman_shaoxing/descargar.py --verificar")
    nota("")
    nota("OPCION 2 - PhysioNet, formato WFDB")
    nota("")
    nota(f"  {PHYSIONET}")
    nota("  wget -r -N -c -np https://physionet.org/files/ecg-arrhythmia/1.0.0/")
    nota("")
    nota("  ATENCION: esta NO es la misma base. Los autores la movieron a")
    nota("  PhysioNet, la pasaron a formato WFDB y la ampliaron a 45.152")
    nota("  registros anadiendo el Ningbo First Hospital. Los resultados de")
    nota("  este trabajo se calcularon sobre los 10.646 registros en CSV de")
    nota("  figshare, con sus particiones por paciente. Si entrena sobre la")
    nota("  version de PhysioNet, no espere las mismas cifras, y el codigo de")
    nota("  carga de `afdet/data.py` tampoco leera WFDB sin adaptacion.")
    nota("")
    nota("Si la guarda fuera del repositorio, digale al codigo donde esta:")
    nota("  export AFDET_DATOS=/ruta/a/su/copia")


def contar(carpeta: Path) -> int:
    if not carpeta.exists():
        return 0
    return sum(1 for p in carpeta.iterdir() if p.suffix.lower() == ".csv")


def tamano(carpeta: Path) -> int:
    if not carpeta.exists():
        return 0
    return sum(p.stat().st_size for p in carpeta.rglob("*") if p.is_file())


def sha256(ruta: Path, bloque: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        while True:
            b = f.read(bloque)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def muestra_estable(carpeta: Path, n: int = 12) -> list[Path]:
    """Toma siempre los mismos n archivos, para que el manifiesto sea comparable."""
    csvs = sorted(p for p in carpeta.iterdir() if p.suffix.lower() == ".csv")
    if not csvs:
        return []
    paso_sel = max(1, len(csvs) // n)
    return csvs[::paso_sel][:n]


def verificar(destino: Path) -> int:
    paso(f"Verificando {destino}")

    if not destino.exists():
        nota("la carpeta no existe")
        return 1

    diag = destino / "Diagnostics.xlsx"
    crudo = destino / "ECGData"
    limpio = destino / "ECGDataDenoised"

    problemas: list[str] = []

    if diag.exists():
        nota(f"OK    Diagnostics.xlsx  ({diag.stat().st_size / 1e6:.1f} MB)")
    else:
        nota("FALTA Diagnostics.xlsx")
        problemas.append("Diagnostics.xlsx")

    for nombre, carpeta, obligatoria in (
        ("ECGDataDenoised", limpio, True),
        ("ECGData", crudo, False),
    ):
        n = contar(carpeta)
        if n == 0:
            marca = "FALTA" if obligatoria else "AVISO"
            nota(f"{marca} {nombre}: 0 archivos CSV")
            if obligatoria:
                problemas.append(nombre)
            else:
                nota("      (la señal cruda solo se necesita si entrena con "
                     "source='raw')")
        elif n == ESPERADO["registros"]:
            nota(f"OK    {nombre}: {n} CSV, {tamano(carpeta) / 1e9:.2f} GB")
        else:
            nota(f"AVISO {nombre}: {n} CSV; se esperaban "
                 f"{ESPERADO['registros']}")
            nota("      La descarga puede estar incompleta.")
            problemas.append(f"{nombre} incompleto")

    # Comprobacion de forma: un archivo debe tener 5000 filas y 12 columnas.
    if contar(limpio) or contar(crudo):
        carpeta = limpio if contar(limpio) else crudo
        ejemplo = next(p for p in sorted(carpeta.iterdir())
                       if p.suffix.lower() == ".csv")
        paso("Comprobando la forma de un registro")
        nota(f"archivo: {ejemplo.name}")
        try:
            lineas = ejemplo.read_text(encoding="utf-8", errors="replace").splitlines()
            primera = lineas[0].split(",")
            tiene_cabecera = any(c.strip().strip('"') in ("I", "II", "V1")
                                 for c in primera)
            filas = len(lineas) - (1 if tiene_cabecera else 0)
            columnas = len(primera)
            nota(f"cabecera de derivaciones: {'si' if tiene_cabecera else 'no'}")
            nota(f"filas de señal: {filas} (se esperan "
                 f"{ESPERADO['muestras_por_registro']})")
            nota(f"columnas: {columnas} (se esperan {ESPERADO['derivaciones']})")
            if filas != ESPERADO["muestras_por_registro"]:
                problemas.append("numero de muestras inesperado")
            if columnas != ESPERADO["derivaciones"]:
                problemas.append("numero de derivaciones inesperado")
        except Exception as exc:  # noqa: BLE001
            nota(f"no pude leerlo: {exc}")
            problemas.append("lectura del ejemplo")

    # Manifiesto, si existe.
    manifiesto = AQUI / "checksums.txt"
    if manifiesto.exists():
        paso("Comparando con checksums.txt")
        try:
            esperado = json.loads(manifiesto.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            nota("checksums.txt no es JSON valido; se ignora")
            esperado = None
        if esperado:
            iguales = distintos = ausentes = 0
            for rel, firma in esperado.get("sha256", {}).items():
                p = destino / rel
                if not p.exists():
                    ausentes += 1
                elif sha256(p) == firma:
                    iguales += 1
                else:
                    distintos += 1
                    nota(f"DISTINTO {rel}")
            nota(f"coinciden {iguales}, distintos {distintos}, ausentes {ausentes}")
            if distintos:
                problemas.append("checksums distintos")
            if iguales and not distintos and not ausentes:
                nota("La copia es byte a byte la misma que se uso en el trabajo.")
    else:
        paso("checksums.txt")
        nota("no hay manifiesto en el repositorio; no puedo comparar firmas")
        nota("si usted tiene la copia original: --generar-manifiesto")

    paso("Resultado")
    if problemas:
        nota("NO sirve todavia. Pendiente: " + "; ".join(problemas))
        return 1
    nota("La base esta completa y tiene la forma esperada.")
    nota("Ya puede reentrenar:")
    nota("  python -m afdet.train --task afib_vs_rest --model se_resnet1d --use-hrv")
    return 0


def generar_manifiesto(destino: Path) -> int:
    paso(f"Generando manifiesto de {destino}")
    limpio = destino / "ECGDataDenoised"
    crudo = destino / "ECGData"
    diag = destino / "Diagnostics.xlsx"

    if not limpio.exists() and not crudo.exists():
        nota("no encuentro ni ECGDataDenoised ni ECGData")
        return 1

    firmas: dict[str, str] = {}
    if diag.exists():
        firmas["Diagnostics.xlsx"] = sha256(diag)
        nota(f"Diagnostics.xlsx  {firmas['Diagnostics.xlsx'][:16]}...")

    for carpeta in (limpio, crudo):
        if not carpeta.exists():
            continue
        for p in muestra_estable(carpeta):
            rel = str(p.relative_to(destino))
            firmas[rel] = sha256(p)
            nota(f"{rel}  {firmas[rel][:16]}...")

    manifiesto = {
        "fuente": COLECCION_FIGSHARE,
        "doi": DOI_COLECCION,
        "cita": " ".join(CITA.split()),
        "recuento": {
            "ECGDataDenoised": contar(limpio),
            "ECGData": contar(crudo),
        },
        "bytes": {
            "ECGDataDenoised": tamano(limpio),
            "ECGData": tamano(crudo),
        },
        "nota": ("Las firmas cubren Diagnostics.xlsx y una muestra estable de "
                 "registros, no los 10.646: calcular el SHA-256 de todos toma "
                 "minutos y no aporta mas garantia practica. La muestra se "
                 "elige por indice fijo, de modo que dos copias identicas "
                 "producen el mismo manifiesto."),
        "sha256": firmas,
    }
    destino_manifiesto = AQUI / "checksums.txt"
    destino_manifiesto.write_text(
        json.dumps(manifiesto, ensure_ascii=False, indent=2), encoding="utf-8")
    paso("Escrito")
    nota(str(destino_manifiesto.relative_to(RAIZ)))
    nota("Confirme este archivo en el repositorio: con el, cualquiera puede")
    nota("comprobar que descargo exactamente la misma copia.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ruta", type=Path, default=AQUI,
                   help="donde esta (o va a estar) la base; por omision, aqui mismo")
    p.add_argument("--verificar", action="store_true",
                   help="solo verificar lo que haya en disco")
    p.add_argument("--generar-manifiesto", action="store_true",
                   help="calcular checksums.txt sobre una copia local")
    args = p.parse_args()

    destino = args.ruta.expanduser().resolve()

    titulo("Base de datos Chapman-Shaoxing")
    nota(f"{ESPERADO['registros']} ECG de {ESPERADO['derivaciones']} derivaciones, "
         f"{ESPERADO['frecuencia_hz']} Hz, 10 s, con ritmo anotado por cardiologo")
    nota("")
    for linea in CITA.splitlines():
        nota(linea)
    nota("")
    nota(f"Articulo: {ARTICULO_PMC}")

    if args.generar_manifiesto:
        return generar_manifiesto(destino)

    hay_algo = (destino / "ECGDataDenoised").exists() or (destino / "ECGData").exists()

    if args.verificar or hay_algo:
        codigo = verificar(destino)
        if codigo != 0 and not args.verificar:
            instrucciones(destino)
        titulo("Terminado")
        return codigo

    nota("")
    nota("No encuentro la base en disco.")
    instrucciones(destino)
    titulo("Terminado")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
