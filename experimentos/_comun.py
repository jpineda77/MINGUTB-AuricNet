"""Utilidades compartidas por los experimentos.

Resuelve la raíz del repositorio, localiza los datos y los modelos, y da
funciones de impresión para que todos los experimentos se vean igual.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

DATOS = RAIZ / "datos"
MODELOS = RAIZ / "modelos"
SALIDA = RAIZ / "salidas"
SALIDA.mkdir(exist_ok=True)

FS = 500

# --------------------------------------------------------------------------
# Presentación
# --------------------------------------------------------------------------

ANCHO = 74


def titulo(texto: str) -> None:
    print()
    print("=" * ANCHO)
    print(texto)
    print("=" * ANCHO)


def paso(n: int, texto: str) -> None:
    print(f"\n[{n}] {texto}")
    print("-" * ANCHO)


def nota(texto: str) -> None:
    for linea in _envolver(texto):
        print(f"    {linea}")


def esperado(texto: str) -> None:
    print("\n  >> Qué deberías ver:")
    for linea in _envolver(texto, ANCHO - 6):
        print(f"     {linea}")


def _envolver(texto: str, ancho: int = ANCHO - 4):
    palabras, linea, lineas = texto.split(), "", []
    for p in palabras:
        if len(linea) + len(p) + 1 > ancho:
            lineas.append(linea)
            linea = p
        else:
            linea = f"{linea} {p}".strip()
    if linea:
        lineas.append(linea)
    return lineas


def guardar_figura(fig, nombre: str) -> Path:
    destino = SALIDA / nombre
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    print(f"\n    Figura guardada en  salidas/{nombre}")
    return destino


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------

#: Un registro por ritmo, tomados del conjunto de prueba. Los tres primeros
#: son los que usan los experimentos por omision: fibrilacion, el ritmo
#: normal con el que compararla, y el aleteo, que es el modo de fallo
#: conocido del modelo. Los demas estan para que se pueda probar el detector
#: y los descriptores sobre ritmos con frecuencias muy distintas.
EJEMPLOS = {
    "afib": "AFIB - Fibrilacion auricular.csv",
    "sinusal": "SR - Ritmo sinusal.csv",
    "aleteo": "AF - Flutter auricular.csv",
    "bradicardia": "SB - Bradicardia sinusal.csv",
    "taquicardia": "ST - Taquicardia sinusal.csv",
    "arritmia_sinusal": "SA - Arritmia sinusal.csv",
    "taq_auricular": "AT - Taquicardia auricular.csv",
    "taq_supraventricular": "SVT - Taquicardia supraventricular.csv",
    "reentrada_nodal": "AVNRT - Taquicardia por reentrada nodal.csv",
}


def ruta_ejemplo(clave: str = "afib") -> Path:
    """Devuelve la ruta de un registro de ejemplo incluido en el repositorio."""
    d = DATOS / "ejemplos"
    if clave not in EJEMPLOS:
        raise SystemExit(
            f"Ejemplo desconocido: {clave!r}. Opciones: {', '.join(EJEMPLOS)}")
    p = d / EJEMPLOS[clave]
    if not p.exists():
        # Tolera los nombres con tilde del paquete original.
        alternativas = list(d.glob(EJEMPLOS[clave].split(" - ")[0] + " - *.csv"))
        if alternativas:
            return alternativas[0]
        raise SystemExit(
            f"No encuentro {p}.\n"
            f"Ejecuta primero:  python scripts/verificar_entorno.py")
    return p


def leer_csv_ecg(ruta: Path) -> np.ndarray:
    """Lee un CSV de ECG y devuelve (12, n) en microvoltios.

    Acepta con cabecera y sin ella, y también transpuesto.
    """
    import pandas as pd

    with open(ruta, encoding="utf-8-sig") as fh:
        primera = fh.readline().split(",")[0].strip()
    try:
        float(primera)
        cabecera = None
    except ValueError:
        cabecera = 0

    x = pd.read_csv(ruta, header=cabecera).to_numpy(dtype=np.float64)
    if x.shape[1] != 12 and x.shape[0] == 12:
        x = x.T
    if x.shape[1] != 12:
        raise SystemExit(f"{ruta.name}: se esperaban 12 derivaciones, "
                         f"hay {x.shape[1]}")
    return np.ascontiguousarray(x.T)


def hay_modelo() -> Path | None:
    """Devuelve el directorio del modelo entregable si está disponible."""
    for nombre in ("entregable", "derivacion_ii"):
        d = MODELOS / nombre
        if (d / "best.pt").exists() and (d / "training.json").exists():
            return d
    return None


def exigir_modelo() -> Path:
    d = hay_modelo()
    if d is None:
        raise SystemExit(
            "No encuentro ningún modelo en modelos/.\n"
            "Los pesos se distribuyen en la release del repositorio.\n"
            "Descárgalos y colócalos en  modelos/entregable/best.pt  y\n"
            "modelos/entregable/training.json, o ejecuta\n"
            "  python scripts/verificar_entorno.py  para ver qué falta.")
    return d
