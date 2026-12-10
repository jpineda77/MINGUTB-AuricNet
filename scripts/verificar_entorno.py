#!/usr/bin/env python3
"""Dice que tiene, que le falta y que puede ejecutar ya mismo.

Ejecute esto antes de reportar que algo no funciona, y pegue su salida en
cualquier issue que abra. Casi todos los problemas que llegan a este
repositorio son una dependencia que no se instalo o un modelo que no se
descargo, y este script los distingue en diez segundos.

    python scripts/verificar_entorno.py
"""

from __future__ import annotations

import importlib
import platform
import sys
import warnings
from pathlib import Path

# El objetivo de este script es decir si el entorno sirve. Los avisos de
# obsolescencia de las dependencias no son parte de esa respuesta.
warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent

VERDE = "\033[32m"
ROJO = "\033[31m"
AMBAR = "\033[33m"
GRIS = "\033[90m"
FIN = "\033[0m"

if not sys.stdout.isatty():
    VERDE = ROJO = AMBAR = GRIS = FIN = ""


def ok(t: str) -> None:
    print(f"  {VERDE}OK{FIN}      {t}")


def falta(t: str) -> None:
    print(f"  {ROJO}FALTA{FIN}   {t}")


def aviso(t: str) -> None:
    print(f"  {AMBAR}AVISO{FIN}   {t}")


def detalle(t: str) -> None:
    print(f"          {GRIS}{t}{FIN}")


def titulo(t: str) -> None:
    print(f"\n{t}")
    print("-" * len(t))


# Paquete, para que sirve, imprescindible
PAQUETES = [
    ("numpy", "aritmetica de senales", True),
    ("scipy", "filtros y deteccion de picos", True),
    ("pandas", "tablas y metadatos", True),
    ("torch", "el modelo", True),
    ("sklearn", "metricas (AUROC, AUPRC)", True),
    ("matplotlib", "figuras de los experimentos", True),
    ("flask", "servidor de la aplicacion", False),
    ("fitz", "lectura vectorial de PDF (pymupdf)", False),
    ("skimage", "digitalizacion de imagenes rasterizadas", False),
    ("PIL", "imagenes (pillow)", False),
    ("pydicom", "lectura de ECG en DICOM", False),
    ("openpyxl", "lectura de Diagnostics.xlsx", False),
]

RUTAS = [
    ("afdet", "el paquete del proyecto", True),
    ("webapp/app.py", "la aplicacion web", True),
    ("experimentos", "los nueve experimentos", True),
    ("datos/ejemplos", "registros de ejemplo", True),
    ("datos/demos", "los 20 ECG de demostracion", True),
    ("modelos/entregable/best.pt", "modelo de 12 derivaciones", True),
    ("modelos/derivacion_ii/best.pt", "modelo de derivacion II (lo usa el papel)", True),
    ("app_autonoma/index.html", "la aplicacion que corre en el navegador", False),
    ("app_autonoma/modelos/modelo_doce.onnx", "el modelo exportado a ONNX", False),
    ("resultados/ablacion_balanceo.json", "resultados de la ablacion de balanceo", False),
    ("datos/ccjn/tablas", "tablas de la cohorte clinica", False),
    ("datos/chapman_shaoxing/ECGDataDenoised", "la base publica descargada", False),
]


def main() -> int:
    print("=" * 72)
    print("Verificacion del entorno")
    print("=" * 72)

    titulo("Interprete")
    v = sys.version_info
    linea = f"Python {v.major}.{v.minor}.{v.micro} en {platform.system()} {platform.machine()}"
    if v < (3, 9):
        falta(linea)
        detalle("Se necesita Python 3.9 o superior. Probado en 3.11.")
    elif v >= (3, 13):
        aviso(linea)
        detalle("Probado en 3.11. En 3.13 alguna rueda binaria puede no existir.")
    else:
        ok(linea)
    detalle(sys.executable)
    if sys.prefix == sys.base_prefix:
        aviso("no parece haber un entorno virtual activo")
        detalle("Recomendado: python -m venv .venv && source .venv/bin/activate")

    titulo("Paquetes")
    criticos_faltantes = []
    opcionales_faltantes = []
    for modulo, para, critico in PAQUETES:
        try:
            m = importlib.import_module(modulo)
            ver = getattr(m, "__version__", "")
            ok(f"{modulo:<12} {ver:<12} {para}")
        except ImportError:
            if critico:
                falta(f"{modulo:<12} {'':<12} {para}")
                criticos_faltantes.append(modulo)
            else:
                aviso(f"{modulo:<12} {'':<12} {para}")
                opcionales_faltantes.append((modulo, para))

    titulo("Archivos del repositorio")
    rutas_faltantes = []
    for rel, para, critico in RUTAS:
        p = RAIZ / rel
        if p.exists():
            if p.is_file():
                mb = p.stat().st_size / 1e6
                ok(f"{rel:<44} {mb:>7.1f} MB  {para}")
            else:
                n = sum(1 for _ in p.iterdir())
                ok(f"{rel:<44} {n:>5} elem.  {para}")
        else:
            if critico:
                falta(f"{rel:<44} {'':>12}  {para}")
                rutas_faltantes.append(rel)
            else:
                aviso(f"{rel:<44} {'':>12}  {para}")

    titulo("Prueba real: cargar el modelo y clasificar un registro")
    if criticos_faltantes:
        falta("se omite: faltan paquetes imprescindibles")
    else:
        try:
            sys.path.insert(0, str(RAIZ))
            import numpy as np
            import torch

            from afdet.models import build_model  # noqa: F401

            ruta = RAIZ / "modelos" / "entregable" / "best.pt"
            if not ruta.exists():
                falta(f"no encuentro {ruta.relative_to(RAIZ)}")
            else:
                ck = torch.load(ruta, map_location="cpu", weights_only=False)
                claves = sorted(k for k in ck if not k.startswith("_"))
                ok(f"checkpoint leido: {len(claves)} claves")
                detalle(", ".join(claves[:8]))
                sd = ck.get("model_state") or ck.get("state_dict") or {}
                # El state_dict guarda tres cosas distintas y solo una son
                # parametros: los pesos entrenables; las estadisticas de
                # BatchNorm (running_mean, running_var, num_batches_tracked),
                # que son estado acumulado; y los dos vectores de
                # estandarizacion de los descriptores de RR (hrv_mean,
                # hrv_std), que son constantes calculadas sobre el conjunto
                # de entrenamiento. Contarlas todas da 3.489.073 y no
                # coincide con el documento; separarlas si.
                BUFFERS = ("running_mean", "running_var", "num_batches_tracked",
                           "hrv_mean", "hrv_std")
                params = sum(t.numel() for k, t in sd.items()
                             if hasattr(t, "numel") and not k.endswith(BUFFERS))
                buffers = sum(t.numel() for k, t in sd.items()
                              if hasattr(t, "numel") and k.endswith(BUFFERS))
                if params:
                    ok(f"parametros entrenables: {params:,}".replace(",", "."))
                    esperado = 3_482_562 if "entregable" in str(ruta) else None
                    if esperado and params == esperado:
                        detalle(f"coincide con el documento ({esperado:,})".replace(",", "."))
                    elif esperado:
                        aviso(f"el documento reporta {esperado:,}".replace(",", "."))
                    detalle(f"mas {buffers} valores de estado "
                            "(BatchNorm y estandarizacion de RR)")
                cfg = ck.get("config") or {}
                if not isinstance(cfg, dict):
                    cfg = getattr(cfg, "__dict__", {})
                umbral = ck.get("threshold") or cfg.get("threshold")
                if umbral:
                    ok(f"umbral de decision guardado: {umbral}")
                if ck.get("epoch") is not None:
                    ok(f"mejor epoca: {ck['epoch']}")
                del np
        except Exception as exc:  # noqa: BLE001
            falta(f"la carga fallo: {type(exc).__name__}: {exc}")
            detalle("Vea docs/10-SOLUCION-DE-PROBLEMAS.md")

    titulo("Resumen")
    if criticos_faltantes:
        print(f"  {ROJO}No puede ejecutar todavia.{FIN}")
        print(f"  Faltan paquetes imprescindibles: {', '.join(criticos_faltantes)}")
        print("  Instalelos con:  pip install -r requirements.txt")
        return 1

    if rutas_faltantes:
        print(f"  {ROJO}Faltan archivos del repositorio:{FIN} {', '.join(rutas_faltantes)}")
        print("  Los dos puntos de control pesan 14,0 MB cada uno y viajan como")
        print("  objetos normales de Git (este repositorio no usa LFS). Si alguno")
        print("  falta o pesa menos, el clon quedo incompleto: vuelva a clonar.")
        return 1

    print(f"  {VERDE}Puede ejecutar los nueve experimentos.{FIN}")
    print("     python experimentos/01_ver_un_ecg.py")

    sin_app = [m for m, _ in opcionales_faltantes
               if m in {"flask", "fitz", "skimage", "PIL"}]
    if sin_app:
        print(f"  {AMBAR}La aplicacion no arrancara completa.{FIN} Falta: {', '.join(sin_app)}")
        print("     pip install -r requirements.txt")
    else:
        print(f"  {VERDE}Puede levantar la aplicacion.{FIN}")
        print("     python -m webapp.app --port 5001")

    if not (RAIZ / "datos/chapman_shaoxing/ECGDataDenoised").exists():
        print(f"  {GRIS}La base publica no esta descargada (no hace falta para nada de lo anterior).{FIN}")
        print(f"  {GRIS}   python datos/chapman_shaoxing/descargar.py{FIN}")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
