"""Experimento 1 — Ver un electrocardiograma por dentro.

El punto de partida. Carga un registro de doce derivaciones, dice qué es
exactamente lo que hay dentro del archivo, y lo dibuja.

    python experimentos/01_ver_un_ecg.py
    python experimentos/01_ver_un_ecg.py --ritmo aleteo
    python experimentos/01_ver_un_ecg.py --archivo mi_ecg.csv --derivacion V1
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _comun import (EJEMPLOS, FS, esperado, guardar_figura, leer_csv_ecg,
                    nota, paso, ruta_ejemplo, titulo)
from afdet.config import LEAD_NAMES

NAVY = "#2C4293"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ritmo", default="afib", choices=list(EJEMPLOS),
                    help="Registro de ejemplo (por defecto: afib)")
    ap.add_argument("--archivo", type=Path, default=None,
                    help="Un CSV propio, en lugar del ejemplo")
    ap.add_argument("--derivacion", default="II",
                    help="Derivación a ampliar (por defecto: II)")
    a = ap.parse_args()

    ruta = a.archivo or ruta_ejemplo(a.ritmo)
    titulo(f"EXPERIMENTO 1 — Ver un ECG por dentro\n{ruta.name}")

    paso(1, "Qué hay dentro del archivo")
    x = leer_csv_ecg(ruta)
    n_der, n_mues = x.shape
    print(f"    Derivaciones        {n_der}")
    print(f"    Muestras            {n_mues}")
    print(f"    Frecuencia asumida  {FS} Hz")
    print(f"    Duración            {n_mues / FS:.1f} s")
    print(f"    Tipo de dato        {x.dtype}")
    print(f"    Unidades            microvoltios")
    esperado("12 derivaciones, 5000 muestras, 10,0 segundos. Si tu archivo "
             "tiene otra forma, el lector la corrige o te dice exactamente "
             "qué esperaba.")

    paso(2, "Rango de cada derivación")
    print(f"    {'derivación':<12} {'mínimo':>10} {'máximo':>10} "
          f"{'pico a pico':>12} {'desv. típica':>13}")
    for i, nombre in enumerate(LEAD_NAMES[:n_der]):
        v = x[i]
        print(f"    {nombre:<12} {v.min():>10.0f} {v.max():>10.0f} "
              f"{np.ptp(v):>12.0f} {v.std():>13.1f}")
    esperado("Valores de cientos a algunos miles de microvoltios. Un rango "
             "pico a pico de unos 1.000 uV en la derivación II es lo normal. "
             "Esta tabla es la razón por la que el detector de picos R usa un "
             "umbral proporcional a la señal y no uno absoluto: un umbral fijo "
             "de 0,5 no descarta nada aquí.")

    paso(3, "Dibujar las doce derivaciones")
    t = np.arange(n_mues) / FS
    fig, ejes = plt.subplots(12, 1, figsize=(11, 13), sharex=True)
    for i, (ax, nombre) in enumerate(zip(ejes, LEAD_NAMES)):
        ax.plot(t, x[i], color=NAVY, lw=0.7)
        ax.set_ylabel(nombre, fontsize=9, rotation=0, ha="right", va="center")
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.15, lw=0.4)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ejes[-1].set_xlabel("tiempo (s)", fontsize=10)
    fig.suptitle(f"{ruta.stem}  —  12 derivaciones, {n_mues / FS:.0f} s a {FS} Hz",
                 fontsize=11)
    fig.tight_layout()
    guardar_figura(fig, f"01_doce_derivaciones_{a.ritmo}.png")
    plt.close(fig)

    paso(4, f"Ampliar la derivación {a.derivacion}")
    if a.derivacion not in LEAD_NAMES:
        raise SystemExit(f"Derivación desconocida: {a.derivacion}. "
                         f"Opciones: {', '.join(LEAD_NAMES)}")
    k = LEAD_NAMES.index(a.derivacion)
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(t, x[k], color=NAVY, lw=0.9)
    ax.set_xlabel("tiempo (s)")
    ax.set_ylabel("microvoltios")
    ax.set_title(f"Derivación {a.derivacion}")
    ax.grid(alpha=0.2, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    guardar_figura(fig, f"01_derivacion_{a.derivacion}_{a.ritmo}.png")
    plt.close(fig)

    nota("")
    nota("Mira la separación entre complejos en la derivación II. Si es "
         "visiblemente desigual, estás viendo fibrilación auricular; eso es "
         "literalmente lo que el modelo aprende a detectar.")
    nota("")
    nota("Siguiente:  python experimentos/02_probar_filtros.py")


if __name__ == "__main__":
    main()
