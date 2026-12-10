"""Renderiza un ECG del dataset como impresion clinica (PDF vectorial y PNG).

Sirve de banco de pruebas del digitalizador: como la señal de partida se
conoce, se puede medir cuanto error introduce la vuelta imagen -> señal, cosa
imposible con un ECG escaneado real.

Reproduce el formato de impresion habitual: 3 filas x 4 columnas con 2,5 s de
cada derivacion, mas una tira de ritmo de 10 s de la derivacion II, sobre
cuadricula de 25 mm/s y 10 mm/mV.

Uso:
    python tools/ecg_a_imagen.py ECG.csv salida.pdf
    python tools/ecg_a_imagen.py ECG.csv salida.png --dpi 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from afdet.config import LEAD_NAMES, SAMPLING_RATE_HZ
from afdet.data import read_ecg_csv

LAYOUT = [["I", "II", "III"], ["aVR", "aVL", "aVF"],
          ["V1", "V2", "V3"], ["V4", "V5", "V6"]]

MM_POR_S = 25.0
MM_POR_MV = 10.0


def _cuadricula(ax, ancho_mm: float, alto_mm: float) -> None:
    """Cuadricula de papel de ECG: 1 mm fina, 5 mm gruesa, en rojo."""
    for paso, color, ancho in ((1.0, "#f4b8b0", 0.4), (5.0, "#e8897c", 0.8)):
        for x in np.arange(0, ancho_mm + paso / 2, paso):
            ax.axvline(x, color=color, lw=ancho, zorder=0)
        for y in np.arange(0, alto_mm + paso / 2, paso):
            ax.axhline(y, color=color, lw=ancho, zorder=0)


def render(entrada: Path, salida: Path, *, fuente: str = "denoised",
           dpi: int = 200, con_tira: bool = True) -> Path:
    x = read_ecg_csv(entrada, fuente)                  # (12, 5000) microvoltios
    mv = x / 1000.0
    fs = SAMPLING_RATE_HZ

    n_filas = 3
    seg_col = 2.5
    ancho_mm = 4 * seg_col * MM_POR_S                  # 250 mm = 10 s
    alto_fila_mm = 40.0
    alto_mm = n_filas * alto_fila_mm + (alto_fila_mm if con_tira else 0)

    fig, ax = plt.subplots(figsize=(ancho_mm / 25.4, alto_mm / 25.4))
    _cuadricula(ax, ancho_mm, alto_mm)

    # Filas de arriba abajo; el eje y se invierte al final.
    for fila in range(n_filas):
        centro_y = alto_mm - (fila + 0.5) * alto_fila_mm
        for col in range(4):
            lead = LAYOUT[col][fila]
            k = LEAD_NAMES.index(lead)
            i0, i1 = int(col * seg_col * fs), int((col + 1) * seg_col * fs)
            trozo = mv[k, i0:i1]

            t_mm = col * seg_col * MM_POR_S + np.arange(len(trozo)) / fs * MM_POR_S
            ax.plot(t_mm, centro_y + trozo * MM_POR_MV, color="#101010", lw=1.0, zorder=3)
            ax.text(col * seg_col * MM_POR_S + 2, centro_y + alto_fila_mm / 2 - 5,
                    lead, fontsize=9, fontweight="bold", color="#101010", zorder=4)

    if con_tira:
        k = LEAD_NAMES.index("II")
        centro_y = alto_mm - (n_filas + 0.5) * alto_fila_mm
        t_mm = np.arange(mv.shape[1]) / fs * MM_POR_S
        ax.plot(t_mm, centro_y + mv[k] * MM_POR_MV, color="#101010", lw=1.0, zorder=3)
        ax.text(2, centro_y + alto_fila_mm / 2 - 5, "II",
                fontsize=9, fontweight="bold", color="#101010", zorder=4)

    ax.set_xlim(0, ancho_mm)
    ax.set_ylim(0, alto_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    salida.parent.mkdir(parents=True, exist_ok=True)
    # En PDF matplotlib guarda las trazas como trayectorias vectoriales, que es
    # justo lo que el digitalizador intenta aprovechar antes de rasterizar.
    fig.savefig(salida, dpi=dpi, facecolor="white")
    plt.close(fig)
    return salida


def main() -> None:
    p = argparse.ArgumentParser(description="ECG del dataset -> impresion clinica.")
    p.add_argument("entrada", type=Path)
    p.add_argument("salida", type=Path)
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--fuente", default="denoised", choices=["denoised", "raw"])
    p.add_argument("--sin-tira", action="store_true",
                   help="Sin tira de ritmo: solo 2,5 s por derivacion")
    a = p.parse_args()

    ruta = render(a.entrada, a.salida, fuente=a.fuente, dpi=a.dpi,
                  con_tira=not a.sin_tira)
    print(f"Escrito {ruta}  ({ruta.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
