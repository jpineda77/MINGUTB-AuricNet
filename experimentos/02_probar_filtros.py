"""Experimento 2 — Jugar con los filtros.

Aplica a la misma señal los filtros del proyecto, con los parámetros que
tú elijas, y mide qué le hace cada uno. Incluye la comparación entre
filtrado de fase cero y filtrado en una sola pasada, que es la decisión de
diseño más importante de esta etapa.

    python experimentos/02_probar_filtros.py
    python experimentos/02_probar_filtros.py --bajo 0.5 --alto 40 --orden 4
    python experimentos/02_probar_filtros.py --alto 20   # el filtro del equipo
    python experimentos/02_probar_filtros.py --notch 60  # red de 60 Hz
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal as sps

from _comun import (EJEMPLOS, FS, esperado, guardar_figura, leer_csv_ecg,
                    nota, paso, ruta_ejemplo, titulo)
from afdet.preprocess import bandpass, normalize, notch, resample
from afdet.config import LEAD_NAMES

NAVY, ROJO, VERDE, GRIS = "#2C4293", "#D03B3B", "#4A9A3A", "#8A8A8A"


def energia_por_banda(x, fs=FS):
    f, p = sps.welch(x, fs=fs, nperseg=min(2048, len(x)))
    bandas = [(0, 0.5, "deriva (<0,5 Hz)"), (0.5, 5, "onda P y T (0,5-5)"),
              (5, 15, "complejo QRS (5-15)"), (15, 40, "detalle (15-40)"),
              (40, 60, "ruido (40-60)"), (60, fs / 2, "alta (>60)")]
    total = np.trapezoid(p, f) if hasattr(np, "trapezoid") else np.trapz(p, f)
    out = []
    for lo, hi, nombre in bandas:
        m = (f >= lo) & (f < hi)
        e = (np.trapezoid(p[m], f[m]) if hasattr(np, "trapezoid")
             else np.trapz(p[m], f[m])) if m.sum() > 1 else 0.0
        out.append((nombre, 100 * e / total if total else 0.0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ritmo", default="afib", choices=list(EJEMPLOS))
    ap.add_argument("--archivo", type=Path, default=None)
    ap.add_argument("--derivacion", default="II")
    ap.add_argument("--bajo", type=float, default=0.5, help="corte inferior (Hz)")
    ap.add_argument("--alto", type=float, default=40.0, help="corte superior (Hz)")
    ap.add_argument("--orden", type=int, default=4, help="orden del Butterworth")
    ap.add_argument("--notch", type=float, default=0.0,
                    help="frecuencia de red a suprimir (0 = no aplicar)")
    ap.add_argument("--remuestrear", type=int, default=0,
                    help="frecuencia de destino (0 = no remuestrear)")
    a = ap.parse_args()

    ruta = a.archivo or ruta_ejemplo(a.ritmo)
    k = LEAD_NAMES.index(a.derivacion)
    titulo(f"EXPERIMENTO 2 — Los filtros\n{ruta.name}, derivación {a.derivacion}")

    x = leer_csv_ecg(ruta)
    cruda = x[k].copy()

    paso(1, f"Pasa-banda Butterworth de orden {a.orden}, "
            f"{a.bajo:g} a {a.alto:g} Hz, fase cero")
    filtrada = bandpass(x, fs=FS, low=a.bajo, high=a.alto, order=a.orden)[k]
    print(f"    {'':24} {'cruda':>12} {'filtrada':>12} {'cambio':>10}")
    for nombre, f1, f2 in (
            ("pico a pico (uV)", np.ptp(cruda), np.ptp(filtrada)),
            ("desviación típica", cruda.std(), filtrada.std()),
            ("media", cruda.mean(), filtrada.mean())):
        d = (100 * (f2 - f1) / f1) if f1 else 0.0
        print(f"    {nombre:<24} {f1:>12.1f} {f2:>12.1f} {d:>9.1f} %")

    print(f"\n    Reparto de energía por banda (porcentaje del total):")
    print(f"    {'banda':<24} {'cruda':>9} {'filtrada':>9}")
    for (nb, e1), (_, e2) in zip(energia_por_banda(cruda),
                                 energia_por_banda(filtrada)):
        print(f"    {nb:<24} {e1:>8.1f}% {e2:>8.1f}%")
    esperado("La deriva por debajo de 0,5 Hz casi desaparece y la energía "
             "por encima del corte superior también. La media se va a cero. "
             "Prueba con --alto 20 para reproducir el filtro que aplica el "
             "electrocardiógrafo de la cohorte clínica y compara.")

    paso(2, "Fase cero frente a una sola pasada: por qué importa")
    nyq = FS / 2
    b, aa = sps.butter(a.orden, [a.bajo / nyq, a.alto / nyq], btype="band")
    una_pasada = sps.lfilter(b, aa, cruda)
    desplazamiento = _retardo(cruda, filtrada), _retardo(cruda, una_pasada)
    print(f"    Desplazamiento del máximo respecto de la señal cruda:")
    print(f"      filtfilt (dos pasadas, fase cero)   {desplazamiento[0]:>6.1f} ms")
    print(f"      lfilter  (una pasada)               {desplazamiento[1]:>6.1f} ms")
    esperado("El filtrado de fase cero deja el complejo donde estaba; el de "
             "una pasada lo desplaza varios milisegundos. Ese desplazamiento "
             "depende de la frecuencia, de modo que desalinea unas "
             "derivaciones frente a otras, y el modelo aprende relaciones "
             "temporales entre derivaciones.")

    if a.notch:
        paso(3, f"Supresión de red a {a.notch:g} Hz")
        sn = notch(x, fs=FS, freq=a.notch, q=30.0)[k]
        print(f"    desviación típica  {filtrada.std():.1f} -> {sn.std():.1f}")
        esperado("Sobre una señal limpia el cambio es pequeño. Este filtro "
                 "solo tiene efecto visible si hay interferencia real.")
        filtrada = sn

    if a.remuestrear:
        paso(4, f"Remuestreo a {a.remuestrear} Hz")
        if FS % a.remuestrear:
            print(f"    RECHAZADO: {FS} no es múltiplo de {a.remuestrear}.")
            nota("Es deliberado. Interpolar funcionaría siempre y fallaría en "
                 "silencio: introduce un error de posición en cada pico R que "
                 "se propaga a RMSSD y a los índices de Poincaré.")
        else:
            r = resample(x, FS, a.remuestrear)[k]
            print(f"    muestras  {len(filtrada)} -> {len(r)}")
            print(f"    resolución temporal  {1000/FS:.1f} ms -> "
                  f"{1000/a.remuestrear:.1f} ms por muestra")
            esperado("La resolución temporal se degrada, y esa es exactamente "
                     "la causa de que la herramienta rebaje la fiabilidad de "
                     "los descriptores de RR en registros de menor frecuencia.")

    paso(5, "Normalización por registro")
    z = normalize(np.atleast_2d(filtrada), "zscore")[0]
    r = normalize(np.atleast_2d(filtrada), "robust")[0]
    print(f"    {'':22} {'media':>10} {'desv.':>10} {'mín':>9} {'máx':>9}")
    for nombre, v in (("sin normalizar", filtrada), ("puntuación z", z),
                      ("robusta (mediana/IQR)", r)):
        print(f"    {nombre:<22} {v.mean():>10.3f} {v.std():>10.3f} "
              f"{v.min():>9.2f} {v.max():>9.2f}")
    esperado("Tras la puntuación z la media es 0 y la desviación 1. Los "
             "estadísticos salen de este registro y de ninguno más: por eso "
             "no hay forma de que la normalización filtre información entre "
             "particiones, y por eso un ECG nuevo se normaliza solo.")

    paso(6, "Figura comparativa")
    t = np.arange(len(cruda)) / FS
    m = t <= 4
    fig, ejes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    for ax, (v, tit, c) in zip(ejes, [
            (cruda, "Cruda", GRIS),
            (filtrada, f"Pasa-banda {a.bajo:g}-{a.alto:g} Hz, fase cero", NAVY),
            (una_pasada, "El mismo filtro en una sola pasada (desplaza)", ROJO),
            (z, "Normalizada (puntuación z)", VERDE)]):
        ax.plot(t[m], np.asarray(v)[m], color=c, lw=0.9)
        ax.set_title(tit, fontsize=10, loc="left")
        ax.grid(alpha=0.18, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ejes[-1].set_xlabel("tiempo (s)")
    fig.tight_layout()
    guardar_figura(fig, f"02_filtros_{a.ritmo}_{a.bajo:g}-{a.alto:g}Hz.png")
    plt.close(fig)

    nota("")
    nota("Cosas que vale la pena probar:")
    nota("  --alto 20      el filtro del electrocardiógrafo de la cohorte")
    nota("  --bajo 1.0     recorta la deriva más agresivamente, y de paso")
    nota("                 empieza a comerse las ondas f de la fibrilación")
    nota("  --orden 8      más selectivo y más propenso a oscilar")
    nota("")
    nota("Siguiente:  python experimentos/03_detector_paso_a_paso.py")


def _retardo(a, b):
    """Desplazamiento en ms del máximo de b respecto del de a."""
    return (int(np.argmax(np.abs(b))) - int(np.argmax(np.abs(a)))) * 1000.0 / FS


if __name__ == "__main__":
    main()
