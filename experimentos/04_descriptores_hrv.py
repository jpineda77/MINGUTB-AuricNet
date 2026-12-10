"""Experimento 4 — Las trece variables de variabilidad del RR.

Calcula los trece descriptores sobre los registros de ejemplo, los pone
uno al lado del otro, explica qué mide cada uno y dibuja los diagramas de
Poincaré. Es el experimento que enseña por qué estos trece y no otros.

    python experimentos/04_descriptores_hrv.py
    python experimentos/04_descriptores_hrv.py --archivo mi_ecg.csv
    python experimentos/04_descriptores_hrv.py --degradar 250
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _comun import (EJEMPLOS, FS, esperado, guardar_figura, leer_csv_ecg,
                    nota, paso, ruta_ejemplo, titulo)
from afdet.features import (FEATURE_NAMES, detect_r_peaks, hrv_features,
                            hrv_reliability)
from afdet.preprocess import resample

NAVY, GRIS = "#2C4293", "#8A8A8A"

QUE_MIDE = {
    "n_latidos": "Latidos detectados en la ventana",
    "frecuencia_cardiaca": "60000 / RR medio, en latidos por minuto",
    "rr_medio": "Duración media del intervalo RR",
    "sdnn": "Desviación típica de los RR: dispersión global",
    "rmssd": "Raíz cuadrática media de las diferencias sucesivas",
    "pnn50": "Fracción de diferencias sucesivas mayores de 50 ms",
    "cv_rr": "SDNN dividido por el RR medio: dispersión relativa",
    "entropia_shannon_rr": "Reparto de los RR entre 8 intervalos del histograma",
    "entropia_muestral": "Imprevisibilidad de la serie (necesita series largas)",
    "poincare_sd1": "Dispersión latido a latido (corto plazo)",
    "poincare_sd2": "Dispersión a largo plazo",
    "poincare_ratio": "SD1/SD2: cerca de 1 es nube difusa (fibrilación)",
    "indice_irregularidad": "Cambio típico entre latidos, relativo al RR medio",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archivo", type=Path, default=None,
                    help="Un CSV propio; si se omite, compara los ejemplos")
    ap.add_argument("--degradar", type=int, default=0,
                    help="Recalcula también a esta frecuencia (p. ej. 250) "
                         "para ver cómo se degradan los descriptores")
    a = ap.parse_args()

    titulo("EXPERIMENTO 4 — Las trece variables de variabilidad del RR")

    if a.archivo:
        registros = {a.archivo.stem: leer_csv_ecg(a.archivo)}
    else:
        registros = {}
        for clave in ("afib", "sinusal", "aleteo"):
            try:
                registros[clave] = leer_csv_ecg(ruta_ejemplo(clave))
            except SystemExit:
                pass
        if not registros:
            raise SystemExit("No encuentro registros de ejemplo en datos/ejemplos/")

    paso(1, "Serie de intervalos RR de cada registro")
    series = {}
    for nombre, x in registros.items():
        picos = detect_r_peaks(x, FS)
        rr = np.diff(picos) * (1000.0 / FS)
        series[nombre] = rr
        print(f"\n    {nombre}: {len(picos)} latidos")
        print(f"      RR (ms): {', '.join(f'{v:.0f}' for v in rr[:14])}"
              f"{' ...' if len(rr) > 14 else ''}")
    esperado("En fibrilación los intervalos saltan de 500 a 1.100 ms sin "
             "patrón. En ritmo sinusal se quedan en una franja estrecha. En "
             "aleteo con conducción fija son regulares aunque rápidos.")

    paso(2, "Los trece descriptores, uno al lado del otro")
    tabla = {n: hrv_features(x, FS) for n, x in registros.items()}
    cols = list(tabla)
    anchos = max(14, max(len(c) for c in cols) + 2)
    print(f"    {'#':>2} {'descriptor':<23}" +
          "".join(f"{c:>{anchos}}" for c in cols) + "   qué mide")
    print("    " + "-" * (26 + anchos * len(cols) + 3))
    for i, nombre in enumerate(FEATURE_NAMES, start=1):
        valores = "".join(f"{tabla[c][i-1]:>{anchos}.4g}" for c in cols)
        print(f"    {i:>2} {nombre:<23}{valores}   {QUE_MIDE[nombre]}")
    esperado("Fíjate en SDNN, RMSSD, pNN50 y el cociente de Poincaré: entre "
             "fibrilación y ritmo sinusal hay un orden de magnitud. En "
             "cambio la frecuencia cardíaca media apenas los distingue, y es "
             "lo primero que mira un equipo convencional.")

    paso(3, "La entropía muestral vale cero, y eso es informativo")
    print("    Con 10 a 18 intervalos RR en una ventana de diez segundos, el")
    print("    conteo de coincidencias de plantillas cae a cero y la función")
    print("    devuelve cero por su propia guarda. Es un descriptor diseñado")
    print("    para series largas: en esta ventana son doce de los trece los")
    print("    que hacen el trabajo.")

    paso(4, "Diagramas de Poincaré")
    _poincare(series)

    if a.degradar:
        paso(5, f"Qué pasa al bajar a {a.degradar} Hz")
        if FS % a.degradar:
            print(f"    {FS} no es múltiplo de {a.degradar}; usa 250 o 100.")
        else:
            print(f"    {'registro':<12} {'descriptor':<18} "
                  f"{'500 Hz':>10} {f'{a.degradar} Hz':>10} {'cambio':>9}")
            for nombre, x in registros.items():
                v1 = hrv_features(x, FS)
                v2 = hrv_features(resample(x, FS, a.degradar).astype(np.float64),
                                  a.degradar)
                for d in ("rmssd", "pnn50", "poincare_ratio"):
                    i = FEATURE_NAMES.index(d)
                    c = (100 * (v2[i] - v1[i]) / v1[i]) if v1[i] else 0.0
                    print(f"    {nombre:<12} {d:<18} {v1[i]:>10.3f} "
                          f"{v2[i]:>10.3f} {c:>8.1f} %")
            esperado("RMSSD, pNN50 y el cociente de Poincaré son los que se "
                     "mueven, porque se construyen sobre diferencias entre "
                     "intervalos consecutivos y cada diferencia acumula el "
                     "error de dos picos. Son exactamente los tres que nombra "
                     "el aviso de fiabilidad de la herramienta.")

    paso(6, "El juicio de fiabilidad de la herramienta")
    for nombre, x in registros.items():
        picos = detect_r_peaks(x, FS)
        for fs_o, dur in ((500, 10.0), (250, 10.0), (500, 4.0)):
            r = hrv_reliability(fs_o, dur, n_latidos=len(picos))
            print(f"\n    {nombre} a {fs_o} Hz, {dur:g} s  ->  "
                  f"nivel «{r['nivel']}»")
            for m in r["motivos"]:
                for linea in _trozos(m, 64):
                    print(f"        {linea}")
        break
    esperado("El aviso no es genérico: nombra los descriptores afectados y "
             "la magnitud del efecto. Es la diferencia entre decir «menos "
             "fiable» y decir qué deja de ser comparable y por qué.")

    nota("")
    nota("Siguiente:  python experimentos/05_digitalizar_una_hoja.py")


def _poincare(series):
    n = len(series)
    fig, ejes = plt.subplots(1, n, figsize=(3.6 * n, 3.7), squeeze=False)
    for ax, (nombre, rr) in zip(ejes[0], series.items()):
        if len(rr) < 3:
            continue
        ax.scatter(rr[:-1], rr[1:], s=44, color=NAVY, alpha=0.75,
                   edgecolor="white", linewidth=0.7, zorder=3)
        lo, hi = rr.min() * 0.82, rr.max() * 1.18
        ax.plot([lo, hi], [lo, hi], color=GRIS, ls="--", lw=0.9)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        sd1 = np.sqrt(0.5) * np.std(np.diff(rr))
        sdnn = np.std(rr)
        sd2 = np.sqrt(max(2 * sdnn ** 2 - 0.5 * np.var(np.diff(rr)), 0.0))
        ax.set_title(f"{nombre}\nSD1 {sd1:.0f} · SD2 {sd2:.0f} · "
                     f"SD1/SD2 {sd1 / sd2:.2f}" if sd2 else nombre, fontsize=9)
        ax.set_xlabel("$RR_i$ (ms)"); ax.set_ylabel("$RR_{i+1}$ (ms)")
        ax.grid(alpha=0.18, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    guardar_figura(fig, "04_poincare.png")
    plt.close(fig)


def _trozos(texto, ancho):
    palabras, linea, out = texto.split(), "", []
    for p in palabras:
        if len(linea) + len(p) + 1 > ancho:
            out.append(linea); linea = p
        else:
            linea = f"{linea} {p}".strip()
    if linea:
        out.append(linea)
    return out


if __name__ == "__main__":
    main()
