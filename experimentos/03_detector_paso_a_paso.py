"""Experimento 3 — El detector de picos R, etapa por etapa.

Ejecuta las siete etapas del algoritmo de Pan-Tompkins una por una,
imprime qué hace cada una y dibuja el resultado. Permite cambiar el factor
de umbral y la distancia refractaria para ver cómo se rompe.

    python experimentos/03_detector_paso_a_paso.py
    python experimentos/03_detector_paso_a_paso.py --ritmo sinusal
    python experimentos/03_detector_paso_a_paso.py --factor-umbral 0.10
    python experimentos/03_detector_paso_a_paso.py --umbral-absoluto 0.5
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
from afdet.features import _qrs_band, detect_r_peaks
from afdet.config import LEAD_NAMES

NAVY, ROJO, GRIS = "#2C4293", "#D03B3B", "#8A8A8A"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ritmo", default="afib", choices=list(EJEMPLOS))
    ap.add_argument("--archivo", type=Path, default=None)
    ap.add_argument("--factor-umbral", type=float, default=0.35,
                    help="múltiplo del percentil 98 (por defecto 0,35)")
    ap.add_argument("--refractario", type=float, default=0.25,
                    help="distancia mínima entre picos, en segundos")
    ap.add_argument("--ventana", type=float, default=0.12,
                    help="ventana de integración, en segundos")
    ap.add_argument("--umbral-absoluto", type=float, default=None,
                    help="usa un umbral absoluto en vez del adaptativo, "
                         "para ver por qué no funciona")
    ap.add_argument("--segundos", type=float, default=6.0)
    a = ap.parse_args()

    ruta = a.archivo or ruta_ejemplo(a.ritmo)
    titulo(f"EXPERIMENTO 3 — Pan-Tompkins paso a paso\n{ruta.name}")
    x = leer_csv_ecg(ruta)

    paso(0, "Selección de la derivación")
    banda = _qrs_band(x, FS)
    energia = np.percentile(np.abs(banda), 98, axis=-1)
    lead = int(np.argmax(energia))
    orden = np.argsort(-energia)[:4]
    print(f"    {'derivación':<12} {'energía en la banda del QRS (p98)':>36}")
    for i in orden:
        marca = "  <- elegida" if i == lead else ""
        print(f"    {LEAD_NAMES[i]:<12} {energia[i]:>36.1f}{marca}")
    esperado("La derivación elegida no tiene por qué ser la II. Se escoge la "
             "de mayor energía en la banda del complejo: si la II viene con "
             "artefacto o electrodo suelto, fijarla arrastraría el error a "
             "los trece descriptores del registro.")

    s = banda[lead]
    paso(1, "Pasa-banda de 5 a 15 Hz (Butterworth de orden 3, fase cero)")
    print(f"    pico a pico  {np.ptp(x[lead]):>9.0f} uV  ->  {np.ptp(s):>9.0f} uV")
    nota("Es la banda donde se concentra la energía del complejo QRS. Por "
         "debajo queda la onda T y la deriva; por encima, el ruido muscular.")

    paso(2, "Derivada")
    d = np.diff(s, prepend=s[0])
    print(f"    pico a pico  {np.ptp(d):>9.1f} uV por muestra")
    nota("Realza las pendientes rápidas, que es lo que distingue un complejo "
         "QRS de una onda T ancha de amplitud parecida.")

    paso(3, "Elevación al cuadrado")
    e = d ** 2
    print(f"    máximo  {e.max():>12.0f}   mediana  {np.median(e):>12.2f}")
    print(f"    razón máximo/mediana  {e.max() / max(np.median(e), 1e-9):>12.0f}")
    nota("Rectifica (una onda R invertida cuenta igual) y acentúa los valores "
         "grandes frente a los pequeños. Mira cómo crece la razón entre el "
         "máximo y la mediana respecto de la etapa anterior.")

    paso(4, f"Integración en ventana móvil de {a.ventana * 1000:.0f} ms")
    win = max(int(a.ventana * FS), 1)
    integrada = np.convolve(e, np.ones(win) / win, mode="same")
    print(f"    ventana  {win} muestras")
    print(f"    máximo   {integrada.max():>12.0f}")
    print(f"    percentil 98  {np.percentile(integrada, 98):>12.0f}")
    nota("Cada complejo se convierte en un único lóbulo ancho y positivo, "
         "mucho más fácil de umbralizar que el electrocardiograma original.")

    paso(5, "Umbralización")
    if a.umbral_absoluto is not None:
        print(f"    MODO UMBRAL ABSOLUTO: prominencia {a.umbral_absoluto}")
        picos_b, _ = sps.find_peaks(x[1], prominence=a.umbral_absoluto,
                                    distance=int(a.refractario * FS))
        print(f"    picos detectados sobre la derivación II cruda: {len(picos_b)}")
        print(f"    eso son {len(picos_b) * 6:.0f} latidos por minuto")
        esperado("Un número absurdo. Las señales están en microvoltios, con "
                 "un pico a pico de unos 1.000 uV: una prominencia de 0,5 no "
                 "descarta nada y el detector cuenta ruido. Por eso el umbral "
                 "es proporcional al propio registro.")
    else:
        umbral = a.factor_umbral * np.percentile(integrada, 98)
        print(f"    umbral = {a.factor_umbral} x percentil 98 = {umbral:.0f}")
        print(f"    distancia refractaria = {a.refractario * 1000:.0f} ms "
              f"= {int(a.refractario * FS)} muestras "
              f"(equivale a {60 / a.refractario:.0f} lpm como máximo)")
        picos_b, _ = sps.find_peaks(integrada, height=umbral,
                                    distance=int(a.refractario * FS))
        print(f"    picos sobre la señal integrada: {len(picos_b)}")

    paso(6, "Refinamiento del pico (ventana de +-50 ms)")
    half = int(0.05 * FS)
    refinados = []
    for p in picos_b:
        lo, hi = max(p - half, 0), min(p + half, len(s))
        if hi > lo:
            refinados.append(lo + int(np.argmax(np.abs(s[lo:hi]))))
    refinados = np.unique(refinados)
    if len(picos_b):
        desp = np.abs(refinados[:len(picos_b)] - picos_b[:len(refinados)])
        print(f"    desplazamiento medio al reubicar: "
              f"{desp.mean() * 1000 / FS:.1f} ms")
    nota("La integración desplaza el máximo. Sin este paso, todos los "
         "intervalos RR arrastrarían un sesgo del orden del semiancho de la "
         "ventana de integración.")

    paso(7, "Resultado y serie de intervalos")
    oficiales = detect_r_peaks(x, FS)
    print(f"    picos con la implementación del proyecto: {len(oficiales)}")
    print(f"    picos con los parámetros de esta ejecución: {len(refinados)}")
    if len(oficiales) > 2:
        rr = np.diff(oficiales) * (1000.0 / FS)
        print(f"\n    intervalos RR (ms): "
              f"{', '.join(f'{v:.0f}' for v in rr[:12])}"
              f"{' ...' if len(rr) > 12 else ''}")
        print(f"    RR medio      {rr.mean():>8.1f} ms  "
              f"({60000 / rr.mean():.1f} lpm)")
        print(f"    SDNN          {rr.std():>8.1f} ms")
        print(f"    RMSSD         {np.sqrt(np.mean(np.diff(rr) ** 2)):>8.1f} ms")
    esperado("En fibrilación auricular los intervalos RR son visiblemente "
             "desiguales y la SDNN pasa de 100 ms. En ritmo sinusal son casi "
             "constantes y la SDNN baja de 30 ms. Prueba "
             "--ritmo sinusal y compara.")

    paso(8, "Figura de las seis etapas")
    _figura(x, s, d, e, integrada, oficiales, a, ruta)

    nota("")
    nota("Cosas que vale la pena romper:")
    nota("  --factor-umbral 0.10   umbral demasiado bajo: cuenta ondas T")
    nota("  --factor-umbral 0.80   demasiado alto: pierde latidos pequeños")
    nota("  --refractario 0.60     fuerza un máximo de 100 lpm y pierde")
    nota("                         latidos en cualquier taquicardia")
    nota("  --umbral-absoluto 0.5  el error del script de partida")
    nota("")
    nota("Siguiente:  python experimentos/04_descriptores_hrv.py")


def _figura(x, s, d, e, integrada, picos, a, ruta):
    n = int(a.segundos * FS)
    t = np.arange(n) / FS
    lead = int(np.argmax(np.percentile(np.abs(_qrs_band(x, FS)), 98, axis=-1)))
    umbral = a.factor_umbral * np.percentile(integrada, 98)
    etapas = [(x[lead][:n], "1. Entrada", NAVY),
              (s[:n], "2. Pasa-banda 5-15 Hz", NAVY),
              (d[:n], "3. Derivada", NAVY),
              (e[:n], "4. Cuadrado", NAVY),
              (integrada[:n], "5. Integración", NAVY)]
    fig, ejes = plt.subplots(6, 1, figsize=(10, 11), sharex=True)
    for ax, (v, tit, c) in zip(ejes, etapas):
        ax.plot(t, v, color=c, lw=0.9)
        ax.set_title(tit, fontsize=9.5, loc="left")
        ax.grid(alpha=0.18, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ejes[4].axhline(umbral, color=ROJO, ls="--", lw=1.1,
                    label=f"umbral = {umbral:.0f}")
    ejes[4].legend(fontsize=8, frameon=False, loc="upper right")
    ax = ejes[5]
    ax.plot(t, x[lead][:n], color=GRIS, lw=0.9)
    for p in picos[picos < n]:
        ax.axvline(p / FS, color=ROJO, lw=1.0, alpha=0.85)
    ax.set_title(f"6. Picos detectados ({int((picos < n).sum())} en "
                 f"{a.segundos:.0f} s, {len(picos)} en total)",
                 fontsize=9.5, loc="left")
    ax.set_xlabel("tiempo (s)")
    ax.grid(alpha=0.18, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(h_pad=0.8)
    guardar_figura(fig, f"03_pan_tompkins_{a.ritmo}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
