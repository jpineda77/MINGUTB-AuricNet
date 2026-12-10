"""Experimento 7 — Barrer el umbral de decisión.

Toma las predicciones ya calculadas sobre el conjunto de prueba y muestra
cómo cambian sensibilidad, especificidad, valor predictivo positivo y
número de falsos positivos al mover el umbral. Es el experimento que
enseña que el umbral no es un detalle: es la decisión clínica.

    python experimentos/07_barrer_el_umbral.py
    python experimentos/07_barrer_el_umbral.py --objetivo-sensibilidad 0.95
    python experimentos/07_barrer_el_umbral.py --predicciones datos/ccjn/tablas/predicciones_ccjn.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _comun import (MODELOS, esperado, guardar_figura, nota, paso, titulo)

NAVY, ROJO, VERDE, GRIS = "#2C4293", "#D03B3B", "#4A9A3A", "#8A8A8A"


def metricas(y, p, tau):
    pred = (p >= tau).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    espec = tn / (tn + fp) if tn + fp else float("nan")
    vpp = tp / (tp + fp) if tp + fp else float("nan")
    vpn = tn / (tn + fn) if tn + fn else float("nan")
    f1 = 2 * vpp * sens / (vpp + sens) if (vpp + sens) else float("nan")
    return dict(tau=tau, tp=tp, fp=fp, fn=fn, tn=tn, sens=sens, espec=espec,
                vpp=vpp, vpn=vpn, f1=f1, youden=sens + espec - 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predicciones", type=Path, default=None,
                    help="CSV con columnas de etiqueta y probabilidad")
    ap.add_argument("--objetivo-sensibilidad", type=float, default=0.95)
    a = ap.parse_args()

    titulo("EXPERIMENTO 7 — Barrer el umbral de decisión")

    ruta = a.predicciones
    if ruta is None:
        for cand in (MODELOS / "entregable" / "predictions_test.csv",
                     MODELOS / "derivacion_ii" / "predictions_test.csv"):
            if cand.exists():
                ruta = cand
                break
    if ruta is None or not ruta.exists():
        raise SystemExit(
            "No encuentro un archivo de predicciones.\n"
            "Esperaba  modelos/entregable/predictions_test.csv\n"
            "Pásalo con --predicciones, o genéralo con\n"
            "  python -m afdet.evaluate modelos/entregable")

    paso(1, f"Leer {ruta.name}")
    d = pd.read_csv(ruta)

    # La tabla de predicciones de la cohorte clinica no lleva la etiqueta:
    # vive en cohorte_ccjn.csv, columna `sospecha_fa`. Se une por seudonimo.
    if "seudonimo" in d.columns and not any(
            c in d.columns for c in ("label", "y", "etiqueta", "y_true")):
        cohorte = ruta.parent / "cohorte_ccjn.csv"
        if cohorte.exists():
            c = pd.read_csv(cohorte)[["seudonimo", "sospecha_fa",
                                      "ritmo_equipo"]]
            d = d.merge(c, on="seudonimo", how="inner")
            d = d.rename(columns={"sospecha_fa": "etiqueta"})
            print(f"    unido con cohorte_ccjn.csv -> {len(d)} registros")
            if "extraccion_fiable" in d.columns:
                antes = len(d)
                d = d[(d["extraccion_fiable"] == 1) &
                      d["ritmo_equipo"].notna() &
                      d["probabilidad"].notna()]
                print(f"    cohorte analitica: {len(d)} de {antes} "
                      f"(extraccion fiable, probabilidad y ritmo del equipo)")
            nota("La etiqueta de esta cohorte es la interpretacion automatica "
                 "del electrocardiografo, no una lectura por cardiologo. La "
                 "seccion 9.5 del documento muestra que ese patron de "
                 "referencia es incorrecto en la mayoria de los casos que "
                 "declara positivos: lo que se mide aqui es concordancia con "
                 "un algoritmo comercial, no desempeno diagnostico.")
        else:
            raise SystemExit(
                f"Este archivo no lleva la etiqueta. Coloca junto a el "
                f"cohorte_ccjn.csv, o usa --predicciones con un archivo que "
                f"tenga columna de etiqueta.")

    col_y = _columna(d, ["label", "y", "etiqueta", "y_true", "clase_real"])
    col_p = _columna(d, ["prob", "probabilidad", "y_prob", "p",
                         "probabilidad_positiva"])
    y = d[col_y].to_numpy()
    if y.dtype == object:
        y = (pd.Series(y).astype(str).str.upper().str.contains("AFIB")
             ).astype(int).to_numpy()
    y = y.astype(int)
    p = d[col_p].to_numpy(dtype=float)
    print(f"    registros   {len(y)}")
    print(f"    positivos   {int(y.sum())} ({y.mean():.3f} de prevalencia)")
    print(f"    columnas usadas: etiqueta={col_y!r}, probabilidad={col_p!r}")

    paso(2, "Tabla del barrido")
    rejilla = [0.05, 0.10, 0.20, 0.3875, 0.50, 0.60, 0.7653, 0.90, 0.95, 0.99]
    print(f"    {'umbral':>8} {'VP':>5} {'FP':>5} {'FN':>5} {'VN':>6} "
          f"{'sens':>7} {'espec':>7} {'VPP':>7} {'F1':>7}")
    for tau in rejilla:
        m = metricas(y, p, tau)
        print(f"    {tau:>8.4f} {m['tp']:>5} {m['fp']:>5} {m['fn']:>5} "
              f"{m['tn']:>6} {m['sens']:>7.4f} {m['espec']:>7.4f} "
              f"{m['vpp']:>7.4f} {m['f1']:>7.4f}")
    esperado("Bajar el umbral sube la sensibilidad y baja el valor "
             "predictivo positivo, siempre. No hay un umbral «correcto»: hay "
             "un umbral para cribado y otro para confirmación, y son "
             "distintos.")

    paso(3, "Los tres criterios que implementa el proyecto")
    fino = np.unique(np.concatenate([np.linspace(0, 1, 2001), p]))
    tabla = [metricas(y, p, t) for t in fino]

    youden = max(tabla, key=lambda m: m["youden"])
    f1 = max(tabla, key=lambda m: (m["f1"] if m["f1"] == m["f1"] else -1))
    objetivo = [m for m in tabla if m["sens"] >= a.objetivo_sensibilidad]
    cribado = max(objetivo, key=lambda m: m["espec"]) if objetivo else None

    for nombre, m in (("Índice de Youden (sens + espec - 1)", youden),
                      ("Máximo F1", f1),
                      (f"Sensibilidad objetivo >= {a.objetivo_sensibilidad:g}",
                       cribado)):
        if m is None:
            print(f"    {nombre:<42} no alcanzable")
            continue
        print(f"    {nombre:<42} umbral {m['tau']:.4f}")
        print(f"      {'':40} sens {m['sens']:.4f}  espec {m['espec']:.4f}  "
              f"VPP {m['vpp']:.4f}  FP {m['fp']}")
    nota("Los tres se calculan SIEMPRE sobre el conjunto de validación, "
         "nunca sobre el de prueba. Elegir el umbral sobre el conjunto con "
         "el que después se reporta convierte la evaluación en un ajuste.")

    paso(4, "La factura de cada umbral, en registros")
    print("    Para pasar de un umbral a otro, cuántos casos se ganan y")
    print("    cuántas alarmas falsas se pagan:")
    base = metricas(y, p, 0.7653)
    for tau in (0.60, 0.50, 0.3875, 0.20, 0.10):
        m = metricas(y, p, tau)
        print(f"      {base['tau']:.4f} -> {tau:.4f}:  "
              f"{m['tp'] - base['tp']:+d} casos detectados, "
              f"{m['fp'] - base['fp']:+d} falsos positivos")

    paso(5, "Figuras")
    taus = np.array([m["tau"] for m in tabla])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax1.plot(taus, [m["sens"] for m in tabla], color=NAVY, lw=1.6,
             label="sensibilidad")
    ax1.plot(taus, [m["espec"] for m in tabla], color=VERDE, lw=1.6,
             label="especificidad")
    ax1.plot(taus, [m["vpp"] for m in tabla], color=ROJO, lw=1.6,
             label="valor predictivo positivo")
    ax1.axvline(youden["tau"], color=GRIS, ls="--", lw=1.0)
    ax1.text(youden["tau"], 0.02, f" Youden {youden['tau']:.3f}", fontsize=8,
             color=GRIS)
    ax1.set_xlabel("umbral"); ax1.set_ylabel("valor")
    ax1.set_title("Métricas frente al umbral", fontsize=10)
    ax1.legend(fontsize=8, frameon=False); ax1.grid(alpha=0.2, lw=0.5)

    ax2.plot([1 - m["espec"] for m in tabla], [m["sens"] for m in tabla],
             color=NAVY, lw=1.6)
    ax2.plot([0, 1], [0, 1], color=GRIS, ls="--", lw=0.9)
    ax2.scatter([1 - youden["espec"]], [youden["sens"]], color=ROJO, zorder=5,
                s=42, label=f"Youden ({youden['tau']:.3f})")
    ax2.set_xlabel("1 - especificidad"); ax2.set_ylabel("sensibilidad")
    ax2.set_title("Curva ROC", fontsize=10)
    ax2.legend(fontsize=8, frameon=False); ax2.grid(alpha=0.2, lw=0.5)
    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    guardar_figura(fig, "07_barrido_umbral.png")
    plt.close(fig)

    nota("")
    nota("Prueba esto mismo sobre la cohorte clínica:")
    nota("  --predicciones datos/ccjn/tablas/predicciones_ccjn.csv")
    nota("y compara dónde cae el umbral óptimo. Esa diferencia es el")
    nota("hallazgo central del capítulo de validación externa.")
    nota("")
    nota("Siguiente:  python experimentos/08_comparar_balanceo.py")


def _columna(d, candidatas):
    for c in candidatas:
        if c in d.columns:
            return c
    raise SystemExit(f"No encuentro ninguna de estas columnas en el archivo: "
                     f"{candidatas}. Columnas disponibles: {list(d.columns)}")


if __name__ == "__main__":
    main()
