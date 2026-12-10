# -*- coding: utf-8 -*-
"""Cuanta sensibilidad recupera un umbral recalibrado sobre la cohorte de la CCJN.

EL RIESGO QUE HAY QUE EVITAR
----------------------------
Elegir el umbral mirando los mismos registros con los que despues se reporta la
sensibilidad es el mismo error que corrigio el apartado 4.1 del trabajo, ahora
en pequeño: la cifra sale bonita y no describe lo que pasaria con pacientes
nuevos. Aqui el umbral se elige por **validacion cruzada agrupada por
paciente**: se parte en cinco pliegues sin que un mismo paciente caiga en dos,
el umbral se fija en cuatro pliegues y se mide en el quinto.

Se reportan tres cifras y las tres hacen falta:

  · umbral original      — lo que el modelo hace hoy tal cual se desplego.
  · umbral recalibrado   — lo honesto: validacion cruzada por paciente.
  · umbral in-sample     — el techo optimista, elegido sobre todo el conjunto.
                           Sirve para ver cuanto del recobro es real y cuanto
                           es haber mirado la respuesta.

EL LIMITE QUE NINGUN UMBRAL CRUZA
---------------------------------
Un umbral solo recorre la curva ROC, no la mueve. Con AUROC 0,79 no existe
ningun punto con sensibilidad y especificidad altas a la vez, asi que la
pregunta util no es "cuanto sube la sensibilidad" sino "cuanta especificidad
cuesta", y eso es lo que decide si la herramienta sirve para cribado.

EL COMPARADOR TRIVIAL
---------------------
Se mide tambien que haria un umbral puesto directamente sobre una sola medida
de variabilidad del RR, sin red neuronal. Si el modelo no supera a eso, en esta
cohorte no esta aportando nada por encima del ritmo, que es precisamente la
hipotesis que el diagnostico de la caida dejo abierta.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold


def metricas(y: np.ndarray, s: np.ndarray, umbral: float) -> dict:
    pred = (s >= umbral).astype(int)
    vp = int(((y == 1) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); vn = int(((y == 0) & (pred == 0)).sum())
    sens = vp / (vp + fn) if vp + fn else 0.0
    espec = vn / (vn + fp) if vn + fp else 0.0
    vpp = vp / (vp + fp) if vp + fp else 0.0
    return {"sens": sens, "espec": espec, "vpp": vpp,
            "vp": vp, "fn": fn, "fp": fp, "vn": vn}


def umbral_youden(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, umb = roc_curve(y, s)
    return float(umb[int(np.argmax(tpr - fpr))])


def umbral_sensibilidad(y: np.ndarray, s: np.ndarray, objetivo: float) -> float:
    """Umbral mas alto que alcanza la sensibilidad pedida.

    Es el criterio de cribado: se fija cuantos casos se esta dispuesto a perder
    y se acepta la especificidad que resulte, no al reves.
    """
    fpr, tpr, umb = roc_curve(y, s)
    ok = np.where(tpr >= objetivo)[0]
    return float(umb[ok[np.argmin(fpr[ok])]]) if ok.size else float(umb.min())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cohorte", type=Path, default=Path("../ccjn_anonimo"))
    p.add_argument("--pliegues", type=int, default=5)
    p.add_argument("--objetivo-sens", type=float, default=0.90)
    a = p.parse_args()

    pred = pd.read_csv(a.cohorte / "predicciones_ccjn.csv")
    coh = pd.read_csv(a.cohorte / "cohorte_ccjn.csv")
    m = pred.merge(coh, on="seudonimo")
    m = m[(m.extraccion_fiable == 1) & m.probabilidad.notna() & m.ritmo_equipo.notna()].copy()
    m["y"] = (m.ritmo_equipo == "AFIB").astype(int)

    y = m.y.to_numpy()
    # Se ordena por el logit, no por la probabilidad: son monotonos el uno del
    # otro, asi que la curva ROC es la misma, pero la probabilidad satura en
    # cero por debajo de 1e-16 y empataba a la mitad del conjunto.
    s = m.logit.to_numpy()
    umbral_orig_prob = float(m.umbral.iloc[0])
    umbral_orig = float(np.log(umbral_orig_prob / (1 - umbral_orig_prob)))
    grupos = m.paciente.to_numpy()

    print(f"registros={len(m)}  pacientes={m.paciente.nunique()}  "
          f"prevalencia={y.mean():.3f}")
    print(f"AUROC = {roc_auc_score(y, s):.4f}   (techo que ningun umbral cambia)")
    print()

    # --- 1. umbral original ------------------------------------------------
    r0 = metricas(y, s, umbral_orig)
    print(f"1. UMBRAL ORIGINAL (de Chapman-Shaoxing) = {umbral_orig_prob:.4f} "
          f"(logit {umbral_orig:+.3f})")
    print(f"   sensibilidad {r0['sens']:.3f}   especificidad {r0['espec']:.3f}   "
          f"VPP {r0['vpp']:.3f}   (VP {r0['vp']} FN {r0['fn']} FP {r0['fp']})")
    print()

    # --- 2. recalibrado con validacion cruzada por paciente ----------------
    gkf = GroupKFold(n_splits=a.pliegues)
    fuera = np.zeros(len(y), dtype=int)
    umbrales = []
    for entrena, prueba in gkf.split(s, y, groups=grupos):
        u = umbral_youden(y[entrena], s[entrena])
        umbrales.append(u)
        fuera[prueba] = (s[prueba] >= u).astype(int)
    vp = int(((y == 1) & (fuera == 1)).sum()); fn = int(((y == 1) & (fuera == 0)).sum())
    fp = int(((y == 0) & (fuera == 1)).sum()); vn = int(((y == 0) & (fuera == 0)).sum())
    print(f"2. UMBRAL RECALIBRADO (validacion cruzada por paciente, {a.pliegues} pliegues)")
    print(f"   umbrales por pliegue: {[round(u, 4) for u in umbrales]}")
    print(f"   sensibilidad {vp/(vp+fn):.3f}   especificidad {vn/(vn+fp):.3f}   "
          f"VPP {vp/max(vp+fp,1):.3f}   (VP {vp} FN {fn} FP {fp})")
    print()

    # --- 3. techo optimista -------------------------------------------------
    u_in = umbral_youden(y, s)
    r_in = metricas(y, s, u_in)
    print(f"3. UMBRAL IN-SAMPLE (techo optimista) = logit {u_in:+.3f} "
          f"(p = {1/(1+np.exp(-u_in)):.2e})")
    print(f"   sensibilidad {r_in['sens']:.3f}   especificidad {r_in['espec']:.3f}   "
          f"VPP {r_in['vpp']:.3f}")
    print()

    # --- 4. criterio de cribado --------------------------------------------
    u_s = umbral_sensibilidad(y, s, a.objetivo_sens)
    r_s = metricas(y, s, u_s)
    print(f"4. CRITERIO DE CRIBADO: sensibilidad fijada en {a.objetivo_sens:.2f}")
    print(f"   umbral logit {u_s:+.3f}  ->  sensibilidad {r_s['sens']:.3f}   "
          f"especificidad {r_s['espec']:.3f}   VPP {r_s['vpp']:.3f}")
    print(f"   coste: {r_s['fp']} falsas alarmas sobre {r_s['fp']+r_s['vn']} registros sin FA")
    print()

    # --- 5. la frontera completa -------------------------------------------
    print("5. QUE ESPECIFICIDAD QUEDA PARA CADA SENSIBILIDAD QUE SE EXIJA")
    print(f"   {'sensibilidad':>13s} {'especificidad':>14s} {'VPP':>7s} {'falsas alarmas':>16s}")
    for objetivo in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        u = umbral_sensibilidad(y, s, objetivo)
        r = metricas(y, s, u)
        print(f"   {r['sens']:13.3f} {r['espec']:14.3f} {r['vpp']:7.3f} {r['fp']:16d}")
    print()

    # --- 6. comparador trivial ---------------------------------------------
    print("6. COMPARADOR: un umbral sobre una sola medida de RR, sin red")
    print(f"   {'criterio':28s} {'AUROC':>7s}   {'sens':>6s} {'espec':>6s}  (Youden in-sample)")
    print(f"   {'modelo (red + HRV)':28s} {roc_auc_score(y, s):7.4f}   "
          f"{r_in['sens']:6.3f} {r_in['espec']:6.3f}")
    for campo in ("pnn50", "sdnn", "rmssd", "indice_irregularidad"):
        v = m[campo].to_numpy(dtype=float)
        ok = np.isfinite(v)
        if ok.sum() < 30 or len(np.unique(y[ok])) < 2:
            continue
        auc = roc_auc_score(y[ok], v[ok])
        u = umbral_youden(y[ok], v[ok])
        r = metricas(y[ok], v[ok], u)
        print(f"   {campo:28s} {auc:7.4f}   {r['sens']:6.3f} {r['espec']:6.3f}")


if __name__ == "__main__":
    main()
