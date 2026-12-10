# -*- coding: utf-8 -*-
"""Corrida del modelo de derivacion unica sobre la cohorte anonimizada de la CCJN.

QUE ES ESTO Y QUE NO ES
-----------------------
Es una **validacion externa**: el modelo se entreno y se ajusto entero sobre
Chapman-Shaoxing y aqui ve, por primera vez, registros de otra poblacion, otro
electrocardiografo y otro protocolo de adquisicion. No se reentrena nada, no se
reajusta el umbral y no se mira ninguna metrica para decidir nada.

**La interpretacion del equipo no es verdad de referencia.** El propio Mindray
imprime "Diagnostico sin confirmar" en cada hoja. Por eso lo que se calcula
aqui es *concordancia con el algoritmo del equipo*, no exactitud, y por eso la
salida principal es la lista de casos que el cardiologo debe revisar. La verdad
de referencia llega despues, con esa revision.

SE USA EL MODELO DE DERIVACION UNICA, Y ESO NO ES UNA CONCESION
---------------------------------------------------------------
La entrada es una impresion en formato 3x4: once de las doce derivaciones traen
2,5 s cada una y solo la tira de ritmo tiene los diez segundos continuos. El
modelo de 12 derivaciones alimentado desde ahi recibe once canales repetidos y
cambia de clase en uno de cada tres registros; el de derivacion II, en el 6 %.
Esta medido en el propio trabajo.

DOS COMPROBACIONES QUE NO DEPENDEN DE NINGUN CARDIOLOGO
-------------------------------------------------------
1. La frecuencia cardiaca que se deduce de la señal digitalizada se compara con
   la que el equipo imprimio en la hoja. Si el digitalizador funciona, las dos
   cifras tienen que coincidir. Es la validacion objetiva del lector.
2. El intervalo PR que el equipo declara no medible -no hay onda P- se cruza
   con la probabilidad del modelo. Son dos criterios independientes sobre el
   mismo fenomeno.

USO
---
    python tools/evaluar_ccjn.py --cohorte ../ccjn_anonimo --reanudar
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from afdet.config import ARTIFACTS_DIR                      # noqa: E402
from afdet.features import (FEATURE_NAMES, N_FEATURES, detect_r_peaks,  # noqa: E402
                            hrv_features)
from afdet.predict import AFPredictor                       # noqa: E402
from leer_ecg_mindray import a_doce_derivaciones, leer_tira_ritmo  # noqa: E402

import torch                                                # noqa: E402


def logit_de(predictor: AFPredictor, x: np.ndarray) -> float:
    """Salida del modelo ANTES de la sigmoide.

    La probabilidad satura: este modelo devuelve valores del orden de 1e-20 para
    los negativos claros, que en coma flotante y al escribirse en un CSV se
    vuelven cero. Con la mitad de los registros empatados en cero el AUROC baja
    solo por los empates y no existe ningun umbral por debajo. El logit conserva
    el orden completo, que es lo unico que necesita una curva ROC.

    Reproduce el camino de `AFPredictor.predict_array`; se comprueba contra el
    al arrancar, de modo que si uno de los dos cambia, salta.
    """
    hrv = np.zeros(N_FEATURES, dtype=np.float32)
    if predictor.cfg.use_hrv:
        base = x[predictor.cfg.lead_indices] if predictor.cfg.leads else x
        hrv = np.nan_to_num(hrv_features(base.astype(np.float64)),
                            nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if predictor.cfg.leads:
        x = x[predictor.cfg.lead_indices]
    z = predictor.preprocess(x, already_filtered=True)
    with torch.no_grad():
        t = torch.from_numpy(z).unsqueeze(0).to(predictor.device)
        h = torch.from_numpy(hrv).unsqueeze(0).to(predictor.device)
        return float(predictor.model(t, h).item())

CAMPOS = [
    "seudonimo", "probabilidad", "logit", "clase", "umbral", "margen",
    "fc_modelo", "n_latidos", "rr_medio", "sdnn", "rmssd", "pnn50",
    "poincare_ratio", "indice_irregularidad",
    "fila_pt", "desviacion_pt", "segundos", "columnas_vacias", "extraccion_fiable",
    "error",
]


def main() -> None:
    p = argparse.ArgumentParser(
        description="Corre el modelo de derivacion II sobre la cohorte de la CCJN.")
    p.add_argument("--cohorte", type=Path, required=True,
                   help="Carpeta con ecg/ y cohorte_ccjn.csv")
    p.add_argument("--run-dir", type=Path, default=None,
                   help="Corrida a usar. Por defecto, el modelo de derivacion II "
                        "de afib_vs_rest con mayor AUPRC en validacion.")
    p.add_argument("--salida", type=Path, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reanudar", action="store_true")
    p.add_argument("--limite", type=int, default=0)
    a = p.parse_args()

    if a.run_dir is None:
        from webapp.app import mejor_run
        a.run_dir = mejor_run("afib_vs_rest", "hrv_II")
        if a.run_dir is None:
            sys.exit("No encuentro un modelo de derivacion II entrenado.")
    salida = a.salida or (a.cohorte / "predicciones_ccjn.csv")

    predictor = AFPredictor(a.run_dir, a.device)
    print(f"[modelo] {a.run_dir.name}")
    print(f"[modelo] derivaciones={list(predictor.cfg.leads)}  "
          f"umbral={predictor.threshold:.4f}  clases={predictor.cfg.class_names}")

    # Comprobacion de que el logit y la probabilidad salen del mismo camino.
    _x = np.zeros((12, 5000), dtype=np.float32); _x[1, ::500] = 500.0
    _p = predictor.predict_array(_x, already_filtered=True)["probabilidad_positiva"]
    _l = logit_de(predictor, _x)
    if abs(1.0 / (1.0 + np.exp(-_l)) - _p) > 1e-6:
        sys.exit("El logit no coincide con la probabilidad: revisa logit_de().")

    archivos = sorted((a.cohorte / "ecg").glob("*.pdf"))
    if a.limite:
        archivos = archivos[:a.limite]

    hechos: set[str] = set()
    if a.reanudar and salida.exists():
        with salida.open(encoding="utf-8") as fh:
            hechos = {r["seudonimo"] for r in csv.DictReader(fh)}
        archivos = [f for f in archivos if f.stem not in hechos]
        print(f"[reanudar] {len(hechos)} hechos, quedan {len(archivos)}")
    if not archivos:
        print("Nada pendiente.")
        return

    nuevo = not salida.exists()
    fh = salida.open("a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=CAMPOS)
    if nuevo:
        w.writeheader()

    for i, ruta in enumerate(archivos, 1):
        fila = {c: "" for c in CAMPOS}
        fila["seudonimo"] = ruta.stem
        try:
            tira = leer_tira_ritmo(ruta.read_bytes())
            fila.update(fila_pt=round(tira.fila_pt, 1),
                        desviacion_pt=round(tira.desviacion_pt, 1),
                        segundos=round(tira.segundos_detectados, 2),
                        columnas_vacias=tira.columnas_vacias,
                        extraccion_fiable=int(tira.fiable))
            if not tira.fiable:
                fila["error"] = tira.aviso or "extraccion no fiable"
                w.writerow(fila); fh.flush()
                continue

            x = a_doce_derivaciones(tira.senal_uv)
            # already_filtered: el equipo ya aplico su pasa-bajos de 20 Hz y el
            # filtro de red. Volver a filtrar aqui alejaria la señal de la
            # distribucion con la que el modelo se entreno.
            salida_pred = predictor.predict_array(x, already_filtered=True)
            lg = logit_de(predictor, x)

            picos = detect_r_peaks(x[[1]].astype(np.float64))
            rr = np.diff(picos) / 500.0 * 1000.0
            hrv = dict(zip(FEATURE_NAMES,
                           hrv_features(x[[1]].astype(np.float64))))

            fila.update(
                # sin redondear: la cola baja llega a 1e-20 y el redondeo la
                # aplastaba a cero, empatando la mitad del conjunto
                probabilidad=repr(salida_pred["probabilidad_positiva"]),
                logit=repr(lg),
                clase=salida_pred["clase"],
                umbral=round(salida_pred["umbral"], 4),
                margen=round(salida_pred["margen"], 4),
                fc_modelo=round(60000.0 / rr.mean(), 1) if rr.size else "",
                n_latidos=len(picos),
                rr_medio=round(hrv["rr_medio"], 1),
                sdnn=round(hrv["sdnn"], 1),
                rmssd=round(hrv["rmssd"], 1),
                pnn50=round(hrv["pnn50"], 3),
                poincare_ratio=round(hrv["poincare_ratio"], 3),
                indice_irregularidad=round(hrv["indice_irregularidad"], 4),
            )
        except Exception as e:
            fila["error"] = f"{type(e).__name__}: {e}"

        w.writerow(fila); fh.flush()
        if i % 25 == 0 or i == len(archivos):
            print(f"  [{i:4d}/{len(archivos)}]  {ruta.stem}")

    fh.close()
    print(f"\nPredicciones en {salida}")


if __name__ == "__main__":
    main()
