# -*- coding: utf-8 -*-
"""Cuanto ruido mete la digitalizacion en las medidas de variabilidad del RR.

La ablacion de `ablacion_dominio.py` muestra que ni el pasa-bajos de 20 Hz ni la
resolucion del papel explican la caida en la CCJN. Pero esa simulacion supone
que la traza se recupera **perfecta**, solo que con menos resolucion. La
digitalizacion real no falla asi: falla siguiendo la traza equivocada donde se
cruza con la cuadricula, con una etiqueta o con el trazo vecino.

Aqui se mide ese ruido de la unica forma en que se puede medir: tomando
registros de Chapman-Shaoxing, donde la señal verdadera se conoce, imprimiendo-
los, volviendolos a digitalizar y comparando las medidas de RR antes y despues.

Lo que interesa no es el error medio sino **cuanto se estrecha la distancia
entre las clases**: si el ruido sube la irregularidad aparente de un ritmo
regular y baja la de una fibrilacion, las dos se acercan y el modelo pierde el
rasgo en el que se apoya, aunque la señal "se vea bien".
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from afdet.config import DENOISED_ECG_DIR, LEAD_NAMES        # noqa: E402
from afdet.features import FEATURE_NAMES, hrv_features        # noqa: E402
from afdet.image_io import read_ecg_document                  # noqa: E402

CAMPOS = ["n_latidos", "rr_medio", "sdnn", "rmssd", "pnn50",
          "poincare_ratio", "indice_irregularidad"]


def cohen(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s else 0.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path,
                   default=Path("artifacts/afib_vs_rest__se_resnet1d_hrv_II__seed5"))
    p.add_argument("--cache", type=Path, default=Path("cache/afib_vs_rest__denoised"))
    p.add_argument("--n-por-clase", type=int, default=25)
    p.add_argument("--salida", type=Path, default=Path("artifacts/ruido_digitalizacion.csv"))
    a = p.parse_args()

    splits = json.loads((a.run_dir / "splits.json").read_text())
    test = np.array(splits["test"])
    meta = pd.read_csv(a.cache / "meta.csv")
    y = meta["label"].to_numpy()
    nombres = meta["FileName"].to_numpy()

    rng = np.random.default_rng(3)
    pos = rng.choice(test[y[test] == 1], a.n_por_clase, replace=False)
    neg = rng.choice(test[y[test] == 0], a.n_por_clase, replace=False)
    idx = np.concatenate([pos, neg])

    X = np.load(a.cache / "signals.npy", mmap_mode="r")
    ii = LEAD_NAMES.index("II")
    herramienta = Path(__file__).resolve().parent / "ecg_a_imagen.py"

    filas = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, i in enumerate(idx, 1):
            nombre = nombres[i]
            verdad = hrv_features(np.asarray(X[i, ii], dtype=np.float64)[None, :])
            fila = {"registro": nombre, "afib": int(y[i])}
            fila.update({f"real_{c}": float(v) for c, v in zip(FEATURE_NAMES, verdad)
                         if c in CAMPOS})
            pdf = Path(tmp) / f"{nombre}.pdf"
            try:
                subprocess.run(
                    [sys.executable, str(herramienta),
                     str(DENOISED_ECG_DIR / f"{nombre}.csv"), str(pdf)],
                    check=True, capture_output=True, timeout=120)
                doc = read_ecg_document(pdf.read_bytes())
                leido = hrv_features(doc.signal[[ii]].astype(np.float64))
                fila.update({f"papel_{c}": float(v) for c, v in zip(FEATURE_NAMES, leido)
                             if c in CAMPOS})
                fila["ok"] = 1
            except Exception as e:
                fila["ok"] = 0
                fila["error"] = f"{type(e).__name__}"
            filas.append(fila)
            if k % 10 == 0:
                print(f"  {k}/{len(idx)}")

    df = pd.DataFrame(filas)
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.salida, index=False)
    ok = df[df.ok == 1]
    print(f"\nrecorrido completado en {len(ok)} de {len(df)} registros\n")

    print("=== SEPARACION ENTRE CLASES: senal original frente a papel ===")
    print(f"  {'medida':24s} {'original':>9s} {'papel':>9s} {'retencion':>11s}")
    res = []
    for c in CAMPOS:
        rc = cohen(ok[ok.afib == 1][f"real_{c}"].to_numpy(),
                   ok[ok.afib == 0][f"real_{c}"].to_numpy())
        pc = cohen(ok[ok.afib == 1][f"papel_{c}"].to_numpy(),
                   ok[ok.afib == 0][f"papel_{c}"].to_numpy())
        ret = abs(pc) / abs(rc) if rc else 0.0
        res.append({"medida": c, "d_original": rc, "d_papel": pc, "retencion": ret})
        print(f"  {c:24s} {rc:9.2f} {pc:9.2f} {ret:10.0%}")

    print()
    print("=== DESPLAZAMIENTO DE CADA MEDIDA AL PASAR POR PAPEL ===")
    for c in ("sdnn", "pnn50", "indice_irregularidad"):
        for cls, etiqueta in ((0, "ritmo no AFIB"), (1, "AFIB")):
            s = ok[ok.afib == cls]
            d = (s[f"papel_{c}"] - s[f"real_{c}"]).median()
            base = s[f"real_{c}"].median()
            print(f"  {c:22s} {etiqueta:14s} mediana real {base:8.3f} -> papel "
                  f"{s[f'papel_{c}'].median():8.3f}   ({d:+.3f})")
    pd.DataFrame(res).to_csv(a.salida.with_name("ruido_separacion.csv"), index=False)


if __name__ == "__main__":
    main()
