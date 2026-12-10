# -*- coding: utf-8 -*-
"""Por que cae el modelo al pasar de Chapman-Shaoxing a la cohorte de la CCJN.

EL PROBLEMA
-----------
El modelo de derivacion II da AUROC 0,994 sobre el test de Chapman-Shaoxing y
0,794 sobre los registros de la CCJN digitalizados desde papel. Entre las dos
cifras cambian tres cosas a la vez, y sin separarlas no se puede atribuir la
caida a ninguna:

  1. La banda de la señal. El Mindray imprime con un pasa-bajos de 20 Hz;
     Chapman-Shaoxing viene filtrado a 0,5-40 Hz.
  2. La resolucion efectiva del papel. A 25 mm/s y 300 ppp un pixel son 3,39 ms;
     a 10 mm/mV, 8,47 uV. Y el grosor del trazo impone un suelo por debajo del
     cual no hay detalle.
  3. La poblacion y el criterio de referencia. Una clinica cardiovascular no
     tiene el mismo espectro de pacientes que una cohorte hospitalaria general,
     y la etiqueta de la CCJN la pone el algoritmo del equipo, no un cardiologo.

COMO SE SEPARAN
---------------
Los factores 1 y 2 se pueden reproducir **sobre Chapman-Shaoxing**, donde si hay
verdad de referencia: se degrada la señal original imitando cada efecto y se
vuelve a medir con el mismo modelo, el mismo umbral y el mismo conjunto de test.
Lo que quede sin explicar despues de aplicar los dos es atribuible al factor 3.

No se reentrena nada ni se reajusta el umbral: solo cambia la entrada.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal as sps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from afdet.config import LEAD_NAMES, N_LEADS, N_SAMPLES, SAMPLING_RATE_HZ  # noqa: E402
from afdet.features import hrv_features                                    # noqa: E402
from afdet.metrics import ranking_metrics, threshold_metrics               # noqa: E402
from afdet.predict import AFPredictor                                      # noqa: E402

#: Constantes de la impresion del Mindray, leidas del pie de sus hojas.
CORTE_MINDRAY_HZ = 20.0
MM_POR_SEGUNDO = 25.0
MM_POR_MILIVOLTIO = 10.0
DPI_DIGITALIZACION = 300.0

PX_POR_MM = DPI_DIGITALIZACION / 25.4
#: Un pixel de ancho es este tiempo: el paso temporal mas fino que sobrevive.
MS_POR_PIXEL = 1000.0 / (MM_POR_SEGUNDO * PX_POR_MM)
#: Un pixel de alto es esta tension.
UV_POR_PIXEL = (1.0 / PX_POR_MM) * (1000.0 / MM_POR_MILIVOLTIO)
#: Grosor del trazo impreso. Un trazo de 0,3 mm no deja distinguir detalle
#: vertical por debajo de su propio ancho, y eso pesa mas que la cuantizacion.
GROSOR_TRAZO_MM = 0.3


def filtro_mindray(x: np.ndarray) -> np.ndarray:
    """Pasa-bajos de 20 Hz, el que el equipo aplica antes de imprimir."""
    b, a = sps.butter(4, CORTE_MINDRAY_HZ / (SAMPLING_RATE_HZ / 2.0), btype="low")
    return sps.filtfilt(b, a, x, axis=-1).astype(np.float32)


def resolucion_papel(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Imita lo que el papel y su digitalizacion le hacen a la señal.

    Tres efectos, en el orden en que ocurren fisicamente:

    1. El trazo tiene grosor, asi que actua como un promediado vertical: se
       suaviza con una ventana del ancho del trazo expresado en microvoltios.
    2. El muestreo espacial: la señal solo existe donde hay columnas de pixeles,
       a 3,39 ms de paso, y se reconstruye interpolando.
    3. La cuantizacion: la posicion de la traza se lee en pixeles enteros.
    """
    # 1. grosor del trazo -> suavizado en amplitud
    suelo_uv = GROSOR_TRAZO_MM * (1000.0 / MM_POR_MILIVOLTIO)
    ancho = max(int(round(suelo_uv / UV_POR_PIXEL)), 1)
    if ancho > 1:
        nucleo = np.ones(ancho, dtype=np.float32) / ancho
        x = np.apply_along_axis(lambda v: np.convolve(v, nucleo, mode="same"), -1, x)

    # 2. submuestreo a la rejilla de columnas y vuelta a 500 Hz
    n_col = int(round(N_SAMPLES * (1000.0 / SAMPLING_RATE_HZ) / MS_POR_PIXEL))
    origen = np.linspace(0, N_SAMPLES - 1, n_col)
    destino = np.arange(N_SAMPLES)
    base = np.arange(N_SAMPLES)
    x = np.stack([np.interp(destino, origen, np.interp(origen, base, fila))
                  for fila in np.atleast_2d(x)])

    # 3. cuantizacion a pixeles enteros, con el medio pixel de indecision que
    #    introduce leer el centro de una traza de grosor finito
    x = np.round(x / UV_POR_PIXEL) * UV_POR_PIXEL
    x = x + rng.uniform(-0.5, 0.5, size=x.shape) * UV_POR_PIXEL
    return x.astype(np.float32)


CONDICIONES = {
    "1. senal original (referencia)":        lambda x, r: x,
    "2. + pasa-bajos 20 Hz del Mindray":     lambda x, r: filtro_mindray(x),
    "3. + resolucion del papel":             lambda x, r: resolucion_papel(x, r),
    "4. ambas (papel del Mindray completo)": lambda x, r: resolucion_papel(filtro_mindray(x), r),
}


def main() -> None:
    p = argparse.ArgumentParser(description="Ablacion de las causas de la caida.")
    p.add_argument("--run-dir", type=Path,
                   default=Path("artifacts/afib_vs_rest__se_resnet1d_hrv_II__seed5"))
    p.add_argument("--cache", type=Path, default=Path("cache/afib_vs_rest__denoised"))
    p.add_argument("--n", type=int, default=0, help="Submuestrea el test (0 = todo)")
    p.add_argument("--salida", type=Path, default=Path("artifacts/ablacion_dominio.csv"))
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    predictor = AFPredictor(a.run_dir, a.device)
    umbral = predictor.threshold
    idx_ii = LEAD_NAMES.index("II")

    splits = json.loads((a.run_dir / "splits.json").read_text())
    test = np.array(splits["test"])
    import pandas as pd
    meta = pd.read_csv(a.cache / "meta.csv")
    y = meta["label"].to_numpy()[test]

    if a.n and a.n < len(test):
        rng0 = np.random.default_rng(0)
        sel = rng0.choice(len(test), a.n, replace=False)
        test, y = test[sel], y[sel]

    X = np.load(a.cache / "signals.npy", mmap_mode="r")
    print(f"[ablacion] modelo={a.run_dir.name}  test={len(test)}  "
          f"prevalencia={y.mean():.3f}  umbral={umbral:.4f}")
    print(f"[ablacion] papel: {MS_POR_PIXEL:.2f} ms/px, {UV_POR_PIXEL:.2f} uV/px")
    print()

    filas = []
    for nombre, transformar in CONDICIONES.items():
        rng = np.random.default_rng(7)
        probs = np.zeros(len(test), dtype=np.float64)
        for k, i in enumerate(test):
            ii = np.asarray(X[i, idx_ii], dtype=np.float32)[None, :]
            ii = np.asarray(transformar(ii, rng), dtype=np.float32)
            x = np.zeros((N_LEADS, N_SAMPLES), dtype=np.float32)
            x[idx_ii] = ii[0]
            probs[k] = predictor.predict_array(x, already_filtered=True)["probabilidad_positiva"]
            if (k + 1) % 400 == 0:
                print(f"    {nombre[:34]:36s} {k+1}/{len(test)}")
        r = ranking_metrics(y, probs)
        t = threshold_metrics(y, probs, umbral)
        filas.append({"condicion": nombre, "auroc": r["auroc"], "auprc": r["auprc"],
                      "sensibilidad": t["sensitivity"], "especificidad": t["specificity"],
                      "prob_mediana_pos": float(np.median(probs[y == 1])),
                      "prob_mediana_neg": float(np.median(probs[y == 0]))})
        print(f"  {nombre:38s} AUROC {r['auroc']:.4f}  AUPRC {r['auprc']:.4f}  "
              f"sens {t['sensitivity']:.3f}  espec {t['specificity']:.3f}")

    import pandas as pd
    df = pd.DataFrame(filas)
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.salida, index=False)
    print(f"\n{a.salida}")

    base = df.auroc.iloc[0]
    print()
    print("=== cuanto explica cada factor ===")
    for _, f in df.iloc[1:].iterrows():
        print(f"  {f.condicion:38s} AUROC {f.auroc:.4f}   caida {base - f.auroc:+.4f}")
    print(f"  CCJN, papel real (referencia externa)  AUROC 0.7940   caida {base - 0.794:+.4f}")


if __name__ == "__main__":
    main()
