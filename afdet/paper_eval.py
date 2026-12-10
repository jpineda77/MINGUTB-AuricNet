"""Mide cuanto se degrada la clasificacion al pasar por papel, sobre varias semillas.

El apartado 6.5 del README parte de 6 registros de una sola particion: sirve
para ver el efecto, no para cuantificarlo. Aqui se repite el recorrido completo
-señal -> impresion -> digitalizacion -> clasificacion- sobre una muestra del
conjunto de test **de cada semilla**, con el modelo de esa misma semilla.

Lo que se mide es el **desplazamiento respecto a la ruta digital**, no el
acierto. La pregunta no es cuanto acierta el modelo, que ya lo dice el barrido,
sino cuanto cambia su respuesta cuando la misma señal llega por papel. Un
registro que el modelo falla por las tres vias es un error suyo, no degradacion.

Cada registro se digitaliza una sola vez aunque aparezca en el test de varias
semillas: la digitalizacion no depende del modelo y es la parte cara.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR, Config, DENOISED_ECG_DIR
from .data import read_ecg_csv
from .image_io import read_ecg_document
from .predict import AFPredictor
from .utils import load_json, save_json

#: Modelos que se comparan, por el sufijo de su carpeta de experimento.
MODELOS = {
    "12 derivaciones": "af_vs_afib__se_resnet1d_hrv__seed{s}",
    "solo II": "af_vs_afib__se_resnet1d_hrv_II__seed{s}",
}


def _digitalizar(csv: Path, cache: dict) -> dict | None:
    """Renderiza el ECG como impresion clinica y lo vuelve a leer. Cachea por nombre."""
    if csv.stem in cache:
        return cache[csv.stem]

    from tools.ecg_a_imagen import render          # import perezoso: usa matplotlib

    try:
        with tempfile.TemporaryDirectory() as tmp:
            pdf, png = Path(tmp) / "e.pdf", Path(tmp) / "e.png"
            render(csv, pdf)
            render(csv, png)
            señales = {
                "PDF": read_ecg_document(pdf.read_bytes()).signal,
                "PNG": read_ecg_document(png.read_bytes()).signal,
            }
    except Exception as exc:
        print(f"[papel] {csv.stem}: fallo la digitalizacion ({exc})")
        señales = None

    cache[csv.stem] = señales
    return señales


def evaluar(seeds: list[int], n_por_clase: int = 12,
            device: str = "cpu") -> pd.DataFrame:
    """Una fila por (semilla, modelo, registro, via)."""
    cache_digital: dict = {}
    filas: list[dict] = []

    for seed in seeds:
        run_ref = ARTIFACTS_DIR / MODELOS["12 derivaciones"].format(s=seed)
        if not (run_ref / "splits.json").exists():
            print(f"[papel] falta el experimento de la semilla {seed}, se omite")
            continue

        cfg = Config(task="af_vs_afib")
        meta = pd.read_csv(cfg.cache_path / "meta.csv")
        test = np.array(load_json(run_ref / "splits.json")["test"])
        en_test = meta.iloc[test]

        # Muestreo equilibrado por clase. La prevalencia real no importa aqui:
        # lo que se mide es el desplazamiento por registro, y con la
        # proporcion natural (80/20) la clase AF quedaria con muy pocos casos.
        rng = np.random.default_rng(seed)
        sel = pd.concat([
            en_test[en_test.Rhythm == r].sample(
                n=min(n_por_clase, (en_test.Rhythm == r).sum()), random_state=seed)
            for r in ("AFIB", "AF")
        ])

        modelos = {}
        for etiqueta, patron in MODELOS.items():
            rd = ARTIFACTS_DIR / patron.format(s=seed)
            if (rd / "best.pt").exists():
                modelos[etiqueta] = AFPredictor(rd, device)
            else:
                print(f"[papel] falta {rd.name}, se omite ese modelo")

        print(f"[papel] semilla {seed}: {len(sel)} registros x {len(modelos)} modelos")

        for _, r in sel.iterrows():
            csv = DENOISED_ECG_DIR / f"{r.FileName}.csv"
            digital = read_ecg_csv(csv, "denoised")
            papel = _digitalizar(csv, cache_digital)
            if papel is None:
                continue

            for etiqueta, mdl in modelos.items():
                p_csv = mdl.predict_array(digital)["probabilidad_positiva"]
                clase_csv = int(p_csv >= mdl.threshold)
                for via, señal in papel.items():
                    p = mdl.predict_array(señal)["probabilidad_positiva"]
                    filas.append({
                        "semilla": seed, "modelo": etiqueta, "via": via,
                        "registro": r.FileName, "ritmo": r.Rhythm,
                        "p_csv": p_csv, "p_papel": p,
                        "desplazamiento": abs(p - p_csv),
                        "vuelco": int((p >= mdl.threshold) != clase_csv),
                        "acierto_csv": int(clase_csv == (1 if r.Rhythm == "AFIB" else 0)),
                        "acierto_papel": int((p >= mdl.threshold) ==
                                             (1 if r.Rhythm == "AFIB" else 0)),
                    })

    return pd.DataFrame(filas)


def resumir(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega por semilla y despues entre semillas: media ± desviacion."""
    por_semilla = (df.groupby(["modelo", "semilla"])
                     .agg(desplazamiento=("desplazamiento", "mean"),
                          tasa_vuelco=("vuelco", "mean"),
                          acierto_csv=("acierto_csv", "mean"),
                          acierto_papel=("acierto_papel", "mean"))
                     .reset_index())

    filas = []
    for modelo, g in por_semilla.groupby("modelo", sort=False):
        filas.append({
            "modelo": modelo,
            "n_semillas": len(g),
            "desplazamiento medio de p": f"{g.desplazamiento.mean():.3f} ± {g.desplazamiento.std():.3f}",
            "tasa de vuelco": f"{g.tasa_vuelco.mean():.3f} ± {g.tasa_vuelco.std():.3f}",
            "acierto por CSV": f"{g.acierto_csv.mean():.3f} ± {g.acierto_csv.std():.3f}",
            "acierto por papel": f"{g.acierto_papel.mean():.3f} ± {g.acierto_papel.std():.3f}",
        })
    return pd.DataFrame(filas), por_semilla


def main() -> None:
    p = argparse.ArgumentParser(description="Degradacion por papel sobre varias semillas.")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-por-clase", type=int, default=12)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "sweep")
    a = p.parse_args()

    df = evaluar(a.seeds, a.n_por_clase, a.device)
    if df.empty:
        print("Sin resultados.")
        return

    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "degradacion_papel.csv", index=False)

    tabla, por_semilla = resumir(df)
    print(f"\n\n{'=' * 78}\nDEGRADACION POR PAPEL  ({df.semilla.nunique()} semillas, "
          f"{df.registro.nunique()} registros, vias PDF y PNG)\n{'=' * 78}\n")
    print(tabla.to_string(index=False))

    print(f"\n\nPor via de digitalizacion:")
    print(df.groupby(["modelo", "via"])[["desplazamiento", "vuelco"]]
            .mean().round(3).to_string())

    # Comparacion pareada: ambos modelos ven las mismas semillas y registros.
    print(f"\n\n{'=' * 78}\nCOMPARACION PAREADA POR SEMILLA\n{'=' * 78}")
    piv = por_semilla.pivot(index="semilla", columns="modelo",
                            values=["desplazamiento", "tasa_vuelco"])
    for metrica in ("desplazamiento", "tasa_vuelco"):
        if len(piv[metrica].columns) < 2:
            continue
        a_, b_ = piv[metrica]["12 derivaciones"], piv[metrica]["solo II"]
        d = (b_ - a_).to_numpy()
        print(f"\n{metrica}: solo II frente a 12 derivaciones")
        print(f"  {a_.mean():.3f} -> {b_.mean():.3f}   diferencia {d.mean():+.3f} ± {d.std(ddof=1):.3f}")
        print(f"  menor en {(d < 0).sum()} de {len(d)} semillas")
        print("  por semilla: " + "  ".join(f"s{s}:{v:+.3f}" for s, v in zip(a_.index, d)))

    save_json({"semillas": a.seeds, "n_registros": int(df.registro.nunique())},
              a.out / "degradacion_papel.json")
    print(f"\n\nDatos crudos en {a.out / 'degradacion_papel.csv'}")


if __name__ == "__main__":
    main()
