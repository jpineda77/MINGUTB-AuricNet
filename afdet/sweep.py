"""Barrido de semillas: repite cada configuracion y agrega media +- desviacion.

Una sola corrida no distingue una mejora real del ruido del entrenamiento. Con
2.225 registros y un test de 334, el azar de la particion y de la
inicializacion mueve el AUROC varias centesimas, que es del mismo orden que las
diferencias que se quieren defender.

La semilla cambia **a la vez** la particion y la inicializacion de pesos. Es
deliberado: la variabilidad que interesa reportar en un dataset de este tamaño
incluye la de la particion, no solo la del optimizador. Un modelo que solo se
ve bien con un reparto afortunado de los 334 registros de test no es un modelo
mejor.

Como todas las configuraciones comparten la lista de semillas, comparten
particion semilla a semilla, y la comparacion se puede hacer **pareada**: la
diferencia dentro de cada semilla elimina el efecto del reparto y es bastante
mas sensible que comparar dos medias independientes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR, Config
from .evaluate import evaluate
from .train import train
from .utils import load_json, save_json

#: Metricas que se agregan en la tabla final.
METRICS = ["auroc", "auprc", "sensitivity", "specificity", "ppv", "npv",
           "f1", "balanced_accuracy", "mcc"]

#: Configuraciones a comparar. La clave es la etiqueta que sale en la tabla.
DEFAULT_CONFIGS: dict[str, dict] = {
    "CNN original":       dict(model="baseline_cnn", use_hrv=False),
    "SE-ResNet1D":        dict(model="se_resnet1d", use_hrv=False),
    "SE-ResNet1D + HRV":  dict(model="se_resnet1d", use_hrv=True),
    # Modelo para entradas de papel: solo la tira de ritmo. Se incluye en el
    # barrido para poder declarar cuanto cuesta esa restriccion sobre señal
    # digital, que es la comparacion que un jurado va a pedir; su ventaja esta
    # en otra entrada (apartado 6.5 del README), no aqui.
    "SE-ResNet1D + HRV (solo II)": dict(model="se_resnet1d", use_hrv=True,
                                        leads=("II",)),
}


def run_sweep(configs: dict[str, dict], seeds: list[int], task: str = "af_vs_afib",
              epochs: int = 60, device: str | None = None) -> pd.DataFrame:
    """Entrena y evalua cada (configuracion, semilla). Devuelve una fila por corrida."""
    rows = []
    total = len(configs) * len(seeds)
    k = 0

    for label, overrides in configs.items():
        for seed in seeds:
            k += 1
            print(f"\n{'=' * 70}\n[{k}/{total}] {label}  semilla={seed}\n{'=' * 70}")

            cfg = Config(task=task, epochs=epochs, seed=seed,
                         run_name=f"seed{seed}", **overrides)

            if (cfg.run_dir / "metrics_test.json").exists():
                print(f"[sweep] ya evaluado, se reutiliza: {cfg.run_dir.name}")
            else:
                train(cfg, device)
                # n_boot=0: la incertidumbre que se reporta aqui es la
                # dispersion entre semillas, no el bootstrap dentro de una
                # sola particion. Calcular ambas seria redundante y lento.
                evaluate(cfg.run_dir, device, split="test", n_boot=0)

            m = load_json(cfg.run_dir / "metrics_test.json")
            t = load_json(cfg.run_dir / "training.json")
            rows.append({
                "configuracion": label, "semilla": seed,
                "run_dir": cfg.run_dir.name,
                "epoca_mejor": t["best_epoch"], "umbral": m["threshold"],
                "fn": m["fn"], "fp": m["fp"],
                **{k_: m[k_] for k_ in METRICS},
            })

    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Media y desviacion tipica de cada metrica, por configuracion."""
    g = df.groupby("configuracion", sort=False)[METRICS]
    mean, std = g.mean(), g.std()
    out = pd.DataFrame(index=mean.index)
    for m in METRICS:
        out[m] = [f"{mu:.3f} ± {sd:.3f}" for mu, sd in zip(mean[m], std[m])]
    out.insert(0, "n_semillas", df.groupby("configuracion", sort=False).size())
    return out.reset_index()


def paired_comparison(df: pd.DataFrame, base: str, variant: str,
                      metric: str = "auroc") -> dict:
    """Compara dos configuraciones semilla a semilla.

    Al compartir semilla comparten particion, de modo que la diferencia por
    semilla aisla el efecto de la configuracion. Se reporta ademas en cuantas
    semillas mejoro: con 5 corridas es una lectura mas honesta que un p-valor,
    porque no hay potencia estadistica para sostener un contraste formal.
    """
    a = df[df.configuracion == base].set_index("semilla")[metric]
    b = df[df.configuracion == variant].set_index("semilla")[metric]
    comunes = sorted(set(a.index) & set(b.index))
    if not comunes:
        return {}

    diff = np.array([b[s] - a[s] for s in comunes])
    return {
        "metrica": metric,
        "base": base, "variante": variant,
        "n_semillas": len(comunes),
        "media_base": float(a[comunes].mean()),
        "media_variante": float(b[comunes].mean()),
        "diferencia_media": float(diff.mean()),
        "diferencia_std": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
        "semillas_que_mejoran": int((diff > 0).sum()),
        "diferencia_por_semilla": {int(s): float(d) for s, d in zip(comunes, diff)},
    }


def fusionar_corridas(df_nuevo: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Combina el barrido actual con lo ya registrado en `corridas.csv`.

    Un barrido rara vez cubre todas las configuraciones de una tarea: las
    grandes cuestan casi una hora por corrida, asi que se lanzan por partes.
    Reescribir el archivo con solo lo de esta tanda borraria el trabajo de las
    anteriores -no los modelos, que siguen en `artifacts/`, pero si la tabla
    agregada y las comparaciones pareadas, que es lo que se lleva al documento-.

    Las filas nuevas **reemplazan** a las viejas con la misma
    (configuracion, semilla): si una corrida se repite, manda la ultima.
    """
    if not path.exists():
        return df_nuevo

    try:
        previo = pd.read_csv(path)
    except Exception as exc:
        print(f"[sweep] no se pudo leer {path.name} ({exc}); se escribe de cero")
        return df_nuevo

    clave = ["configuracion", "semilla"]
    if not set(clave).issubset(previo.columns):
        return df_nuevo

    nuevas = set(map(tuple, df_nuevo[clave].to_numpy()))
    conserva = ~previo[clave].apply(tuple, axis=1).isin(nuevas)
    n_conservadas = int(conserva.sum())

    if n_conservadas:
        print(f"[sweep] se conservan {n_conservadas} corridas previas de "
              f"{sorted(set(previo[conserva].configuracion))}")

    return pd.concat([previo[conserva], df_nuevo], ignore_index=True)


def _ordenar(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena por el orden canonico de DEFAULT_CONFIGS, y despues por semilla."""
    orden = {k: i for i, k in enumerate(DEFAULT_CONFIGS)}
    return (df.assign(_o=df.configuracion.map(lambda c: orden.get(c, 999)))
              .sort_values(["_o", "semilla"]).drop(columns="_o")
              .reset_index(drop=True))


def main() -> None:
    p = argparse.ArgumentParser(description="Barrido de semillas y agregacion.")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--task", default="af_vs_afib")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--device", default=None)
    p.add_argument("--configs", nargs="+", default=None,
                   help="Subconjunto de configuraciones a barrer, por su etiqueta. "
                        "Util cuando una tarea grande hace inviable barrerlas todas: "
                        "afib_vs_rest cuesta ~50 min por corrida.")
    p.add_argument("--out", type=Path, default=None,
                   help="Por defecto artifacts/sweep__<tarea>, para que los "
                        "resultados de tareas distintas no se pisen.")
    a = p.parse_args()

    configs = DEFAULT_CONFIGS
    if a.configs:
        faltan = [c for c in a.configs if c not in DEFAULT_CONFIGS]
        if faltan:
            raise SystemExit(f"Configuraciones desconocidas: {faltan}. "
                             f"Disponibles: {list(DEFAULT_CONFIGS)}")
        configs = {k: DEFAULT_CONFIGS[k] for k in a.configs}

    if a.out is None:
        a.out = ARTIFACTS_DIR / f"sweep__{a.task}"

    df = run_sweep(configs, a.seeds, a.task, a.epochs, a.device)

    a.out.mkdir(parents=True, exist_ok=True)
    # Se anota, no se sobrescribe: la tabla y las comparaciones se recalculan
    # sobre TODO lo acumulado, no solo sobre lo de esta tanda.
    df = _ordenar(fusionar_corridas(df, a.out / "corridas.csv"))
    df.to_csv(a.out / "corridas.csv", index=False)

    tabla = aggregate(df)
    print(f"\n\n{'=' * 78}\nRESULTADOS AGREGADOS  "
          f"({df.semilla.nunique()} semillas, {len(df)} corridas acumuladas)"
          f"\n{'=' * 78}\n")
    print(tabla.to_string(index=False))

    # Todas las configuraciones presentes en el acumulado, en orden canonico.
    etiquetas = [c for c in DEFAULT_CONFIGS if c in set(df.configuracion)]
    comparaciones = []
    print(f"\n\n{'=' * 78}\nCOMPARACIONES PAREADAS (misma semilla, misma particion)\n{'=' * 78}")
    pares = [(etiquetas[i], etiquetas[i + 1]) for i in range(len(etiquetas) - 1)]
    for base, variante in pares:
        for metric in ["auroc", "auprc"]:
            c = paired_comparison(df, base, variante, metric)
            if not c:
                continue
            comparaciones.append(c)
            print(f"\n{variante}  frente a  {base}   [{metric.upper()}]")
            print(f"  {c['media_base']:.4f} -> {c['media_variante']:.4f}   "
                  f"diferencia {c['diferencia_media']:+.4f} ± {c['diferencia_std']:.4f}")
            print(f"  mejora en {c['semillas_que_mejoran']} de {c['n_semillas']} semillas")
            print("  por semilla: " + "  ".join(
                f"s{s}:{d:+.4f}" for s, d in c["diferencia_por_semilla"].items()))

    save_json({"semillas": a.seeds, "comparaciones": comparaciones},
              a.out / "comparaciones.json")
    (a.out / "tabla.md").write_text(tabla.to_markdown(index=False))
    print(f"\n\nResultados en {a.out}")


if __name__ == "__main__":
    main()
