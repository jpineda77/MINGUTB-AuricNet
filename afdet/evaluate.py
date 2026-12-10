"""Evaluacion sobre el conjunto de test y generacion de figuras.

Se ejecuta una sola vez por experimento, cuando el modelo y el umbral ya estan
fijados con validacion. Repetir esta evaluacion cambiando hiperparametros hasta
que el numero guste equivale a entrenar sobre el test.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

# Se respeta unicamente el backend "en linea" de Spyder y Jupyter
# ("module://matplotlib_inline.backend_inline"), que dibuja en el panel de
# graficos. Cualquier otro se sustituye por Agg: los backends de ventana
# (MacOSX, Qt, Tk) son el defecto al ejecutar por terminal y ahi `plt.show()`
# bloquea el proceso hasta que alguien cierre la ventana a mano, lo que deja
# colgada una evaluacion lanzada por linea de comandos o en segundo plano.
if not matplotlib.get_backend().lower().startswith("module://"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import Config
from .data import ECGDataset, make_dataloaders
from .metrics import format_report, full_report
from .models import build_model
from .train import predict
from .utils import get_device, load_json, save_json, set_seed

#: Cuando es True, cada figura se muestra ademas de guardarse. Lo activa
#: `evaluate(..., show=True)`, que es como se usa desde Spyder.
SHOW_FIGURES = False


def _finish(fig, path: Path) -> None:
    """Guarda la figura y la muestra o la cierra segun el modo de ejecucion."""
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    if SHOW_FIGURES:
        # block=False para que la evaluacion no se detenga esperando a que se
        # cierre una ventana. Los backends en linea ignoran el argumento.
        plt.show(block=False)
    else:
        plt.close(fig)


def config_from_dict(d: dict) -> Config:
    """Reconstruye la Config guardada. JSON no distingue tupla de lista."""
    d = dict(d)
    d["resnet_channels"] = tuple(d.get("resnet_channels", (64, 128, 192, 256)))
    d["baseline_dilation"] = tuple(d.get("baseline_dilation", (1, 1, 1)))
    d["leads"] = tuple(d.get("leads", ()))
    valid = set(Config.__dataclass_fields__)
    return Config(**{k: v for k, v in d.items() if k in valid})


# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------

def plot_roc(y, p, auroc, threshold, out: Path) -> None:
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmin(np.abs(thr - threshold)))
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUROC = {auroc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Azar")
    ax.scatter([fpr[i]], [tpr[i]], color="crimson", zorder=5,
               label=f"Umbral operativo = {threshold:.3f}")
    ax.set_xlabel("1 - Especificidad (tasa de falsos positivos)")
    ax.set_ylabel("Sensibilidad (tasa de verdaderos positivos)")
    ax.set_title("Curva ROC - conjunto de test")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.3)
    _finish(fig, out)


def plot_pr(y, p, auprc, out: Path) -> None:
    prec, rec, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(rec, prec, lw=2, label=f"AUPRC = {auprc:.3f}")
    ax.axhline(np.mean(y), ls="--", color="gray", lw=1,
               label=f"Prevalencia = {np.mean(y):.3f}")
    ax.set_xlabel("Sensibilidad (recall)")
    ax.set_ylabel("VPP (precision)")
    ax.set_title("Curva precision-sensibilidad - conjunto de test")
    ax.legend(loc="lower left", frameon=False)
    ax.grid(alpha=0.3)
    _finish(fig, out)


def plot_confusion(report: dict, class_names: list[str], out: Path) -> None:
    cm = np.array([[report["tn"], report["fp"]], [report["fn"], report["tp"]]])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.1%})", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=12)
    ax.set_xticks([0, 1], [f"Pred. {c}" for c in class_names])
    ax.set_yticks([0, 1], [f"Real {c}" for c in class_names])
    ax.set_title("Matriz de confusion - conjunto de test")
    fig.colorbar(im, ax=ax, label="Proporcion por fila")
    _finish(fig, out)


def plot_calibration(y, p, out: Path) -> None:
    """Compara la probabilidad que declara el modelo con la frecuencia real.

    Importa en una herramienta de apoyo: si el sistema dice "85 % de
    probabilidad de fibrilacion", el clinico necesita que esa cifra signifique
    algo. Un modelo puede tener AUROC alto y estar mal calibrado.
    """
    n_bins = min(10, max(3, len(y) // 30))
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Calibracion perfecta")
    ax.plot(mean_pred, frac_pos, "o-", lw=2, label="Modelo")
    ax.set_xlabel("Probabilidad predicha media")
    ax.set_ylabel("Frecuencia observada de la clase positiva")
    ax.set_title("Curva de calibracion - conjunto de test")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.3)
    _finish(fig, out)


def plot_history(history: list[dict], out: Path) -> None:
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(h["epoch"], h["train_loss"], label="Entrenamiento")
    axes[0].plot(h["epoch"], h["val_loss"], label="Validacion")
    axes[0].set_xlabel("Epoca"); axes[0].set_ylabel("Perdida")
    axes[0].set_title("Curva de perdida"); axes[0].legend(frameon=False); axes[0].grid(alpha=0.3)

    axes[1].plot(h["epoch"], h["val_auroc"], label="AUROC")
    axes[1].plot(h["epoch"], h["val_auprc"], label="AUPRC")
    axes[1].set_xlabel("Epoca"); axes[1].set_ylabel("Valor")
    axes[1].set_title("Metricas en validacion"); axes[1].legend(frameon=False); axes[1].grid(alpha=0.3)
    _finish(fig, out)


def plot_score_distribution(y, p, threshold, class_names, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.hist(p[y == 0], bins=30, alpha=0.6, label=class_names[0], density=True)
    ax.hist(p[y == 1], bins=30, alpha=0.6, label=class_names[1], density=True)
    ax.axvline(threshold, color="crimson", ls="--", lw=2, label=f"Umbral = {threshold:.3f}")
    ax.set_xlabel("Probabilidad predicha"); ax.set_ylabel("Densidad")
    ax.set_title("Separacion de las clases en test")
    ax.legend(frameon=False)
    _finish(fig, out)


# --------------------------------------------------------------------------

def evaluate(run_dir: Path, device_str: str | None = None,
             split: str = "test", n_boot: int = 2000, show: bool = False) -> dict:
    global SHOW_FIGURES
    SHOW_FIGURES = show
    run_dir = Path(run_dir)
    training = load_json(run_dir / "training.json")
    cfg = config_from_dict(training["config"])
    threshold = training["threshold"]
    set_seed(cfg.seed)

    device = get_device(device_str)
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    splits = {k: np.array(v) for k, v in load_json(run_dir / "splits.json").items()}
    loaders = make_dataloaders(cfg, splits)

    y, p, _ = predict(model, loaders[split], device)
    report = full_report(y, p, threshold, with_ci=n_boot > 0, seed=cfg.seed)

    text = format_report(report, cfg.class_names,
                         title=f"{cfg.task} | {cfg.model} | particion: {split}")
    print("\n" + text + "\n")

    figs = run_dir / "figures"; figs.mkdir(exist_ok=True)
    plot_roc(y, p, report["auroc"], threshold, figs / f"roc_{split}.png")
    plot_pr(y, p, report["auprc"], figs / f"pr_{split}.png")
    plot_confusion(report, cfg.class_names, figs / f"confusion_{split}.png")
    plot_calibration(y, p, figs / f"calibration_{split}.png")
    plot_score_distribution(y, p, threshold, cfg.class_names, figs / f"scores_{split}.png")
    if training.get("history"):
        plot_history(training["history"], figs / "history.png")

    # Predicciones por registro: permite revisar los casos mal clasificados
    # junto a sus features clinicas, que suele dar material para la discusion.
    ds: ECGDataset = loaders[split].dataset
    meta = pd.read_csv(cfg.cache_path / "meta.csv").iloc[ds.indices].reset_index(drop=True)
    meta["y_true"] = y.astype(int)
    meta["y_prob"] = p
    meta["y_pred"] = (p >= threshold).astype(int)
    meta["correcto"] = meta["y_true"] == meta["y_pred"]
    meta.to_csv(run_dir / f"predictions_{split}.csv", index=False)

    save_json(report, run_dir / f"metrics_{split}.json")
    (run_dir / f"report_{split}.txt").write_text(text)
    print(f"[eval] figuras en {figs}")
    print(f"[eval] errores: {(~meta['correcto']).sum()} de {len(meta)} "
          f"-> revisalos en predictions_{split}.csv")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Evalua un experimento entrenado.")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--device", default=None)
    p.add_argument("--n-boot", type=int, default=2000,
                   help="Repeticiones de bootstrap para los IC95 (0 los desactiva)")
    a = p.parse_args()
    evaluate(a.run_dir, a.device, a.split, a.n_boot)


if __name__ == "__main__":
    main()
