"""Bucle de entrenamiento.

Diferencias de metodo frente al script original, que son las que cambian la
validez de los resultados:

1. Particion en tres vias. El test no interviene ni en `validation_data` ni en
   el early stopping; el modelo se elige mirando validacion.
2. Un solo entrenamiento. El script original llamaba a `fit` una segunda vez
   sobre el mismo objeto `model` ya entrenado, de modo que el segundo
   "experimento" partia de pesos que ya habian visto el test a traves del
   early stopping del primero.
3. El desbalance se corrige una sola vez (`pos_weight` u `oversample`), no con
   aumento-balanceo y `class_weight` a la vez.
4. Semillas fijas y configuracion guardada junto al checkpoint.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config
from .data import build_cache, make_dataloaders, make_splits, pos_weight_from
from .metrics import ranking_metrics, select_threshold, threshold_metrics
from .models import build_model, count_parameters
from .utils import get_device, save_json, set_seed


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device,
            criterion: nn.Module | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Devuelve (etiquetas, probabilidades, perdida media)."""
    model.eval()
    probs, labels, losses = [], [], []
    for x, hrv, y in loader:
        x, hrv, y = x.to(device), hrv.to(device), y.to(device)
        logits = model(x, hrv)
        if criterion is not None:
            losses.append(criterion(logits, y).item())
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
        labels.append(y.float().cpu().numpy())
    return (
        np.concatenate(labels),
        np.concatenate(probs),
        float(np.mean(losses)) if losses else float("nan"),
    )


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer, criterion,
                    device: torch.device, scheduler=None) -> float:
    model.train()
    total, n = 0.0, 0
    for x, hrv, y in loader:
        x, hrv, y = x.to(device), hrv.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x, hrv), y)
        loss.backward()
        # Recorte de gradiente: las redes 1D profundas sobre señales largas
        # producen picos de gradiente al inicio y desestabilizan BatchNorm.
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


def train(cfg: Config, device_str: str | None = None) -> dict:
    set_seed(cfg.seed)
    device = get_device(device_str)
    print(f"[train] dispositivo: {device}")

    build_cache(cfg)
    splits = make_splits(cfg)
    loaders = make_dataloaders(cfg, splits)

    model = build_model(cfg)
    if cfg.use_hrv:
        # Estadisticos de estandarizacion calculados SOLO sobre entrenamiento.
        # Es el unico parametro del pipeline ajustado con datos, y por eso es
        # el unico sitio donde podria filtrarse informacion de validacion o
        # test si se calculara sobre el conjunto completo.
        train_hrv = loaders["train"].dataset.hrv_split
        model.set_hrv_stats(train_hrv.mean(axis=0), train_hrv.std(axis=0))
        print(f"[train] rama HRV activa ({train_hrv.shape[1]} features, "
              f"estandarizadas con {len(train_hrv)} registros de entrenamiento)")
    model = model.to(device)
    print(f"[train] modelo={cfg.model}  parametros={count_parameters(model):,}")

    if cfg.balance == "pos_weight":
        pw = pos_weight_from(loaders["train"].dataset.y)
        print(f"[train] pos_weight = {pw:.3f}")
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device))
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    # OneCycle: calienta el learning rate y despues lo baja de forma suave.
    # Converge en menos epocas que un lr constante y tolera mejor un lr inicial
    # mal elegido, lo que importa cuando cada corrida cuesta minutos en M2.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, epochs=cfg.epochs,
        steps_per_epoch=max(len(loaders["train"]), 1), pct_start=0.2,
    )

    higher_is_better = cfg.monitor != "loss"
    best_score = -np.inf if higher_is_better else np.inf
    best_epoch, patience = -1, 0
    history: list[dict] = []

    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.run_dir / "best.pt"

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], optimizer,
                                     criterion, device, scheduler)
        y_val, p_val, val_loss = predict(model, loaders["val"], device, criterion)
        rank = ranking_metrics(y_val, p_val)

        score = val_loss if cfg.monitor == "loss" else rank[cfg.monitor]
        improved = (score > best_score) if higher_is_better else (score < best_score)

        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_auroc": rank["auroc"], "val_auprc": rank["auprc"],
            "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0,
        })
        print(f"[{epoch:3d}/{cfg.epochs}] train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  val_auroc={rank['auroc']:.4f}  "
              f"val_auprc={rank['auprc']:.4f}  ({time.time() - t0:.1f}s)"
              + ("  <- mejor" if improved else ""))

        if improved:
            best_score, best_epoch, patience = score, epoch, 0
            torch.save({"model_state": model.state_dict(),
                        "config": cfg.to_dict(),
                        "epoch": epoch,
                        f"val_{cfg.monitor}": score}, ckpt_path)
        else:
            patience += 1
            if patience >= cfg.early_stopping_patience:
                print(f"[train] early stopping en la epoca {epoch} "
                      f"(mejor: {best_epoch}, val_{cfg.monitor}={best_score:.4f})")
                break

    # Se restauran los pesos de la mejor epoca segun validacion.
    model.load_state_dict(torch.load(ckpt_path, map_location=device,
                                     weights_only=True)["model_state"])

    # El umbral se fija sobre validacion. Nunca sobre test: elegirlo sobre test
    # convierte el test en un conjunto de ajuste y las metricas dejan de ser
    # una estimacion honesta del rendimiento en datos nuevos.
    y_val, p_val, _ = predict(model, loaders["val"], device)
    threshold = select_threshold(y_val, p_val, rule=cfg.threshold_rule,
                                 target_sensitivity=cfg.target_sensitivity,
                                 fixed=cfg.fixed_threshold)
    val_metrics = threshold_metrics(y_val, p_val, threshold)
    val_metrics.update(ranking_metrics(y_val, p_val))
    print(f"[train] umbral elegido sobre validacion ({cfg.threshold_rule}): {threshold:.4f}")

    save_json({"config": cfg.to_dict(), "history": history,
               "best_epoch": best_epoch, f"best_val_{cfg.monitor}": best_score,
               "threshold": threshold, "val_metrics": val_metrics},
              cfg.run_dir / "training.json")
    save_json({k: v.tolist() for k, v in splits.items()}, cfg.run_dir / "splits.json")

    print(f"[train] artefactos en {cfg.run_dir}")
    return {"run_dir": cfg.run_dir, "threshold": threshold, "best_epoch": best_epoch}


def main() -> None:
    p = argparse.ArgumentParser(description="Entrena el detector de FA.")
    p.add_argument("--task", default="af_vs_afib")
    p.add_argument("--model", default="se_resnet1d", choices=["se_resnet1d", "baseline_cnn"])
    p.add_argument("--source", default="denoised", choices=["denoised", "raw"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--target-fs", type=int, default=500)
    p.add_argument("--balance", default="pos_weight",
                   choices=["pos_weight", "oversample", "none"])
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--threshold-rule", default="youden",
                   choices=["youden", "f1", "target_sensitivity", "fixed"])
    p.add_argument("--leads", nargs="+", default=[],
                   help="Derivaciones que ve el modelo (por defecto las 12). Ej: --leads II")
    p.add_argument("--use-hrv", action="store_true",
                   help="Añade la rama densa de variabilidad del RR (modelo multimodal)")
    p.add_argument("--dilation", type=int, nargs=3, default=[1, 1, 1],
                   metavar=("D1", "D2", "D3"),
                   help="Dilatacion por bloque de baseline_cnn, p. ej. 2 4 1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default="run")
    p.add_argument("--device", default=None, help="cpu, mps o cuda (por defecto, el mejor)")
    a = p.parse_args()

    cfg = Config(
        task=a.task, model=a.model, signal_source=a.source, epochs=a.epochs,
        batch_size=a.batch_size, lr=a.lr, target_fs=a.target_fs, balance=a.balance,
        augment=not a.no_augment, threshold_rule=a.threshold_rule,
        use_hrv=a.use_hrv, baseline_dilation=tuple(a.dilation),
        leads=tuple(a.leads),
        seed=a.seed, run_name=a.run_name,
    )
    train(cfg, a.device)


if __name__ == "__main__":
    main()
