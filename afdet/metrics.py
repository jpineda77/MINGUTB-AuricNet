"""Metricas de rendimiento con lectura clinica e intervalos de confianza.

`accuracy` sola no dice nada util aqui: con 1.780 AFIB y 445 AF, un modelo que
responda siempre "AFIB" acierta el 80 %. Lo que hay que reportar en una
herramienta de apoyo diagnostico es cuantos casos deja pasar (sensibilidad),
cuantas alarmas falsas genera (especificidad) y que confianza merece cada
respuesta que da (VPP/VPN), ademas de metricas independientes del umbral
(AUROC, AUPRC).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Metricas que dependen del umbral de decision."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sens = _safe_div(tp, tp + fn)          # recall de la clase positiva
    spec = _safe_div(tn, tn + fp)          # recall de la clase negativa
    ppv = _safe_div(tp, tp + fp)           # valor predictivo positivo
    npv = _safe_div(tn, tn + fn)           # valor predictivo negativo

    return {
        "threshold": float(threshold),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "f1": _safe_div(2 * ppv * sens, ppv + sens) if (ppv + sens) else float("nan"),
        "accuracy": _safe_div(tp + tn, tp + tn + fp + fn),
        "balanced_accuracy": (sens + spec) / 2,
        # Coeficiente de Matthews: el resumen de una sola cifra menos engañoso
        # bajo desbalance, porque usa las cuatro celdas de la matriz.
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0,
        # Razones de verosimilitud: cuanto mueve el resultado la probabilidad
        # pre-test del paciente. Es el lenguaje habitual en validacion clinica.
        "lr_positive": _safe_div(sens, 1 - spec) if spec < 1 else float("inf"),
        "lr_negative": _safe_div(1 - sens, spec) if spec > 0 else float("nan"),
    }


def ranking_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Metricas independientes del umbral."""
    out = {"auroc": float("nan"), "auprc": float("nan"), "brier": float("nan")}
    if len(np.unique(y_true)) < 2:
        return out
    out["auroc"] = float(roc_auc_score(y_true, y_prob))
    # AUPRC es mas sensible que AUROC al rendimiento sobre la clase rara.
    out["auprc"] = float(average_precision_score(y_true, y_prob))
    # Brier mide calibracion: si el modelo dice 0.8, ¿acierta el 80 % de esas veces?
    out["brier"] = float(brier_score_loss(y_true, y_prob))
    out["prevalence"] = float(np.mean(y_true))
    return out


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray, *,
                     rule: str = "youden", target_sensitivity: float = 0.95,
                     fixed: float = 0.5) -> float:
    """Elige el umbral de decision. Debe llamarse SIEMPRE sobre validacion.

    Fijar 0.5 por defecto, como hacia el script original, es arbitrario: 0.5 es
    optimo solo si las clases estan balanceadas y los dos errores cuestan lo
    mismo, y en cribado de arritmia no se cumple ninguna de las dos cosas.
    """
    if rule == "fixed":
        return float(fixed)

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    if rule == "youden":
        # Maximiza sensibilidad + especificidad - 1: el punto de la curva ROC
        # mas alejado de la diagonal. Trata los dos errores como equivalentes.
        return float(thresholds[np.argmax(tpr - fpr)])

    if rule == "target_sensitivity":
        # Para cribado: se fija la sensibilidad minima aceptable (no perder
        # casos) y se toma el umbral mas especifico que aun la cumple.
        ok = np.where(tpr >= target_sensitivity)[0]
        if len(ok) == 0:
            return float(thresholds[np.argmax(tpr)])
        return float(thresholds[ok[np.argmin(fpr[ok])]])

    if rule == "f1":
        grid = np.linspace(0.01, 0.99, 197)
        scores = [threshold_metrics(y_true, y_prob, t)["f1"] for t in grid]
        return float(grid[int(np.nanargmax(scores))])

    raise ValueError(f"regla de umbral desconocida: {rule!r}")


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, *,
                 n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Intervalos de confianza por bootstrap estratificado sobre el test.

    Con ~334 registros de test una sensibilidad puntual del 0.94 puede
    corresponder a un intervalo de [0.88, 0.98]. Reportar el intervalo evita
    defender una diferencia entre modelos que el tamaño muestral no sostiene.
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    keys = ["sensitivity", "specificity", "ppv", "npv", "f1",
            "accuracy", "balanced_accuracy", "mcc", "auroc", "auprc"]
    samples: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        # Se remuestrea dentro de cada clase para conservar la prevalencia:
        # si no, VPP y VPN oscilarian por el cambio de prevalencia y no por
        # la incertidumbre del modelo.
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yt, yp = y_true[idx], y_prob[idx]
        m = threshold_metrics(yt, yp, threshold)
        m.update(ranking_metrics(yt, yp))
        for k in keys:
            samples[k].append(m.get(k, float("nan")))

    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        k: (float(np.nanpercentile(v, lo_q)), float(np.nanpercentile(v, hi_q)))
        for k, v in samples.items()
    }


def full_report(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, *,
                with_ci: bool = True, seed: int = 0) -> dict:
    """Reporte completo para una particion."""
    report = threshold_metrics(y_true, y_prob, threshold)
    report.update(ranking_metrics(y_true, y_prob))
    report["n"] = int(len(y_true))
    if with_ci:
        report["ci95"] = bootstrap_ci(y_true, y_prob, threshold, seed=seed)
    return report


def format_report(report: dict, class_names: list[str], title: str = "") -> str:
    """Formatea el reporte para consola y para pegar en el documento."""
    ci = report.get("ci95", {})

    def line(label: str, key: str) -> str:
        v = report.get(key, float("nan"))
        if key in ci:
            lo, hi = ci[key]
            return f"  {label:<22s} {v:.4f}   IC95% [{lo:.4f}, {hi:.4f}]"
        return f"  {label:<22s} {v:.4f}"

    neg, pos = class_names
    out = []
    if title:
        out += [title, "=" * len(title)]
    out.append(f"  n = {report['n']}   prevalencia = {report.get('prevalence', float('nan')):.3f}"
               f"   umbral = {report['threshold']:.4f}")
    out.append("")
    out.append("  Independientes del umbral")
    out.append(line("AUROC", "auroc"))
    out.append(line("AUPRC", "auprc"))
    out.append(f"  {'Brier (calibracion)':<22s} {report.get('brier', float('nan')):.4f}")
    out.append("")
    out.append("  En el umbral elegido")
    out.append(line(f"Sensibilidad ({pos})", "sensitivity"))
    out.append(line(f"Especificidad ({neg})", "specificity"))
    out.append(line("VPP", "ppv"))
    out.append(line("VPN", "npv"))
    out.append(line("F1", "f1"))
    out.append(line("Exactitud balanceada", "balanced_accuracy"))
    out.append(line("MCC", "mcc"))
    out.append(f"  {'LR+':<22s} {report.get('lr_positive', float('nan')):.3f}")
    out.append(f"  {'LR-':<22s} {report.get('lr_negative', float('nan')):.3f}")
    out.append("")
    out.append("  Matriz de confusion")
    out.append(f"                      pred {neg:<20s} pred {pos}")
    out.append(f"    real {neg:<15s} {report['tn']:<25d} {report['fp']}")
    out.append(f"    real {pos:<15s} {report['fn']:<25d} {report['tp']}")
    return "\n".join(out)
