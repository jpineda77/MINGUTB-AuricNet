"""Tabla comparativa entre experimentos, lista para pegar en el documento."""

from __future__ import annotations

import argparse
from pathlib import Path

from .utils import load_json

COLUMNS = [
    ("auroc", "AUROC"),
    ("auprc", "AUPRC"),
    ("sensitivity", "Sensibilidad"),
    ("specificity", "Especificidad"),
    ("ppv", "VPP"),
    ("npv", "VPN"),
    ("f1", "F1"),
    ("balanced_accuracy", "Exact. bal."),
    ("mcc", "MCC"),
]


def etiqueta(config: dict) -> str:
    """Nombre legible del experimento.

    `config["model"]` sola no distingue las variantes: tres corridas con la
    misma arquitectura y distinta rama de HRV o distinto juego de derivaciones
    aparecerian como tres filas identicas en la tabla del documento.
    """
    nombre = config["model"]
    if config.get("use_hrv"):
        nombre += " + HRV"
    leads = config.get("leads") or []
    if leads:
        nombre += f" (solo {', '.join(leads)})"
    return nombre


def cell(report: dict, key: str, with_ci: bool) -> str:
    v = report.get(key, float("nan"))
    ci = report.get("ci95", {}).get(key)
    if with_ci and ci:
        return f"{v:.3f} [{ci[0]:.3f}–{ci[1]:.3f}]"
    return f"{v:.3f}"


def main() -> None:
    p = argparse.ArgumentParser(description="Compara experimentos ya evaluados.")
    p.add_argument("run_dirs", type=Path, nargs="+")
    p.add_argument("--split", default="test")
    p.add_argument("--no-ci", action="store_true", help="Omite los IC95, tabla mas compacta")
    a = p.parse_args()

    rows = []
    for d in a.run_dirs:
        path = d / f"metrics_{a.split}.json"
        if not path.exists():
            print(f"[compare] falta {path}, ejecuta primero afdet.evaluate")
            continue
        report = load_json(path)
        training = load_json(d / "training.json")
        rows.append((etiqueta(training["config"]), d.name, report))

    if not rows:
        return

    header = ["Modelo"] + [label for _, label in COLUMNS]
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for model, _, report in rows:
        print("| " + " | ".join([model] +
              [cell(report, k, not a.no_ci) for k, _ in COLUMNS]) + " |")

    print()
    for model, name, report in rows:
        print(f"{model} ({name}): n={report['n']}  umbral={report['threshold']:.4f}  "
              f"VP={report['tp']} VN={report['tn']} FP={report['fp']} FN={report['fn']}")


if __name__ == "__main__":
    main()
