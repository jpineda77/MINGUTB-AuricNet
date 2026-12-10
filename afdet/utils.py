"""Utilidades transversales: reproducibilidad, dispositivo y E/S de JSON."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fija todas las fuentes de aleatoriedad del pipeline.

    El script original no fijaba ninguna: la particion, la inicializacion de
    pesos y el aumento cambiaban en cada ejecucion, de modo que dos corridas
    del mismo codigo daban metricas distintas y no habia forma de saber si una
    mejora venia del cambio o del azar.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)   # cuDNN/MPS no lo soportan del todo


def get_device(prefer: str | None = None) -> torch.device:
    """Selecciona dispositivo. En Apple Silicon, MPS usa la GPU integrada."""
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default))


def load_json(path: Path):
    return json.loads(Path(path).read_text())


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"no serializable: {type(o)}")
