"""Inferencia sobre un ECG suelto.

Es el punto de entrada que consumira la aplicacion web: recibe la ruta de un
CSV de 12 derivaciones y devuelve probabilidad, clase y umbral aplicado, sin
depender de nada del entrenamiento salvo el checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .config import SAMPLING_RATE_HZ
from .data import read_ecg_csv
from .features import FEATURE_NAMES, N_FEATURES, hrv_features
from .models import build_model
from .preprocess import bandpass, normalize, resample
from .utils import get_device, load_json


class AFPredictor:
    """Carga el modelo una vez y clasifica registros sucesivos.

    En un servicio web conviene instanciarlo al arrancar y reutilizarlo: cargar
    el checkpoint en cada peticion domina el tiempo de respuesta.
    """

    def __init__(self, run_dir: Path, device: str | None = None):
        self.run_dir = Path(run_dir)
        training = load_json(self.run_dir / "training.json")

        from .evaluate import config_from_dict
        self.cfg = config_from_dict(training["config"])
        self.threshold: float = training["threshold"]

        self.device = get_device(device)
        ckpt = torch.load(self.run_dir / "best.pt", map_location=self.device,
                          weights_only=True)
        self.model = build_model(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    def preprocess(self, x: np.ndarray, *, already_filtered: bool | None = None) -> np.ndarray:
        """Aplica al ECG el mismo tratamiento que vio el modelo al entrenarse.

        Cualquier diferencia entre esta cadena y la de entrenamiento se traduce
        en una caida silenciosa de rendimiento en produccion: el modelo recibe
        una distribucion que no es la que aprendio.
        """
        if already_filtered is None:
            already_filtered = self.cfg.signal_source == "denoised"
        if not already_filtered:
            x = bandpass(x)
        x = resample(x, SAMPLING_RATE_HZ, self.cfg.target_fs)
        return normalize(x, self.cfg.normalization)

    @torch.no_grad()
    def predict_array(self, x: np.ndarray, **kw) -> dict:
        """x: (12, 5000) en las unidades originales del dataset."""
        x = np.asarray(x, dtype=np.float32)

        # El HRV se calcula sobre la señal filtrada pero SIN normalizar: los
        # intervalos RR son tiempos, y normalizar en amplitud no los cambia,
        # pero el detector espera la escala con la que fue validado.
        hrv = np.zeros(N_FEATURES, dtype=np.float32)
        if self.cfg.use_hrv:
            hrv = np.nan_to_num(hrv_features(
                (x[self.cfg.lead_indices] if self.cfg.leads else x).astype(np.float64)),
                                nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        if self.cfg.leads:
            x = x[self.cfg.lead_indices]
        z = self.preprocess(x, **kw)
        t = torch.from_numpy(z).unsqueeze(0).to(self.device)
        h = torch.from_numpy(hrv).unsqueeze(0).to(self.device)

        prob = float(torch.sigmoid(self.model(t, h)).item())
        idx = int(prob >= self.threshold)
        out = {
            "probabilidad_positiva": prob,
            "clase": self.cfg.class_names[idx],
            "clase_indice": idx,
            "umbral": self.threshold,
            # Margen respecto al umbral: cerca de 0 la decision es fragil y
            # conviene que la interfaz lo señale en vez de dar un veredicto seco.
            "margen": abs(prob - self.threshold),
            "clases": self.cfg.class_names,
        }
        if self.cfg.use_hrv:
            # Se devuelven las features medidas: son magnitudes que un clinico
            # puede contrastar (frecuencia, SDNN, pNN50), y dan a la interfaz
            # algo que mostrar junto a la probabilidad en vez de un numero solo.
            out["hrv"] = {k: float(v) for k, v in zip(FEATURE_NAMES, hrv)}
        return out

    def predict_csv(self, path: Path, *, source: str | None = None) -> dict:
        source = source or self.cfg.signal_source
        x = read_ecg_csv(Path(path), source)
        out = self.predict_array(x, already_filtered=(source == "denoised"))
        out["archivo"] = str(path)
        return out


def main() -> None:
    p = argparse.ArgumentParser(description="Clasifica un ECG de 12 derivaciones.")
    p.add_argument("run_dir", type=Path)
    p.add_argument("csv", type=Path, nargs="+")
    p.add_argument("--source", default=None, choices=["denoised", "raw"],
                   help="Formato del CSV. Por defecto, el usado al entrenar.")
    p.add_argument("--device", default=None)
    a = p.parse_args()

    predictor = AFPredictor(a.run_dir, a.device)
    for csv in a.csv:
        r = predictor.predict_csv(csv, source=a.source)
        print(f"{Path(csv).name}: {r['clase']}  "
              f"p={r['probabilidad_positiva']:.4f}  (umbral {r['umbral']:.3f})")


if __name__ == "__main__":
    main()
