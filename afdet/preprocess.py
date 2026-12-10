"""Filtrado y normalizacion de las señales de ECG."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from .config import SAMPLING_RATE_HZ


def bandpass(x: np.ndarray, fs: int = SAMPLING_RATE_HZ,
             low: float = 0.5, high: float = 40.0, order: int = 4) -> np.ndarray:
    """Pasa-banda Butterworth de fase cero sobre un registro (n_leads, n_samples).

    0.5 Hz elimina la deriva de linea base (respiracion, movimiento del
    electrodo) y 40 Hz el ruido muscular y la red electrica, conservando el
    contenido diagnostico del QRS y de las ondas P/f. `filtfilt` aplica el
    filtro en ambos sentidos: no introduce desfase, lo que importa porque el
    modelo aprende relaciones temporales entre derivaciones.
    """
    nyq = fs / 2.0
    b, a = sps.butter(order, [low / nyq, high / nyq], btype="band")
    return sps.filtfilt(b, a, x, axis=-1).astype(np.float32)


def notch(x: np.ndarray, fs: int = SAMPLING_RATE_HZ,
          freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Elimina la interferencia de red. 50 Hz en Colombia y China; 60 Hz en EE.UU."""
    b, a = sps.iirnotch(freq / (fs / 2.0), q)
    return sps.filtfilt(b, a, x, axis=-1).astype(np.float32)


def resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """Remuestreo por decimacion entera con filtro anti-aliasing."""
    if fs_in == fs_out:
        return x
    if fs_in % fs_out != 0:
        raise ValueError(f"{fs_in} Hz no es multiplo de {fs_out} Hz")
    return sps.decimate(x, fs_in // fs_out, axis=-1, zero_phase=True).astype(np.float32)


def normalize(x: np.ndarray, mode: str = "zscore", eps: float = 1e-6) -> np.ndarray:
    """Normaliza cada derivacion dentro de su propio registro.

    Es deliberado que los estadisticos se calculen por registro y no sobre el
    conjunto de entrenamiento: asi no hay ningun parametro compartido entre
    particiones (imposible que haya fuga hacia validacion o test) y en
    despliegue un ECG nuevo se normaliza solo, sin depender de constantes
    guardadas junto al modelo.

    El script original importaba `StandardScaler` pero nunca lo aplicaba, de
    modo que la red recibia microvoltios crudos (rango de +-3000).
    """
    if mode == "none":
        return x.astype(np.float32)

    if mode == "zscore":
        mu = x.mean(axis=-1, keepdims=True)
        sd = x.std(axis=-1, keepdims=True)
        return ((x - mu) / (sd + eps)).astype(np.float32)

    if mode == "robust":
        # Mediana e IQR: no se dejan arrastrar por artefactos de gran amplitud.
        med = np.median(x, axis=-1, keepdims=True)
        q75, q25 = np.percentile(x, [75, 25], axis=-1, keepdims=True)
        return ((x - med) / (q75 - q25 + eps)).astype(np.float32)

    raise ValueError(f"normalizacion desconocida: {mode!r}")


def interpolate_nans(x: np.ndarray) -> np.ndarray:
    """Rellena NaN por interpolacion lineal a lo largo del tiempo, derivacion a derivacion.

    Ultimo recurso cuando no hay una version limpia del registro. Si una
    derivacion es NaN por completo se deja en cero, que es lo que el modelo
    interpreta como derivacion ausente (lo mismo que produce `lead_dropout`).
    """
    x = x.astype(np.float32, copy=True)
    for lead in range(x.shape[0]):
        v = x[lead]
        bad = np.isnan(v)
        if not bad.any():
            continue
        if bad.all():
            x[lead] = 0.0
            continue
        idx = np.arange(len(v))
        x[lead] = np.interp(idx, idx[~bad], v[~bad]).astype(np.float32)
    return x


def preprocess_record(x: np.ndarray, *, source: str, target_fs: int,
                      normalization: str) -> np.ndarray:
    """Cadena completa para un registro (n_leads, n_samples).

    Las señales de `ECGDataDenoised` ya vienen filtradas por los autores del
    dataset, de modo que solo se filtran las crudas. Volver a filtrar lo ya
    filtrado atenuaria de mas las ondas f, que son justamente la marca
    morfologica que separa fibrilacion de flutter.
    """
    if source == "raw":
        x = bandpass(x)
    x = resample(x, SAMPLING_RATE_HZ, target_fs)
    return normalize(x, normalization)
