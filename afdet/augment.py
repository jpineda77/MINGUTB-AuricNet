"""Aumento de datos en linea para ECG de 12 derivaciones.

Cada transformacion imita una fuente de variabilidad real de la adquisicion,
no una deformacion arbitraria: si el aumento produce trazados que no podrian
salir de un electrocardiografo, el modelo aprende a ser invariante a algo que
nunca vera y se desperdicia capacidad.

Se aplica SOLO al conjunto de entrenamiento y con fin de regularizacion. El
balanceo de clases se resuelve aparte (`pos_weight` u `oversample`); mezclar
las dos cosas -como hacia el script original, que replicaba la clase minoritaria
por aumento y ademas pasaba `class_weight` a `fit`- corrige el desbalance dos
veces y sobrepondera la clase rara.
"""

from __future__ import annotations

import numpy as np

from .config import SAMPLING_RATE_HZ


def add_gaussian_noise(x: np.ndarray, level: float = 0.02) -> np.ndarray:
    """Ruido termico y muscular de banda ancha, escalado a la amplitud del registro."""
    sigma = level * np.std(x)
    return x + np.random.normal(0.0, sigma, x.shape).astype(np.float32)


def time_shift(x: np.ndarray, max_shift: int = 500) -> np.ndarray:
    """Desplaza el trazado en el tiempo.

    Fuerza al modelo a no depender de donde cae el primer QRS dentro de la
    ventana de 10 s. Es circular, de modo que introduce una discontinuidad en
    el punto de corte; con un desplazamiento de hasta 1 s sobre 10 s el efecto
    es marginal frente al beneficio de la invarianza temporal.
    """
    shift = np.random.randint(-max_shift, max_shift + 1)
    return np.roll(x, shift, axis=-1)


def amplitude_scale(x: np.ndarray, low: float = 0.85, high: float = 1.15) -> np.ndarray:
    """Variacion global de ganancia (contacto del electrodo, habito corporal)."""
    return x * np.random.uniform(low, high)


def per_lead_scale(x: np.ndarray, sigma: float = 0.08) -> np.ndarray:
    """Ganancia independiente por derivacion: colocacion imperfecta de electrodos."""
    gains = np.random.normal(1.0, sigma, (x.shape[0], 1)).astype(np.float32)
    return x * gains


def baseline_wander(x: np.ndarray, fs: int = SAMPLING_RATE_HZ,
                    amplitude: float = 0.05) -> np.ndarray:
    """Deriva de linea base de muy baja frecuencia (respiracion, 0.15-0.5 Hz)."""
    t = np.arange(x.shape[-1], dtype=np.float32) / fs
    freq = np.random.uniform(0.15, 0.5)
    phase = np.random.uniform(0.0, 2 * np.pi)
    wander = amplitude * np.std(x) * np.sin(2 * np.pi * freq * t + phase)
    return x + wander.astype(np.float32)


def lead_dropout(x: np.ndarray, max_leads: int = 2) -> np.ndarray:
    """Anula derivaciones al azar: electrodo suelto o derivacion inservible.

    Es el aumento mas util en 12 derivaciones. Sin el, la red tiende a apoyarse
    en una o dos derivaciones (tipicamente II y V1) y se vuelve fragil cuando
    justo esas vienen con artefacto.

    No se aplica cuando el modelo trabaja con una sola derivacion: anularla
    dejaria la entrada en blanco y la etiqueta seguiria siendo la del registro,
    de modo que la red aprenderia a asociar una señal vacia con una clase.
    """
    n = x.shape[0]
    if n <= 1:
        return x

    x = x.copy()
    # Nunca se anulan todas: siempre queda al menos una derivacion con señal.
    k = np.random.randint(1, min(max_leads, n - 1) + 1)
    leads = np.random.choice(n, size=k, replace=False)
    x[leads] = 0.0
    return x


def powerline_noise(x: np.ndarray, fs: int = SAMPLING_RATE_HZ,
                    freq: float = 50.0, amplitude: float = 0.03) -> np.ndarray:
    """Interferencia de red electrica."""
    t = np.arange(x.shape[-1], dtype=np.float32) / fs
    noise = amplitude * np.std(x) * np.sin(2 * np.pi * freq * t)
    return x + noise.astype(np.float32)


#: (transformacion, probabilidad de aplicarse)
DEFAULT_PIPELINE = [
    (add_gaussian_noise, 0.5),
    (time_shift,         0.5),
    (amplitude_scale,    0.5),
    (per_lead_scale,     0.3),
    (baseline_wander,    0.3),
    (lead_dropout,       0.2),
    (powerline_noise,    0.2),
]


def augment_record(x: np.ndarray, pipeline=DEFAULT_PIPELINE) -> np.ndarray:
    """Aplica el pipeline a un registro (n_leads, n_samples)."""
    x = x.astype(np.float32, copy=True)
    for fn, p in pipeline:
        if np.random.rand() < p:
            x = fn(x)
    return x
