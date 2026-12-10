"""Configuracion central del proyecto.

Todo lo que se toca entre experimentos vive aqui. El resto del codigo no
contiene rutas ni hiperparametros literales, para que un experimento quede
descrito por completo con este archivo mas la semilla.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Literal

# --------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent          # raiz del repositorio

#: Donde esta la base Chapman-Shaoxing. Por omision, dentro del repositorio,
#: que es donde la deja `datos/chapman_shaoxing/descargar.py`. Si la tiene en
#: otro disco, apunte ahi con la variable de entorno AFDET_DATOS y no toque
#: este archivo:
#:
#:     export AFDET_DATOS=/Volumes/Externo/ECGData
#:
#: La variable debe apuntar a una carpeta que contenga `Diagnostics.xlsx` y
#: `ECGDataDenoised/`.
import os as _os

_env = _os.environ.get("AFDET_DATOS")
BASE_DIR = Path(_env).expanduser().resolve() if _env else ROOT / "datos" / "chapman_shaoxing"

#: Etiquetas de ritmo y features clinicas, una fila por registro.
DIAGNOSTICS_XLSX = BASE_DIR / "Diagnostics.xlsx"

#: Señales crudas tal como las publica Chapman-Shaoxing (con cabecera de derivaciones).
RAW_ECG_DIR = BASE_DIR / "ECGData"

#: Señales ya filtradas por los autores del dataset (sin cabecera).
DENOISED_ECG_DIR = BASE_DIR / "ECGDataDenoised"

#: Cache de señal preprocesada. Se reconstruye solo; no se versiona.
CACHE_DIR = ROOT / "cache"

#: Corridas de entrenamiento. Las dos desplegadas viven en `modelos/`.
ARTIFACTS_DIR = ROOT / "artifacts"

#: Los dos modelos que se publican con el repositorio, ya entrenados.
MODELOS_DIR = ROOT / "modelos"
MODELO_12_DERIVACIONES = MODELOS_DIR / "entregable"
MODELO_DERIVACION_II = MODELOS_DIR / "derivacion_ii"

#: Orden canonico de las 12 derivaciones (el de la cabecera de los CSV crudos).
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]

SAMPLING_RATE_HZ = 500
RECORD_SECONDS = 10
N_SAMPLES = SAMPLING_RATE_HZ * RECORD_SECONDS   # 5000
N_LEADS = 12


# --------------------------------------------------------------------------
# Definicion de la tarea
# --------------------------------------------------------------------------

#: Cada tarea mapea etiquetas de la columna `Rhythm` a clase 0 / clase 1.
#: `None` en `negative` significa "todo lo que no sea positivo".
TASKS: dict[str, dict] = {
    # Tarea actual del trabajo: dado que hay arritmia auricular, distinguir
    # flutter (AF) de fibrilacion (AFIB).  445 vs 1780 registros.
    "af_vs_afib": {
        "positive": ["AFIB"],
        "negative": ["AF"],
        "class_names": ["AF (flutter)", "AFIB (fibrilacion)"],
    },
    # Deteccion binaria de FA sobre la cohorte completa: 1780 vs 8866.
    # Es el encuadre que corresponde literalmente al titulo del trabajo.
    "afib_vs_rest": {
        "positive": ["AFIB"],
        "negative": None,
        "class_names": ["No AFIB", "AFIB"],
    },
    # Deteccion de arritmia auricular (primera etapa de un esquema jerarquico).
    "atrial_vs_rest": {
        "positive": ["AF", "AFIB"],
        "negative": None,
        "class_names": ["No auricular", "AF o AFIB"],
    },
}


# --------------------------------------------------------------------------
# Configuracion de experimento
# --------------------------------------------------------------------------

@dataclass
class Config:
    # --- Datos -------------------------------------------------------------
    task: str = "af_vs_afib"
    #: "denoised" usa ECGDataDenoised (ya filtrado). "raw" aplica nuestro
    #: propio filtrado pasa-banda sobre ECGData.
    signal_source: Literal["denoised", "raw"] = "denoised"
    #: Remuestreo. 250 Hz reduce a la mitad memoria y tiempo de entrenamiento
    #: y es habitual en la literatura de FA; 500 Hz conserva la señal original.
    target_fs: int = 500
    #: Derivaciones que ve el modelo. Vacio = las 12.
    #:
    #: ("II",) entrena un modelo de una sola derivacion sobre la tira de ritmo.
    #: Es lo que corresponde cuando la entrada va a venir de un ECG impreso: el
    #: formato 3x4 solo da 2,5 s de cada derivacion y unicamente la tira de
    #: ritmo tiene los 10 s continuos que el modelo necesita. Un modelo de 12
    #: derivaciones alimentado desde papel recibe once canales repetidos, y ese
    #: recorte por si solo cambia la clase predicha en 3 de cada 8 registros.
    leads: tuple[str, ...] = ()

    #: Normalizacion por registro y derivacion. Se calcula dentro de cada
    #: registro, de modo que no hay estadisticos compartidos entre particiones
    #: y por tanto no hay fuga de informacion.
    normalization: Literal["zscore", "robust", "none"] = "zscore"

    # --- Particion ---------------------------------------------------------
    #: Tres vias. El test NO se toca durante el entrenamiento ni para early
    #: stopping: eso es lo que hacia el script original y sesgaba las metricas.
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42

    # --- Modelo ------------------------------------------------------------
    model: Literal["baseline_cnn", "se_resnet1d"] = "se_resnet1d"
    dropout: float = 0.3
    #: Solo para se_resnet1d.
    resnet_channels: tuple[int, ...] = (64, 128, 192, 256)
    resnet_blocks_per_stage: int = 2
    #: Solo para baseline_cnn. (2, 4, 1) reproduce la variante dilatada
    #: propuesta en la revision del asesor.
    baseline_dilation: tuple[int, int, int] = (1, 1, 1)

    # --- Rama de variabilidad del RR (modelo multimodal) -------------------
    #: Añade una rama densa con features de HRV junto a la rama convolucional.
    #: La irregularidad del RR es el criterio clinico que separa fibrilacion de
    #: flutter, y entregarla ya medida evita que la red tenga que aprender a
    #: localizar los QRS con solo 1.557 registros de entrenamiento.
    use_hrv: bool = False
    hrv_hidden: int = 32

    # --- Entrenamiento -----------------------------------------------------
    epochs: int = 60
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    #: Estrategia frente al desbalance. "pos_weight" pondera la funcion de
    #: perdida; "oversample" replica la clase minoritaria en el muestreo.
    #: No se combinan las dos, para no corregir el desbalance por duplicado.
    balance: Literal["pos_weight", "oversample", "none"] = "pos_weight"
    #: Aumento de datos en linea, unicamente sobre entrenamiento y con fin de
    #: regularizacion (no de balanceo).
    augment: bool = True
    label_smoothing: float = 0.0
    #: Metrica vigilada para quedarse con el mejor checkpoint. AUPRC es mas
    #: informativa que accuracy cuando las clases estan desbalanceadas.
    monitor: Literal["auprc", "auroc", "loss"] = "auprc"
    early_stopping_patience: int = 12
    num_workers: int = 0        # MPS + fork da problemas; 0 es lo estable en macOS

    # --- Umbral de decision ------------------------------------------------
    #: Como se elige el umbral, SIEMPRE sobre validacion y nunca sobre test.
    threshold_rule: Literal["youden", "f1", "target_sensitivity", "fixed"] = "youden"
    target_sensitivity: float = 0.95
    fixed_threshold: float = 0.5

    # --- Salida ------------------------------------------------------------
    run_name: str = "run"

    # --- Derivados ---------------------------------------------------------
    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"task desconocida: {self.task!r}. Opciones: {list(TASKS)}")
        if SAMPLING_RATE_HZ % self.target_fs != 0:
            raise ValueError(
                f"target_fs={self.target_fs} debe dividir a {SAMPLING_RATE_HZ}"
            )

    @property
    def n_samples(self) -> int:
        return N_SAMPLES * self.target_fs // SAMPLING_RATE_HZ

    @property
    def lead_indices(self) -> list[int]:
        if not self.leads:
            return list(range(N_LEADS))
        return [LEAD_NAMES.index(l) for l in self.leads]

    @property
    def n_leads(self) -> int:
        return len(self.lead_indices)

    @property
    def lead_tag(self) -> str:
        """Sufijo que identifica la seleccion de derivaciones en cache y artefactos."""
        return "" if not self.leads else "_" + "".join(self.leads)

    @property
    def class_names(self) -> list[str]:
        return TASKS[self.task]["class_names"]

    @property
    def cache_path(self) -> Path:
        """Un cache por (tarea, fuente de señal). El remuestreo se hace al vuelo."""
        return CACHE_DIR / f"{self.task}__{self.signal_source}"

    @property
    def run_dir(self) -> Path:
        tag = ("_hrv" if self.use_hrv else "") + self.lead_tag
        return ARTIFACTS_DIR / f"{self.task}__{self.model}{tag}__{self.run_name}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["resnet_channels"] = list(self.resnet_channels)
        d["baseline_dilation"] = list(self.baseline_dilation)
        d["leads"] = list(self.leads)
        return d
