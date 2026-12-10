"""Carga del dataset Chapman-Shaoxing, construccion del cache y particiones.

El script original concatenaba todos los CSV en un unico DataFrame gigante y
despues hacia `reshape(n_pacientes, 5000, 12)`. Eso funciona solo si todos los
archivos tienen exactamente 5000 filas y si el orden de concatenacion coincide
con el de las etiquetas; cualquier archivo corto desplaza en silencio todos los
registros posteriores y las etiquetas dejan de corresponder a las señales.
Aqui cada registro se lee y se valida por separado, y el arreglo se llena por
indice.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .augment import augment_record
from .config import (
    DENOISED_ECG_DIR,
    DIAGNOSTICS_XLSX,
    LEAD_NAMES,
    N_LEADS,
    N_SAMPLES,
    RAW_ECG_DIR,
    TASKS,
    Config,
)
from .preprocess import bandpass, interpolate_nans, normalize, resample


# --------------------------------------------------------------------------
# Etiquetas
# --------------------------------------------------------------------------

def load_diagnostics() -> pd.DataFrame:
    """Lee Diagnostics.xlsx: una fila por registro, con ritmo y features clinicas."""
    df = pd.read_excel(DIAGNOSTICS_XLSX)
    df["FileName"] = df["FileName"].astype(str).str.strip()
    df["Rhythm"] = df["Rhythm"].astype(str).str.strip()
    return df


def select_records(cfg: Config) -> pd.DataFrame:
    """Filtra los registros de la tarea y asigna la etiqueta binaria.

    Devuelve columnas: FileName, Rhythm, label (0/1), mas las features clinicas
    del Diagnostics por si se quieren usar como covariables o para describir la
    cohorte en el documento.
    """
    spec = TASKS[cfg.task]
    df = load_diagnostics()

    pos_mask = df["Rhythm"].isin(spec["positive"])
    if spec["negative"] is None:
        neg_mask = ~pos_mask
    else:
        neg_mask = df["Rhythm"].isin(spec["negative"])

    sel = df[pos_mask | neg_mask].copy()
    sel["label"] = pos_mask[pos_mask | neg_mask].astype(int).to_numpy()
    return sel.reset_index(drop=True)


# --------------------------------------------------------------------------
# Lectura de señales
# --------------------------------------------------------------------------

def _ecg_dir(source: str) -> Path:
    return DENOISED_ECG_DIR if source == "denoised" else RAW_ECG_DIR


def read_ecg_csv(path: Path, source: str) -> np.ndarray:
    """Lee un ECG y devuelve (12, 5000) float32, derivaciones en orden canonico.

    Los CSV crudos traen cabecera con el nombre de la derivacion (y BOM UTF-8);
    los denoised no traen cabecera. Si el registro no tiene exactamente 5000
    muestras se recorta o se rellena con el ultimo valor, y se avisa.
    """
    if source == "raw":
        df = pd.read_csv(path, header=0, encoding="utf-8-sig")
        # Reordena por nombre si la cabecera es la esperada; si no, asume orden.
        if set(c.strip() for c in df.columns) == set(LEAD_NAMES):
            df.columns = [c.strip() for c in df.columns]
            df = df[LEAD_NAMES]
    else:
        df = pd.read_csv(path, header=None)

    x = df.to_numpy(dtype=np.float32).T          # (n_leads, n_samples)

    if x.shape[0] != N_LEADS:
        raise ValueError(f"{path.name}: {x.shape[0]} derivaciones, se esperaban {N_LEADS}")

    if x.shape[1] > N_SAMPLES:
        x = x[:, :N_SAMPLES]
    elif x.shape[1] < N_SAMPLES:
        pad = N_SAMPLES - x.shape[1]
        x = np.pad(x, ((0, 0), (0, pad)), mode="edge")

    return np.ascontiguousarray(x)


def repair_record(x: np.ndarray, name: str, source: str) -> tuple[np.ndarray, str]:
    """Repara derivaciones con NaN. Devuelve (señal, descripcion de lo hecho).

    18 de los 10.646 archivos de `ECGDataDenoised` traen derivaciones enteras
    en NaN -presumiblemente un fallo del filtrado que aplicaron los autores del
    dataset-, y 7 de ellos caen en la cohorte AF/AFIB, todos de clase AF. Con
    solo 445 registros de AF, descartarlos cuesta el 1,6 % de la clase
    minoritaria, asi que se recupera la derivacion desde el archivo crudo
    equivalente, que si esta intacto, filtrandola con el mismo pasa-banda.

    Sin este paso los NaN se propagan hasta la perdida y el entrenamiento
    entero devuelve NaN sin ningun mensaje que apunte a la causa.
    """
    bad_leads = np.where(np.isnan(x).any(axis=-1))[0]
    if len(bad_leads) == 0:
        return x, ""

    note = f"{name}: derivaciones con NaN {[LEAD_NAMES[i] for i in bad_leads]}"

    if source == "denoised":
        raw_path = RAW_ECG_DIR / f"{name}.csv"
        if raw_path.exists():
            try:
                raw = read_ecg_csv(raw_path, "raw")
                if not np.isnan(raw[bad_leads]).any():
                    x = x.copy()
                    x[bad_leads] = bandpass(raw[bad_leads])
                    return x, note + " -> recuperadas del crudo"
            except Exception as exc:                     # archivo crudo ilegible
                note += f" (crudo ilegible: {exc})"

    return interpolate_nans(x), note + " -> interpoladas"


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------

def build_cache(cfg: Config, force: bool = False) -> Path:
    """Convierte los CSV de la tarea en un unico .npy memoria-mapeable.

    Leer 2.225 CSV con pandas cuesta minutos; leer el .npy cuesta milisegundos.
    Se guarda a 500 Hz y sin normalizar: el remuestreo y la normalizacion son
    baratos y se hacen al vuelo, para poder cambiarlos sin reconstruir el cache.
    """
    out = cfg.cache_path
    signals_path = out / "signals.npy"
    meta_path = out / "meta.csv"

    if signals_path.exists() and meta_path.exists() and not force:
        print(f"[cache] ya existe en {out}  (usa force=True para reconstruir)")
        # El cache de señales es comun a todas las configuraciones, pero el de
        # HRV depende de que derivaciones vea el modelo. Si se reutiliza un
        # cache existente hay que asegurar igualmente el de HRV que toca, o el
        # entrenamiento se quedaria sin features.
        build_hrv_cache(out, lead_indices=cfg.lead_indices if cfg.leads else None,
                        sufijo=cfg.lead_tag)
        return out

    out.mkdir(parents=True, exist_ok=True)
    meta = select_records(cfg)
    ecg_dir = _ecg_dir(cfg.signal_source)

    n = len(meta)
    print(f"[cache] tarea={cfg.task}  fuente={cfg.signal_source}  registros={n}")
    print(f"[cache] distribucion:\n{meta['Rhythm'].value_counts().to_string()}")

    signals = np.lib.format.open_memmap(
        signals_path, mode="w+", dtype=np.float32, shape=(n, N_LEADS, N_SAMPLES)
    )

    missing: list[str] = []
    repaired: list[str] = []
    keep = np.ones(n, dtype=bool)

    for i, name in enumerate(meta["FileName"]):
        path = ecg_dir / f"{name}.csv"
        if not path.exists():
            missing.append(name)
            keep[i] = False
            continue
        x = read_ecg_csv(path, cfg.signal_source)
        # El filtrado del crudo se hace una sola vez, aqui, no en cada epoca.
        if cfg.signal_source == "raw":
            x = bandpass(x)

        x, note = repair_record(x, name, cfg.signal_source)
        if note:
            repaired.append(note)

        # Red de seguridad: ningun NaN o Inf debe entrar al cache. Que llegue
        # uno solo basta para que la perdida sea NaN durante todo el
        # entrenamiento, y el sintoma no apunta a la causa.
        if not np.isfinite(x).all():
            print(f"[cache] {name}: sigue con valores no finitos, se descarta")
            keep[i] = False
            continue

        signals[i] = x
        if (i + 1) % 250 == 0:
            print(f"[cache] {i + 1}/{n}")

    signals.flush()
    del signals

    if repaired:
        print(f"[cache] {len(repaired)} registros reparados:")
        for r in repaired:
            print(f"[cache]   {r}")

    if missing or not keep.all():
        if missing:
            print(f"[cache] AVISO: {len(missing)} registros sin archivo, se descartan. "
                  f"Ejemplos: {missing[:5]}")
        print(f"[cache] se conservan {int(keep.sum())} de {n} registros")
        # Reescribe compactando, para que indices de meta y signals coincidan.
        full = np.load(signals_path, mmap_mode="r")
        kept = np.ascontiguousarray(full[keep])
        del full
        np.save(signals_path, kept)
        meta = meta[keep].reset_index(drop=True)

    meta.to_csv(meta_path, index=False)

    build_hrv_cache(out, force=force,
                    lead_indices=cfg.lead_indices if cfg.leads else None,
                    sufijo=cfg.lead_tag)

    print(f"[cache] listo: {meta_path.parent}  ({len(meta)} registros)")
    return out


def build_hrv_cache(cache_dir: Path, force: bool = False,
                    lead_indices: list[int] | None = None,
                    sufijo: str = "") -> Path:
    """Calcula y guarda las features de variabilidad del RR de cada registro.

    Se precalculan sobre la señal sin aumentar, de forma deliberada. Si se
    calcularan al vuelo despues del aumento, `lead_dropout` podria anular
    justo la derivacion sobre la que se detectan los picos R y el vector de
    HRV saldria a ceros de forma intermitente. Ademas el RR es una propiedad
    del registro que ni el escalado de amplitud ni el desplazamiento temporal
    modifican, de modo que recalcularlo no aportaria variabilidad util.
    """
    hrv_path = cache_dir / f"hrv{sufijo}.npy"
    if hrv_path.exists() and not force:
        return hrv_path

    from .features import N_FEATURES, hrv_features

    signals = np.load(cache_dir / "signals.npy", mmap_mode="r")
    n = signals.shape[0]
    print(f"[cache] calculando features de HRV para {n} registros...")

    out = np.zeros((n, N_FEATURES), dtype=np.float32)
    for i in range(n):
        registro = np.asarray(signals[i], dtype=np.float64)
        # Con una seleccion de derivaciones, el RR debe medirse sobre las
        # mismas que vera el modelo en despliegue: si se entrena con la
        # tira de ritmo y el HRV se calcula sobre las doce, en produccion
        # llegarian features que el modelo nunca vio.
        if lead_indices is not None:
            registro = registro[lead_indices]
        out[i] = hrv_features(registro)
        if (i + 1) % 500 == 0:
            print(f"[cache] hrv {i + 1}/{n}")

    # Ningun NaN puede llegar al modelo: se propagaria a la perdida entera.
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    np.save(hrv_path, out)
    print(f"[cache] hrv.npy guardado {out.shape}")
    return hrv_path


# --------------------------------------------------------------------------
# Particiones
# --------------------------------------------------------------------------

def make_splits(cfg: Config) -> dict[str, np.ndarray]:
    """Particion estratificada en tres vias, determinista dada la semilla.

    Tres vias y no dos: el script original pasaba el test como
    `validation_data` y ademas lo usaba para el early stopping, es decir
    elegia el modelo mirando el mismo conjunto con el que despues reportaba
    las metricas. Aqui el test se abre una sola vez, al final.

    En Chapman-Shaoxing cada archivo corresponde a un paciente distinto, asi
    que estratificar por clase basta y no hace falta agrupar por sujeto.
    """
    meta = pd.read_csv(cfg.cache_path / "meta.csv")
    y = meta["label"].to_numpy()
    idx = np.arange(len(y))

    test_frac = cfg.test_fraction
    val_frac_of_rest = cfg.val_fraction / (1.0 - test_frac)

    train_val_idx, test_idx = train_test_split(
        idx, test_size=test_frac, stratify=y, random_state=cfg.seed
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_frac_of_rest,
        stratify=y[train_val_idx], random_state=cfg.seed
    )

    splits = {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}

    # Comprobacion explicita de que las particiones son disjuntas.
    assert len(set(splits["train"]) & set(splits["val"])) == 0
    assert len(set(splits["train"]) & set(splits["test"])) == 0
    assert len(set(splits["val"]) & set(splits["test"])) == 0

    for name, ids in splits.items():
        pos = int(y[ids].sum())
        print(f"[split] {name:5s} n={len(ids):5d}  positivos={pos:5d} ({pos / len(ids):.1%})")

    (cfg.cache_path / "splits.json").write_text(
        json.dumps({k: v.tolist() for k, v in splits.items()})
    )
    return splits


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

class ECGDataset(Dataset):
    """Sirve registros (12, n_samples) ya remuestreados y normalizados.

    El arreglo se abre en modo memoria-mapeada: 2.225 registros a 500 Hz son
    534 MB y el equipo tiene 8 GB, asi que no conviene cargarlo entero en RAM
    junto con el modelo.
    """

    def __init__(self, cfg: Config, indices: np.ndarray, *, train: bool):
        self.cfg = cfg
        self.indices = np.asarray(indices)
        self.train = train
        self.signals = np.load(cfg.cache_path / "signals.npy", mmap_mode="r")
        meta = pd.read_csv(cfg.cache_path / "meta.csv")
        self.labels = meta["label"].to_numpy().astype(np.float32)
        self.filenames = meta["FileName"].to_numpy()

        # Se cargan siempre: son 13 floats por registro y permiten que el
        # DataLoader entregue la misma tupla haya o no rama multimodal.
        hrv_path = cfg.cache_path / f"hrv{cfg.lead_tag}.npy"
        if hrv_path.exists():
            self.hrv = np.load(hrv_path).astype(np.float32)
        elif cfg.use_hrv:
            # Rellenar con ceros aqui seria un fallo silencioso de los caros:
            # el modelo entrenaria con las 13 features a cero, aprenderia a
            # ignorar la rama, y en despliegue -donde si se calculan- recibiria
            # una entrada que nunca vio. Se detecta en test solo si se compara
            # con la inferencia real, cosa que nadie hace por rutina.
            raise FileNotFoundError(
                f"Falta {hrv_path.name}, y el modelo usa la rama de HRV. "
                f"Reconstruye el cache con build_cache(cfg)."
            )
        else:
            from .features import N_FEATURES
            self.hrv = np.zeros((len(self.labels), N_FEATURES), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        x = np.array(self.signals[j], dtype=np.float32)     # copia, el memmap es read-only
        if self.cfg.leads:
            x = x[self.cfg.lead_indices]

        # El aumento actua sobre la señal en sus unidades originales, antes de
        # normalizar, para que el escalado aleatorio tenga sentido fisico.
        if self.train and self.cfg.augment:
            x = augment_record(x)

        x = resample(x, 500, self.cfg.target_fs)
        x = normalize(x, self.cfg.normalization)

        return (torch.from_numpy(x),
                torch.from_numpy(self.hrv[j]),
                torch.tensor(self.labels[j]))

    @property
    def y(self) -> np.ndarray:
        return self.labels[self.indices]

    @property
    def hrv_split(self) -> np.ndarray:
        """Features de HRV de esta particion, para calcular la estandarizacion."""
        return self.hrv[self.indices]


def make_dataloaders(cfg: Config, splits: dict[str, np.ndarray]) -> dict[str, DataLoader]:
    ds = {
        "train": ECGDataset(cfg, splits["train"], train=True),
        "val": ECGDataset(cfg, splits["val"], train=False),
        "test": ECGDataset(cfg, splits["test"], train=False),
    }

    if cfg.balance == "oversample":
        y = ds["train"].y
        # Peso inverso a la frecuencia: cada clase aporta, en esperanza, el
        # mismo numero de muestras por epoca.
        freq = np.bincount(y.astype(int), minlength=2)
        w = (1.0 / freq)[y.astype(int)]
        sampler = WeightedRandomSampler(
            torch.as_tensor(w, dtype=torch.double), num_samples=len(y), replacement=True
        )
        train_loader = DataLoader(ds["train"], batch_size=cfg.batch_size,
                                  sampler=sampler, num_workers=cfg.num_workers,
                                  drop_last=True)
    else:
        train_loader = DataLoader(ds["train"], batch_size=cfg.batch_size, shuffle=True,
                                  num_workers=cfg.num_workers, drop_last=True)

    return {
        "train": train_loader,
        "val": DataLoader(ds["val"], batch_size=cfg.batch_size,
                          shuffle=False, num_workers=cfg.num_workers),
        "test": DataLoader(ds["test"], batch_size=cfg.batch_size,
                           shuffle=False, num_workers=cfg.num_workers),
    }


def pos_weight_from(y: np.ndarray) -> float:
    """Peso de la clase positiva en BCEWithLogitsLoss: n_negativos / n_positivos."""
    pos = float(y.sum())
    neg = float(len(y) - pos)
    return neg / max(pos, 1.0)
