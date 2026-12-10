"""Lectura de ECG en formato DICOM (IOD de forma de onda).

Un ECG en DICOM no es una imagen: va en `WaveformSequence`, con las muestras
crudas en `WaveformData` y, por canal, la informacion necesaria para
convertirlas a microvoltios (sensibilidad, factor de correccion, unidades y
linea base). Leer los enteros crudos sin aplicar esa conversion da valores en
una escala arbitraria del equipo, y el modelo -entrenado en microvoltios-
recibiria una distribucion que no reconoce.

Cuatro diferencias reales frente a los CSV de Chapman-Shaoxing obligan a
normalizar el registro antes de clasificarlo:

1. **Unidades.** Cada canal declara las suyas; lo habitual es microvoltios o
   milivoltios, y hay que convertir a la escala del entrenamiento.
2. **Frecuencia de muestreo.** DICOM admite cualquiera; 250, 500 y 1000 Hz son
   las comunes. Se remuestrea a 500 Hz.
3. **Duracion.** No siempre son 10 s.
4. **Derivaciones ausentes.** Muchos equipos guardan solo las 8 independientes
   (I, II, V1-V6) porque las otras cuatro son combinaciones lineales exactas de
   I y II. Hay que reconstruirlas.

Sobre datos personales: un archivo DICOM lleva nombre del paciente, documento,
fecha de nacimiento y numero de historia. Este modulo separa de forma explicita
los metadatos tecnicos de los identificativos, y `read_ecg_dicom` devuelve solo
los primeros. Ver `patient_identifiers()` si en algun flujo hicieran falta.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import (
    AmbulatoryECGWaveformStorage,
    General32bitECGWaveformStorage,
    GeneralECGWaveformStorage,
    TwelveLeadECGWaveformStorage,
)
from scipy import signal as sps

from .config import LEAD_NAMES, N_LEADS, N_SAMPLES, SAMPLING_RATE_HZ

ECG_SOP_CLASSES = {
    TwelveLeadECGWaveformStorage: "ECG de 12 derivaciones",
    GeneralECGWaveformStorage: "ECG general",
    AmbulatoryECGWaveformStorage: "ECG ambulatorio (Holter)",
    General32bitECGWaveformStorage: "ECG general de 32 bits",
}

#: Sinonimos de nombre de derivacion que aparecen en `ChannelSource`.
#: Los equipos usan indistintamente la nomenclatura MDC (`MDC_ECG_LEAD_I`), la
#: de SCP-ECG (`Lead I`) o simplemente `I`, y el juego de mayusculas varia.
_ALIAS: dict[str, str] = {}
for _lead in LEAD_NAMES:
    for _forma in (_lead, f"lead {_lead}", f"MDC_ECG_LEAD_{_lead}",
                   f"ECG_LEAD_{_lead}", f"-{_lead}"):
        _ALIAS[_forma.lower().replace(" ", "").replace("-", "").replace("_", "")] = _lead

#: Factores de conversion a microvoltios.
_A_MICROVOLTIOS = {
    "uv": 1.0, "microvolt": 1.0, "microvolts": 1.0, "uV".lower(): 1.0,
    "mv": 1000.0, "millivolt": 1000.0, "millivolts": 1000.0,
    "v": 1e6, "volt": 1e6, "volts": 1e6,
}


@dataclass
class DicomECG:
    """ECG normalizado a (12, 5000) en microvoltios a 500 Hz, mas trazabilidad."""
    signal: np.ndarray
    fs_original: float
    duracion_original_s: float
    n_canales_archivo: int
    derivaciones_presentes: list[str] = field(default_factory=list)
    derivaciones_derivadas: list[str] = field(default_factory=list)
    derivaciones_ausentes: list[str] = field(default_factory=list)
    unidades: str = ""
    sop_class: str = ""
    equipo: str = ""
    avisos: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------

def _nombre_canal(canal) -> str | None:
    """Extrae el nombre de derivacion de un elemento de ChannelDefinitionSequence."""
    textos: list[str] = []
    fuente = getattr(canal, "ChannelSourceSequence", None)
    if fuente:
        for item in fuente:
            for attr in ("CodeMeaning", "CodeValue"):
                v = getattr(item, attr, None)
                if v:
                    textos.append(str(v))
    for attr in ("ChannelLabel", "ChannelSourceModifiersSequence"):
        v = getattr(canal, attr, None)
        if isinstance(v, str):
            textos.append(v)

    for t in textos:
        clave = t.lower().replace(" ", "").replace("-", "").replace("_", "")
        if clave in _ALIAS:
            return _ALIAS[clave]
        # Sufijo: "MDC_ECG_LEAD_AVR" -> "AVR"
        for lead in LEAD_NAMES:
            if clave.endswith(lead.lower()):
                return lead
    return None


def _factor_a_microvoltios(canal) -> tuple[float, str]:
    """Sensibilidad del canal convertida a microvoltios por unidad cruda."""
    sens = float(getattr(canal, "ChannelSensitivity", 1.0) or 1.0)
    corr = float(getattr(canal, "ChannelSensitivityCorrectionFactor", 1.0) or 1.0)

    unidades = ""
    seq = getattr(canal, "ChannelSensitivityUnitsSequence", None)
    if seq:
        unidades = str(getattr(seq[0], "CodeValue", "") or
                       getattr(seq[0], "CodeMeaning", "") or "")

    clave = unidades.strip().lower()
    factor = _A_MICROVOLTIOS.get(clave)
    if factor is None:
        # Sin unidades declaradas se asume microvoltios, que es lo que usan los
        # electrocardiografos de 12 derivaciones; queda registrado como aviso.
        factor = 1.0
        unidades = unidades or "no declaradas"

    return sens * corr * factor, unidades


def _derivar_faltantes(leads: dict[str, np.ndarray]) -> tuple[dict, list[str], list[str]]:
    """Reconstruye las derivaciones aumentadas a partir de I y II.

    Las seis derivaciones de miembros son redundantes: solo dos son
    independientes. Muchos equipos guardan por eso solo I, II y las
    precordiales. Las relaciones son exactas, no aproximadas:

        III  = II - I
        aVR  = -(I + II) / 2
        aVL  = I - II / 2
        aVF  = II - I / 2
    """
    derivadas: list[str] = []

    if "I" in leads and "II" in leads:
        I, II = leads["I"], leads["II"]
        for nombre, calculo in (("III", lambda: II - I),
                                ("aVR", lambda: -(I + II) / 2.0),
                                ("aVL", lambda: I - II / 2.0),
                                ("aVF", lambda: II - I / 2.0)):
            if nombre not in leads:
                leads[nombre] = calculo().astype(np.float32)
                derivadas.append(nombre)

    ausentes = [l for l in LEAD_NAMES if l not in leads]
    return leads, derivadas, ausentes


# --------------------------------------------------------------------------

def read_ecg_dicom(path: str | Path | bytes, indice_waveform: int = 0) -> DicomECG:
    """Lee un DICOM de ECG y lo normaliza a (12, 5000) microvoltios a 500 Hz."""
    if isinstance(path, bytes):
        import io
        ds = pydicom.dcmread(io.BytesIO(path), force=True)
    else:
        ds = pydicom.dcmread(str(path), force=True)

    avisos: list[str] = []

    sop = str(getattr(ds, "SOPClassUID", "") or "")
    if sop and sop not in ECG_SOP_CLASSES:
        modalidad = str(getattr(ds, "Modality", "") or "")
        if modalidad.upper() != "ECG":
            raise ValueError(
                f"El archivo no es un ECG en DICOM (SOP Class: {sop or 'ausente'}, "
                f"modalidad: {modalidad or 'ausente'}). Se esperaba una forma de "
                f"onda de ECG, no una imagen."
            )
        avisos.append(f"SOP Class no estandar para ECG ({sop}); se intenta leer igual.")

    if not hasattr(ds, "WaveformSequence") or len(ds.WaveformSequence) == 0:
        raise ValueError(
            "El DICOM no contiene WaveformSequence. Si es un ECG escaneado o "
            "un informe en imagen, no hay señal que analizar: hace falta el "
            "archivo de forma de onda original."
        )

    if len(ds.WaveformSequence) > 1:
        avisos.append(f"El archivo contiene {len(ds.WaveformSequence)} formas de onda; "
                      f"se analiza la numero {indice_waveform + 1}.")

    wf = ds.WaveformSequence[indice_waveform]
    fs = float(getattr(wf, "SamplingFrequency", SAMPLING_RATE_HZ))
    n_canales = int(getattr(wf, "NumberOfWaveformChannels", 0))

    # `waveform_array` aplica ya la linea base y la sensibilidad declaradas.
    datos = ds.waveform_array(indice_waveform).astype(np.float32)   # (muestras, canales)
    if datos.ndim == 1:
        datos = datos[:, None]

    n_muestras = datos.shape[0]
    duracion = n_muestras / fs if fs else 0.0

    # --- Canal a canal: nombre y escala -----------------------------------
    definiciones = list(getattr(wf, "ChannelDefinitionSequence", []))
    leads: dict[str, np.ndarray] = {}
    unidades_vistas: set[str] = set()
    sin_nombre = 0

    for k in range(datos.shape[1]):
        canal = definiciones[k] if k < len(definiciones) else None
        nombre = _nombre_canal(canal) if canal is not None else None

        if nombre is None:
            sin_nombre += 1
            # Si no hay etiquetas pero el numero de canales coincide con 12, se
            # asume el orden canonico: es lo que hacen los equipos que omiten
            # ChannelSourceSequence.
            if datos.shape[1] == N_LEADS:
                nombre = LEAD_NAMES[k]
            else:
                continue

        x = datos[:, k].astype(np.float32)

        if canal is not None:
            factor, unidades = _factor_a_microvoltios(canal)
            unidades_vistas.add(unidades)
            # waveform_array ya aplico ChannelSensitivity; aqui solo queda
            # llevar el resultado a microvoltios si venia en otra unidad.
            clave = unidades.strip().lower()
            if clave in _A_MICROVOLTIOS and _A_MICROVOLTIOS[clave] != 1.0:
                x = x * _A_MICROVOLTIOS[clave]

        leads[nombre] = x

    if sin_nombre and datos.shape[1] == N_LEADS:
        avisos.append(f"{sin_nombre} canales sin etiqueta de derivacion; se asumio el "
                      f"orden estandar ({', '.join(LEAD_NAMES)}).")

    presentes = sorted(leads.keys(), key=lambda l: LEAD_NAMES.index(l))
    if not presentes:
        raise ValueError("No se pudo identificar ninguna derivacion de ECG en el archivo.")

    # --- Derivaciones ausentes --------------------------------------------
    leads, derivadas, ausentes = _derivar_faltantes(leads)
    if derivadas:
        avisos.append(f"Derivaciones reconstruidas a partir de I y II: "
                      f"{', '.join(derivadas)}.")
    if ausentes:
        avisos.append(f"Faltan {len(ausentes)} derivaciones y no se pueden derivar "
                      f"({', '.join(ausentes)}); se rellenan con ceros. La "
                      f"clasificacion es menos fiable.")
        for l in ausentes:
            leads[l] = np.zeros(n_muestras, dtype=np.float32)

    x = np.stack([leads[l] for l in LEAD_NAMES], axis=0)     # (12, n_muestras)

    # --- Frecuencia de muestreo -------------------------------------------
    if abs(fs - SAMPLING_RATE_HZ) > 1e-6:
        n_destino = int(round(x.shape[1] * SAMPLING_RATE_HZ / fs))
        x = sps.resample(x, n_destino, axis=-1).astype(np.float32)
        avisos.append(f"Remuestreado de {fs:g} Hz a {SAMPLING_RATE_HZ} Hz.")

    # --- Duracion ----------------------------------------------------------
    if x.shape[1] > N_SAMPLES:
        # Se toma el tramo central: el principio de un registro suele traer el
        # artefacto de colocacion de electrodos.
        inicio = (x.shape[1] - N_SAMPLES) // 2
        x = x[:, inicio:inicio + N_SAMPLES]
        avisos.append(f"El registro dura {duracion:.1f} s; se analizan los 10 s centrales.")
    elif x.shape[1] < N_SAMPLES:
        avisos.append(f"El registro dura solo {duracion:.1f} s; se rellena hasta 10 s. "
                      f"El modelo fue entrenado con 10 s y el resultado es menos fiable.")
        x = np.pad(x, ((0, 0), (0, N_SAMPLES - x.shape[1])), mode="edge")

    if not np.isfinite(x).all():
        n_malos = int((~np.isfinite(x)).sum())
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        avisos.append(f"{n_malos} muestras no finitas sustituidas por cero.")

    fabricante = " ".join(str(getattr(ds, a, "") or "")
                          for a in ("Manufacturer", "ManufacturerModelName")).strip()

    return DicomECG(
        signal=np.ascontiguousarray(x),
        fs_original=fs,
        duracion_original_s=duracion,
        n_canales_archivo=n_canales or datos.shape[1],
        derivaciones_presentes=presentes,
        derivaciones_derivadas=derivadas,
        derivaciones_ausentes=ausentes,
        unidades=", ".join(sorted(u for u in unidades_vistas if u)) or "no declaradas",
        sop_class=ECG_SOP_CLASSES.get(sop, sop or "desconocida"),
        equipo=fabricante or "no declarado",
        avisos=avisos,
    )


def patient_identifiers(path: str | Path | bytes) -> dict:
    """Datos identificativos del DICOM. Funcion aparte y a proposito.

    No se llama desde la aplicacion web. Un DICOM clinico contiene nombre,
    documento, fecha de nacimiento y numero de historia; mostrarlos en una
    interfaz o escribirlos en un log convierte una herramienta de analisis de
    señal en un tratamiento de datos de salud, con las obligaciones legales que
    eso implica. Queda disponible para quien la necesite de forma consciente.
    """
    if isinstance(path, bytes):
        import io
        ds = pydicom.dcmread(io.BytesIO(path), force=True, stop_before_pixels=True)
    else:
        ds = pydicom.dcmread(str(path), force=True, stop_before_pixels=True)

    return {campo: str(getattr(ds, campo, "") or "")
            for campo in ("PatientName", "PatientID", "PatientBirthDate",
                          "PatientSex", "StudyDate", "StudyTime",
                          "AccessionNumber", "InstitutionName")}
