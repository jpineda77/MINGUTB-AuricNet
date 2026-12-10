"""Convierte un ECG en CSV a DICOM de forma de onda (12-Lead ECG Waveform Storage).

Existe por dos motivos. Uno, poder probar el lector DICOM sin depender de
archivos clinicos reales, que traen datos de paciente. Dos, permitir generar
casos limite -8 derivaciones, 250 Hz, duracion distinta de 10 s- y comprobar
que la aplicacion los maneja.

Los datos de paciente que escribe son ficticios y estan marcados como tales.

Uso:
    python tools/csv_a_dicom.py entrada.csv salida.dcm
    python tools/csv_a_dicom.py entrada.csv salida.dcm --leads I II V1 V2 V3 V4 V5 V6
    python tools/csv_a_dicom.py entrada.csv salida.dcm --fs 250 --segundos 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, TwelveLeadECGWaveformStorage, generate_uid
from scipy import signal as sps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from afdet.config import LEAD_NAMES, SAMPLING_RATE_HZ
from afdet.data import read_ecg_csv

#: Codigos MDC de cada derivacion, que es la nomenclatura que usan los
#: electrocardiografos reales en ChannelSourceSequence.
CODIGOS_MDC = {
    "I": ("2:1", "MDC_ECG_LEAD_I"), "II": ("2:2", "MDC_ECG_LEAD_II"),
    "III": ("2:61", "MDC_ECG_LEAD_III"), "aVR": ("2:62", "MDC_ECG_LEAD_AVR"),
    "aVL": ("2:63", "MDC_ECG_LEAD_AVL"), "aVF": ("2:64", "MDC_ECG_LEAD_AVF"),
    "V1": ("2:3", "MDC_ECG_LEAD_V1"), "V2": ("2:4", "MDC_ECG_LEAD_V2"),
    "V3": ("2:5", "MDC_ECG_LEAD_V3"), "V4": ("2:6", "MDC_ECG_LEAD_V4"),
    "V5": ("2:7", "MDC_ECG_LEAD_V5"), "V6": ("2:8", "MDC_ECG_LEAD_V6"),
}


def _definicion_canal(lead: str, sensibilidad: float) -> Dataset:
    canal = Dataset()

    fuente = Dataset()
    valor, significado = CODIGOS_MDC[lead]
    fuente.CodeValue = valor
    fuente.CodingSchemeDesignator = "MDC"
    fuente.CodeMeaning = significado
    canal.ChannelSourceSequence = [fuente]

    unidades = Dataset()
    unidades.CodeValue = "uV"
    unidades.CodingSchemeDesignator = "UCUM"
    unidades.CodeMeaning = "microvolt"
    canal.ChannelSensitivityUnitsSequence = [unidades]

    canal.ChannelSensitivity = f"{sensibilidad:.6f}"
    canal.ChannelSensitivityCorrectionFactor = "1"
    canal.ChannelBaseline = "0"
    canal.WaveformBitsStored = 16
    return canal


def csv_a_dicom(entrada: Path, salida: Path, *, leads: list[str] | None = None,
                fs: int = SAMPLING_RATE_HZ, segundos: float | None = None,
                fuente: str = "denoised") -> Path:
    x = read_ecg_csv(entrada, fuente)                    # (12, 5000) en microvoltios
    leads = leads or list(LEAD_NAMES)

    indices = [LEAD_NAMES.index(l) for l in leads]
    x = x[indices]

    if fs != SAMPLING_RATE_HZ:
        x = sps.resample(x, int(round(x.shape[1] * fs / SAMPLING_RATE_HZ)), axis=-1)
    if segundos is not None:
        x = x[:, :int(round(segundos * fs))]

    # Cuantizacion a entero de 16 bits con signo. La sensibilidad es el numero
    # de microvoltios que representa una unidad cruda: es lo que permite al
    # lector recuperar la escala fisica.
    pico = float(np.max(np.abs(x))) or 1.0
    sensibilidad = pico / 32000.0
    crudo = np.clip(np.round(x / sensibilidad), -32768, 32767).astype(np.int16)

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = TwelveLeadECGWaveformStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(salida), {}, file_meta=meta, preamble=b"\0" * 128)

    ds.SOPClassUID = TwelveLeadECGWaveformStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "ECG"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyID = "1"
    ds.SeriesNumber = 1
    ds.InstanceNumber = 1
    ds.Manufacturer = "Sintetico"
    ds.ManufacturerModelName = "csv_a_dicom (banco de pruebas)"

    # Datos de paciente ficticios y marcados como tales.
    ds.PatientName = "PRUEBA^SINTETICA"
    ds.PatientID = "PRUEBA-0000"
    ds.PatientBirthDate = ""
    ds.PatientSex = ""
    ds.StudyDate = "20240101"
    ds.StudyTime = "120000"

    wf = Dataset()
    wf.WaveformOriginality = "ORIGINAL"
    wf.NumberOfWaveformChannels = len(leads)
    wf.NumberOfWaveformSamples = crudo.shape[1]
    wf.SamplingFrequency = str(float(fs))
    wf.WaveformBitsAllocated = 16
    wf.WaveformSampleInterpretation = "SS"          # entero de 16 bits con signo
    wf.ChannelDefinitionSequence = [_definicion_canal(l, sensibilidad) for l in leads]
    # DICOM guarda las muestras intercaladas por canal: m0c0, m0c1, ... m1c0...
    wf.WaveformData = crudo.T.astype("<i2").tobytes()

    ds.WaveformSequence = [wf]

    salida.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(salida), enforce_file_format=True)
    return salida


def main() -> None:
    p = argparse.ArgumentParser(description="CSV de ECG -> DICOM de forma de onda.")
    p.add_argument("entrada", type=Path)
    p.add_argument("salida", type=Path)
    p.add_argument("--leads", nargs="+", default=None,
                   help="Derivaciones a incluir. Por defecto las 12.")
    p.add_argument("--fs", type=int, default=SAMPLING_RATE_HZ)
    p.add_argument("--segundos", type=float, default=None)
    p.add_argument("--fuente", default="denoised", choices=["denoised", "raw"])
    a = p.parse_args()

    ruta = csv_a_dicom(a.entrada, a.salida, leads=a.leads, fs=a.fs,
                       segundos=a.segundos, fuente=a.fuente)
    ds = pydicom.dcmread(str(ruta))
    wf = ds.WaveformSequence[0]
    print(f"Escrito {ruta}")
    print(f"  canales:    {wf.NumberOfWaveformChannels}")
    print(f"  muestras:   {wf.NumberOfWaveformSamples}")
    print(f"  frecuencia: {wf.SamplingFrequency} Hz")


if __name__ == "__main__":
    main()
