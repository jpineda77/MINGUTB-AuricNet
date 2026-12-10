"""Deteccion de picos R y features de variabilidad del intervalo RR.

Aporta la idea central de la revision del asesor: la irregularidad del RR es el
criterio clinico que separa fibrilacion de flutter. En la fibrilacion la
conduccion auriculoventricular es caotica y el RR resulta *irregularmente
irregular*; en el flutter la conduccion suele ser fija (2:1, 3:1) y el RR sale
regular, o regularmente irregular cuando la conduccion es variable.

Una CNN puede en principio inferir eso de la señal cruda, pero tiene que
aprender a la vez a localizar los QRS y a medir sus distancias, con 1.557
registros de entrenamiento. Calcular el RR explicitamente le entrega el rasgo
ya medido y deja a la red la morfologia (ondas f frente a ondas F en dientes
de sierra), que es lo que sabe hacer bien.

El detector se valida contra `Resultados_QRS.csv`, que trae el conteo de QRS
por registro obtenido en el trabajo previo, en `validate_detector()`.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from .config import SAMPLING_RATE_HZ

#: Nombres en el mismo orden que devuelve `hrv_features`.
FEATURE_NAMES = [
    "n_latidos", "frecuencia_cardiaca", "rr_medio", "sdnn", "rmssd",
    "pnn50", "cv_rr", "entropia_shannon_rr", "entropia_muestral",
    "poincare_sd1", "poincare_sd2", "poincare_ratio", "indice_irregularidad",
]
N_FEATURES = len(FEATURE_NAMES)


# --------------------------------------------------------------------------
# Deteccion de picos R
# --------------------------------------------------------------------------

def detect_r_peaks(x: np.ndarray, fs: int = SAMPLING_RATE_HZ,
                   lead: int | None = None) -> np.ndarray:
    """Devuelve los indices de los picos R en un registro (n_leads, n_samples).

    Sigue el esquema clasico de Pan-Tompkins: aislar la banda del QRS, derivar,
    elevar al cuadrado e integrar en ventana movil. El resultado es una señal
    donde cada complejo QRS es un unico lobulo ancho y positivo, mucho mas
    facil de umbralizar que el ECG, donde una onda T alta o una onda R
    invertida confunden a un detector directo.

    El umbral es **adaptativo**, proporcional a la amplitud del propio
    registro. Fijar un valor absoluto no funciona aqui: las señales estan en
    microvoltios, con un rango pico-a-pico mediano de unos 1.025 uV en la
    derivacion II, asi que una `prominence` de 0,5 no descarta nada y el
    detector cuenta ruido. Medido contra `Resultados_QRS.csv`, ese ajuste da un
    error medio de 6,4 latidos por registro frente a los ~1,3 de este.
    """
    if lead is None:
        # Se elige la derivacion con mayor energia en la banda del QRS en vez
        # de fijar la II: si viene con artefacto o electrodo suelto, fijarla
        # arrastra el error a todas las features del registro.
        band = _qrs_band(x, fs)
        lead = int(np.argmax(np.percentile(np.abs(band), 98, axis=-1)))
        s = band[lead]
    else:
        s = _qrs_band(x[lead:lead + 1], fs)[0]

    # Derivada, cuadrado e integracion en ventana de 120 ms (~ancho del QRS).
    d = np.diff(s, prepend=s[0])
    e = d ** 2
    win = max(int(0.12 * fs), 1)
    integrated = np.convolve(e, np.ones(win) / win, mode="same")

    # Umbral robusto: percentil alto de la propia envolvente. La mediana no
    # sirve porque la señal integrada es casi cero entre latidos.
    height = 0.35 * np.percentile(integrated, 98)
    # 250 ms es el periodo refractario fisiologico: por debajo no puede haber
    # dos despolarizaciones ventriculares distintas, de modo que cualquier par
    # mas junto es una doble deteccion del mismo QRS.
    peaks, _ = sps.find_peaks(integrated, height=height, distance=int(0.25 * fs))

    # La integracion desplaza el maximo; se reubica cada pico sobre el maximo
    # local del valor absoluto de la señal filtrada.
    refined = []
    half = int(0.05 * fs)
    for p in peaks:
        lo, hi = max(p - half, 0), min(p + half, len(s))
        refined.append(lo + int(np.argmax(np.abs(s[lo:hi]))))
    return np.unique(np.asarray(refined, dtype=int))


def _qrs_band(x: np.ndarray, fs: int) -> np.ndarray:
    """Pasa-banda 5-15 Hz, donde se concentra la energia del complejo QRS."""
    nyq = fs / 2.0
    b, a = sps.butter(3, [5.0 / nyq, 15.0 / nyq], btype="band")
    return sps.filtfilt(b, a, x, axis=-1)


# --------------------------------------------------------------------------
# Features de variabilidad
# --------------------------------------------------------------------------

def sample_entropy(series: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """Entropia muestral de la serie RR: cuan impredecible es.

    Mide la probabilidad de que dos segmentos parecidos de longitud m sigan
    pareciendose al extenderlos a m+1. Valores altos indican una serie sin
    estructura repetible, que es el comportamiento del RR en fibrilacion; el
    flutter con conduccion fija da valores bajos.
    """
    n = len(series)
    if n < m + 2:
        return 0.0
    r = r_factor * np.std(series)
    if r == 0:
        return 0.0

    def _count(length: int) -> int:
        templates = np.array([series[i:i + length] for i in range(n - length + 1)])
        total = 0
        for i in range(len(templates)):
            d = np.max(np.abs(templates - templates[i]), axis=1)
            total += int(np.sum(d <= r)) - 1        # descuenta la coincidencia consigo mismo
        return total

    a, b = _count(m + 1), _count(m)
    if a == 0 or b == 0:
        return 0.0
    return float(-np.log(a / b))


def shannon_entropy_rr(rr: np.ndarray, n_bins: int = 8) -> float:
    """Entropia de Shannon del histograma de intervalos RR, normalizada a [0, 1].

    Es una de las medidas mas usadas para detectar fibrilacion: un ritmo regular
    concentra todos los RR en un bin (entropia ~0) y uno caotico los reparte
    (entropia ~1).
    """
    if len(rr) < 2:
        return 0.0
    hist, _ = np.histogram(rr, bins=n_bins)
    p = hist[hist > 0] / hist.sum()
    return float(-np.sum(p * np.log(p)) / np.log(n_bins))


def hrv_features(x: np.ndarray, fs: int = SAMPLING_RATE_HZ) -> np.ndarray:
    """Vector de features de un registro (n_leads, n_samples).

    Con menos de 3 latidos no hay serie RR de la que hablar y se devuelven
    ceros; el modelo lo ve como "sin informacion de ritmo" y se apoya en la
    rama convolucional.
    """
    peaks = detect_r_peaks(x, fs)
    n_beats = len(peaks)

    if n_beats < 3:
        out = np.zeros(N_FEATURES, dtype=np.float32)
        out[0] = n_beats
        return out

    rr = np.diff(peaks) * (1000.0 / fs)          # milisegundos
    drr = np.diff(rr)

    mean_rr = float(np.mean(rr))
    sdnn = float(np.std(rr))
    rmssd = float(np.sqrt(np.mean(drr ** 2))) if len(drr) else 0.0
    pnn50 = float(np.mean(np.abs(drr) > 50.0)) if len(drr) else 0.0
    cv_rr = sdnn / mean_rr if mean_rr else 0.0

    # Poincare: dispersion a corto plazo (SD1, latido a latido) y a largo
    # plazo (SD2). En fibrilacion la nube es difusa y SD1/SD2 se acerca a 1;
    # en ritmos regulares queda alargada y el cociente baja.
    sd1 = float(np.sqrt(0.5) * np.std(drr)) if len(drr) else 0.0
    sd2 = float(np.sqrt(max(2 * sdnn ** 2 - 0.5 * np.var(drr), 0.0))) if len(drr) else 0.0

    return np.array([
        n_beats,
        60000.0 / mean_rr if mean_rr else 0.0,     # frecuencia cardiaca (lpm)
        mean_rr,
        sdnn,
        rmssd,
        pnn50,
        cv_rr,
        shannon_entropy_rr(rr),
        sample_entropy(rr),
        sd1,
        sd2,
        sd1 / sd2 if sd2 else 0.0,
        float(np.median(np.abs(drr)) / mean_rr) if len(drr) and mean_rr else 0.0,
    ], dtype=np.float32)


# --------------------------------------------------------------------------
# Fiabilidad de las features segun el origen del registro
# --------------------------------------------------------------------------

#: Condiciones del entrenamiento. Cualquier desviacion degrada las medidas de
#: RR mas de lo que sugiere el aspecto del trazado.
FS_ENTRENAMIENTO = SAMPLING_RATE_HZ
DURACION_ENTRENAMIENTO_S = 10.0


def hrv_reliability(fs_origen: float, duracion_s: float,
                    n_latidos: int | None = None) -> dict:
    """Evalua si las features de RR de un registro son comparables con las del entrenamiento.

    No basta con avisar de que "el resultado es menos fiable": lo que se degrada
    no es la clasificacion por igual, sino especificamente la rama de
    variabilidad del RR, y por dos motivos independientes.

    **Frecuencia de muestreo.** La posicion de un pico R solo puede conocerse
    con la resolucion del muestreo, de modo que cada intervalo RR queda
    cuantizado a 1000/fs ms: 2 ms a 500 Hz, 4 ms a 250 Hz. RMSSD y el SD1 de
    Poincare se construyen sobre *diferencias* entre intervalos consecutivos, y
    cada diferencia acumula el error de dos picos. Medido sobre un registro de
    la cohorte, pasar de 500 a 250 Hz movio el cociente SD1/SD2 de 1,264 a
    0,820: ese cociente es el que distingue una nube de Poincare difusa
    (fibrilacion, proxima a 1) de una alargada (ritmo regular), asi que el
    registro cruza de un lado al otro del criterio sin que la señal haya
    cambiado.

    **Duracion.** Con menos segundos hay menos intervalos RR, y la
    incertidumbre de una desviacion tipica estimada sobre n intervalos escala
    como 1/raiz(2n). Un registro de 10 s da unos 15-20 latidos; a 5 s la
    dispersion estimada deja de ser informativa.
    """
    motivos: list[str] = []
    nivel = "alta"

    if fs_origen < FS_ENTRENAMIENTO:
        resolucion = 1000.0 / fs_origen
        motivos.append(
            f"El registro se adquirio a {fs_origen:g} Hz y el modelo se entreno a "
            f"{FS_ENTRENAMIENTO} Hz: los intervalos RR quedan cuantizados a "
            f"{resolucion:.1f} ms en vez de {1000.0 / FS_ENTRENAMIENTO:.1f} ms. "
            f"RMSSD, pNN50 y los indices de Poincare no son comparables con los "
            f"valores de referencia."
        )
        nivel = "baja" if fs_origen < 250 else "reducida"

    if duracion_s < DURACION_ENTRENAMIENTO_S - 0.5:
        motivos.append(
            f"El registro dura {duracion_s:.1f} s en vez de "
            f"{DURACION_ENTRENAMIENTO_S:g} s: hay menos intervalos RR y las medidas "
            f"de dispersion (SDNN, SD1, SD2) se estiman con mas error."
        )
        nivel = "baja" if duracion_s < 5.0 else ("reducida" if nivel == "alta" else nivel)

    if n_latidos is not None and n_latidos < 5:
        motivos.append(
            f"Solo se detectaron {n_latidos} latidos. Con menos de 5 la serie RR "
            f"no sostiene ninguna medida de variabilidad."
        )
        nivel = "baja"

    return {
        "nivel": nivel,
        "fiable": nivel == "alta",
        "motivos": motivos,
        "fs_origen": float(fs_origen),
        "duracion_s": float(duracion_s),
    }


# --------------------------------------------------------------------------
# Validacion del detector
# --------------------------------------------------------------------------

def validate_detector(signals: np.ndarray, filenames, reference_csv,
                      fs: int = SAMPLING_RATE_HZ, limit: int | None = None) -> dict:
    """Compara el conteo de latidos del detector con la referencia de QRS.

    Un extractor de features que nadie ha validado es una fuente silenciosa de
    ruido: si el detector se equivoca, SDNN y RMSSD miden el error del detector
    y no el ritmo del paciente, y la rama multimodal empeora el modelo en vez
    de mejorarlo.
    """
    import pandas as pd

    ref = pd.read_csv(reference_csv)
    ref["stem"] = ref["archivo"].str.replace(".csv", "", regex=False)
    lookup = dict(zip(ref["stem"], ref["num_QRS"]))

    errors, detected, expected = [], [], []
    n = len(filenames) if limit is None else min(limit, len(filenames))
    for i in range(n):
        name = str(filenames[i])
        if name not in lookup:
            continue
        k = len(detect_r_peaks(np.asarray(signals[i], dtype=np.float64), fs))
        errors.append(abs(k - lookup[name]))
        detected.append(k)
        expected.append(lookup[name])

    errors = np.asarray(errors)
    return {
        "n_evaluados": int(len(errors)),
        "error_absoluto_medio": float(np.mean(errors)),
        "error_mediano": float(np.median(errors)),
        "dentro_de_1_latido": float(np.mean(errors <= 1)),
        "dentro_de_2_latidos": float(np.mean(errors <= 2)),
        "correlacion": float(np.corrcoef(detected, expected)[0, 1]),
    }
