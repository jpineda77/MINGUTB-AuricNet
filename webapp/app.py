"""Servidor web de la herramienta de apoyo.

Expone el modelo entrenado a traves de una pagina donde se sube un ECG de 12
derivaciones en CSV y se obtiene la clasificacion, el trazado con los picos R
detectados y las medidas de variabilidad del RR.

Se usa Flask y no FastAPI a proposito: FastAPI exige pydantic >= 2 y el entorno
de trabajo tiene la 1.10, de modo que instalarlo actualizaria pydantic en el
entorno base de Anaconda con riesgo de romper Spyder u otros paquetes. Para un
servicio de un solo endpoint, Flask -que ya estaba instalado- basta.

Arranque:
    python -m webapp.app                      # modelo por defecto
    python -m webapp.app --run-dir artifacts/af_vs_afib__se_resnet1d_hrv__seed1
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from afdet.config import LEAD_NAMES, N_LEADS, N_SAMPLES, SAMPLING_RATE_HZ
from afdet.dicom_io import read_ecg_dicom
from afdet.image_io import es_imagen, es_pdf, read_ecg_document
from afdet.features import FEATURE_NAMES, detect_r_peaks, hrv_reliability
from afdet.predict import AFPredictor
from afdet.utils import load_json

#: Frecuencia a la que se envia el trazado al navegador. 250 Hz conserva la
#: forma del QRS para inspeccion visual y reduce a la mitad el JSON; enviar los
#: 5.000 puntos por derivacion son ~1 MB por peticion sin ganancia perceptible.
DISPLAY_FS = 250

#: 12 MB cubre un CSV de 12x5000 en texto (~1,5 MB) y un DICOM de forma de onda
#: largo (un Holter de varios minutos), y corta subidas accidentales de
#: archivos que no son un ECG.
MAX_UPLOAD_BYTES = 12 * 1024 * 1024

#: Un archivo DICOM lleva la marca "DICM" en el byte 128, tras el preambulo.
#: Se detecta por contenido y no por extension: los DICOM clinicos llegan a
#: menudo sin extension o con una del equipo que los genero.
_MAGIC_DICOM = b"DICM"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

#: Modelo para señal digital (CSV y DICOM): ve las 12 derivaciones.
predictor: AFPredictor | None = None

#: Modelo para entrada digitalizada de imagen: ve solo la derivacion II.
#:
#: No es un modelo peor, es un modelo para otra entrada. Un ECG impreso en
#: formato 3x4 solo tiene 2,5 s de cada derivacion y 10 s de la tira de ritmo;
#: al modelo de 12 derivaciones le llegan once canales repetidos, y medido
#: sobre registros de test su probabilidad se desplaza 0,344 de media al pasar
#: por el papel, con 4 vuelcos de clase en 12 predicciones. El de derivacion II
#: recibe justo lo que vio en entrenamiento: 0,090 de desviacion y 1 vuelco.
predictor_imagen: AFPredictor | None = None


#: Texto de alcance por tarea. Es lo primero que ve quien usa la herramienta y
#: cambia por completo entre tareas: decir lo que no toca convierte la pagina en
#: una fuente de error.
ALCANCE = {
    "af_vs_afib": {
        "titulo": "Que responde este modelo, y que no",
        "responde": "Responde <strong>&laquo;dada una arritmia auricular, "
                    "&iquest;es flutter o es fibrilaci&oacute;n?&raquo;</strong>. "
                    "Fue entrenado solo con los 2.225 registros anotados como AF o AFIB.",
        "limite": "No detecta fibrilaci&oacute;n auricular frente a ritmo normal. "
                  "Ante un ECG en ritmo sinusal, bradicardia o taquicardia "
                  "responder&aacute; igualmente &laquo;AF&raquo; o &laquo;AFIB&raquo;, "
                  "porque son sus dos &uacute;nicas salidas posibles. &Uacute;salo solo "
                  "sobre trazados en los que ya se ha establecido que hay una "
                  "arritmia auricular.",
    },
    "afib_vs_rest": {
        "titulo": "Que responde este modelo, y donde falla",
        "responde": "Responde <strong>&laquo;&iquest;este ECG tiene fibrilaci&oacute;n "
                    "auricular?&raquo;</strong>, sobre los 10.646 registros de la "
                    "cohorte: 1.780 AFIB frente a todo lo dem&aacute;s.",
        "limite": "Sus errores no est&aacute;n repartidos: el 83 % de los falsos "
                  "positivos son arritmias auriculares, y sobre <strong>flutter "
                  "auricular marca positivo el 41 % de las veces</strong>. Ante un "
                  "trazado con sospecha de flutter, este resultado no decide nada; "
                  "sobre ritmos sinusales la tasa de falso positivo es inferior al "
                  "1 %.",
    },
}


#: Texto explicativo de las medidas de RR y del trazado, tambien por tarea.
#: En `af_vs_afib` la irregularidad del RR es el criterio que separa las dos
#: clases. En `afib_vs_rest` sigue siendo el rasgo principal, pero con una
#: salvedad que la propia evaluacion sostiene: el flutter de conduccion variable
#: produce un RR igual de irregular, y de ahi sale la mayoria de los falsos
#: positivos. Heredar el texto de la otra tarea afirmaria algo que este modelo
#: no cumple.
NOTAS = {
    "af_vs_afib": {
        "hrv": "Es el criterio cl&iacute;nico que separa las dos clases: la "
               "fibrilaci&oacute;n da un RR irregularmente irregular; el flutter, "
               "con conducci&oacute;n fija, lo da regular.",
        "trazado": "Las l&iacute;neas verticales marcan los picos R. Su "
                   "separaci&oacute;n desigual o regular es, visualmente, lo que "
                   "distingue fibrilaci&oacute;n de flutter.",
    },
    "afib_vs_rest": {
        "hrv": "Es el rasgo principal en el que se apoya la detecci&oacute;n: la "
               "fibrilaci&oacute;n da un RR irregularmente irregular y los ritmos "
               "sinusales lo dan regular. <strong>Pero el flutter de "
               "conducci&oacute;n variable produce un RR igual de "
               "irregular</strong>, y de ah&iacute; sale la mayor&iacute;a de los "
               "falsos positivos de este modelo.",
        "trazado": "Las l&iacute;neas verticales marcan los picos R. Su "
                   "separaci&oacute;n desigual es lo que el modelo lee como "
                   "fibrilaci&oacute;n &mdash; y tambi&eacute;n lo que le hace "
                   "confundir el flutter de conducci&oacute;n variable.",
    },
}


def mejor_run(tarea: str, tag: str) -> Path | None:
    """Elige la corrida con mayor AUPRC **en validacion** entre las semillas.

    Sobre validacion y no sobre test: el test ya se gasto para reportar las
    metricas del documento, y volver a usarlo para escoger que modelo se
    despliega lo convertiria en un conjunto de ajuste.
    """
    base = Path(__file__).resolve().parent.parent / "artifacts"
    candidatos = []
    for d in sorted(base.glob(f"{tarea}__se_resnet1d_{tag}__*")):
        t = d / "training.json"
        if t.exists() and (d / "best.pt").exists():
            candidatos.append((load_json(t).get("best_val_auprc", 0.0), d))
    if not candidatos:
        return None
    return max(candidatos, key=lambda c: c[0])[1]


# --------------------------------------------------------------------------
# Lectura del ECG subido
# --------------------------------------------------------------------------

def es_dicom(data: bytes) -> bool:
    """Detecta DICOM por contenido, no por extension.

    El estandar situa la marca "DICM" tras un preambulo de 128 bytes. Se
    contempla tambien encontrarla al principio, porque hay archivos guardados
    sin preambulo.
    """
    return (len(data) > 132 and data[128:132] == _MAGIC_DICOM) or data[:4] == _MAGIC_DICOM


def parse_uploaded_ecg(data: bytes) -> tuple[np.ndarray, str, float]:
    """Convierte el CSV subido en (12, 5000).

    Devuelve (señal, aviso, duracion_original_s). La duracion original hace
    falta para juzgar la fiabilidad de las medidas de RR: un CSV corto se
    rellena hasta 10 s, y despues del relleno ya no hay forma de saber cuanta
    señal habia de verdad.

    Acepta las dos variantes del dataset -con cabecera de derivaciones y sin
    ella- y tambien la transpuesta, porque es el error de formato mas comun al
    exportar desde MATLAB. Cualquier otra cosa se rechaza con un mensaje que
    dice exactamente que se esperaba.
    """
    texto = data.decode("utf-8-sig", errors="replace")

    # Si la primera celda no es un numero, la fila es cabecera.
    primera = texto.split("\n", 1)[0].split(",")[0].strip()
    try:
        float(primera)
        header = None
    except ValueError:
        header = 0

    try:
        df = pd.read_csv(io.StringIO(texto), header=header)
    except Exception as exc:
        raise ValueError(f"No se pudo leer el CSV: {exc}") from exc

    if header == 0 and set(c.strip() for c in df.columns) == set(LEAD_NAMES):
        df.columns = [c.strip() for c in df.columns]
        df = df[LEAD_NAMES]

    x = df.to_numpy(dtype=np.float32)
    aviso = ""

    # Orientacion: se espera (muestras, derivaciones).
    if x.shape[1] != N_LEADS and x.shape[0] == N_LEADS:
        x = x.T
        aviso = "El archivo venia transpuesto (derivaciones en filas); se corrigio."
    if x.shape[1] != N_LEADS:
        raise ValueError(
            f"Se esperaban {N_LEADS} derivaciones y el archivo tiene {x.shape[1]}. "
            f"Formato: {N_SAMPLES} filas x {N_LEADS} columnas "
            f"({', '.join(LEAD_NAMES)}), 10 s a {SAMPLING_RATE_HZ} Hz."
        )

    x = x.T                                   # -> (derivaciones, muestras)

    duracion = x.shape[1] / SAMPLING_RATE_HZ
    if x.shape[1] != N_SAMPLES:
        original = x.shape[1]
        if x.shape[1] > N_SAMPLES:
            x = x[:, :N_SAMPLES]
        else:
            x = np.pad(x, ((0, 0), (0, N_SAMPLES - x.shape[1])), mode="edge")
        aviso = (f"El registro tenia {original} muestras y se ajusto a {N_SAMPLES} "
                 f"(10 s a {SAMPLING_RATE_HZ} Hz). Revisa la frecuencia de muestreo.")

    if not np.isfinite(x).all():
        n_nan = int((~np.isfinite(x)).sum())
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        aviso = (f"{aviso} El archivo contenia {n_nan} valores no numericos, "
                 f"sustituidos por cero.").strip()

    return np.ascontiguousarray(x), aviso, duracion


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html",
                           clases=predictor.cfg.class_names,
                           umbral=predictor.threshold,
                           modelo=predictor.cfg.model,
                           usa_hrv=predictor.cfg.use_hrv,
                           tarea=predictor.cfg.task,
                           alcance=ALCANCE.get(predictor.cfg.task, ALCANCE["af_vs_afib"]),
                           notas=NOTAS.get(predictor.cfg.task, NOTAS["af_vs_afib"]))


@app.route("/api/salud")
def salud():
    return jsonify({
        "estado": "ok",
        "modelo": predictor.cfg.model,
        "tarea": predictor.cfg.task,
        "clases": predictor.cfg.class_names,
        "umbral": predictor.threshold,
        "usa_hrv": predictor.cfg.use_hrv,
    })


@app.route("/api/predecir", methods=["POST"])
def predecir():
    if "archivo" not in request.files or not request.files["archivo"].filename:
        return jsonify({"error": "No se recibio ningun archivo."}), 400

    subido = request.files["archivo"]
    datos = subido.read()
    dicom_info = None
    imagen_info = None

    try:
        if es_dicom(datos):
            ecg = read_ecg_dicom(datos)
            senal = ecg.signal
            aviso = " ".join(ecg.avisos)
            fs_origen, duracion_origen = ecg.fs_original, ecg.duracion_original_s
            # Solo metadatos tecnicos. Nombre, documento y fecha de nacimiento
            # del paciente estan en el archivo, pero no se leen ni se muestran:
            # exhibirlos convertiria un analisis de señal en un tratamiento de
            # datos de salud identificables.
            dicom_info = {
                "sop_class": ecg.sop_class,
                "equipo": ecg.equipo,
                "fs_original": ecg.fs_original,
                "duracion_original_s": round(ecg.duracion_original_s, 2),
                "canales_archivo": ecg.n_canales_archivo,
                "derivaciones_presentes": ecg.derivaciones_presentes,
                "derivaciones_derivadas": ecg.derivaciones_derivadas,
                "derivaciones_ausentes": ecg.derivaciones_ausentes,
                "unidades": ecg.unidades,
            }
        elif es_pdf(datos) or es_imagen(datos):
            img = read_ecg_document(datos)
            senal = img.signal
            aviso = " ".join(img.avisos)
            fs_origen = float(SAMPLING_RATE_HZ)
            # La tira de ritmo es la unica parte del papel con tiempo continuo
            # real. Si esta, el modelo de derivacion II recibe señal autentica;
            # si no, tambien a el le llegan 2,5 s repetidos.
            tira_util = (img.tira_ritmo is not None and img.duracion_util_s >= 9.0)
            # La unica derivacion con tiempo real continuo es la tira de ritmo;
            # el resto se repitio para llenar la ventana. La fiabilidad del RR
            # se juzga por esa duracion util, no por los 10 s nominales.
            duracion_origen = img.duracion_util_s
            imagen_info = {
                "origen": img.origen,
                "layout": img.layout,
                "px_por_mm": round(img.px_por_mm, 2),
                "confianza": img.confianza,
                "tira_ritmo": img.tira_ritmo,
                "duracion_util_s": round(img.duracion_util_s, 2),
                "segundos_por_derivacion": img.segundos_por_derivacion,
                "derivaciones_extraidas": img.derivaciones_extraidas,
                "derivaciones_ausentes": img.derivaciones_ausentes,
                "preview_png_b64": img.preview_png_b64,
            }
        else:
            senal, aviso, duracion_origen = parse_uploaded_ecg(datos)
            fs_origen = float(SAMPLING_RATE_HZ)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:                       # archivo corrupto o no soportado
        return jsonify({"error": f"No se pudo interpretar el archivo: {exc}"}), 400

    # El modelo se elige por el tipo de entrada, no por preferencia: cada uno
    # esta entrenado con la clase de señal que esa via proporciona.
    modelo = predictor_imagen if (imagen_info is not None and
                                  predictor_imagen is not None) else predictor
    resultado = modelo.predict_array(senal)

    # Trazado para el navegador: se decima y se redondea, porque el navegador
    # no puede dibujar mas resolucion que pixeles tiene la pantalla.
    paso = SAMPLING_RATE_HZ // DISPLAY_FS
    trazado = np.round(senal[:, ::paso], 1)
    picos = detect_r_peaks(senal.astype(np.float64))

    fiabilidad = hrv_reliability(fs_origen, duracion_origen, n_latidos=len(picos))

    if imagen_info is not None and not tira_util:
        # Sin tira de ritmo, ni siquiera el modelo de derivacion II recibe
        # tiempo continuo: se le repiten 2,5 s, con la periodicidad artificial
        # que eso implica. Es el caso en el que el resultado no vale.
        fiabilidad["nivel"] = "baja"
        fiabilidad["fiable"] = False
        fiabilidad["motivos"].insert(0,
            "No se detecto tira de ritmo en la hoja. Ninguna derivacion tiene "
            "los 10 s continuos que el modelo necesita: se repiten los 2,5 s "
            "del formato 3x4, lo que introduce una periodicidad artificial. "
            "El resultado no es interpretable.")
    elif imagen_info is not None:
        # Con tira de ritmo el modelo de derivacion II si recibe 10 s reales.
        # Queda la perdida propia de la digitalizacion, que es pequeña -sobre
        # un registro de la cohorte, correlacion 0,995 desde PDF vectorial y
        # 0,954 desde imagen- pero no nula.
        fiabilidad["motivos"].insert(0,
            "Señal digitalizada de una imagen. Las medidas de RR se calculan "
            "sobre la tira de ritmo, que si tiene tiempo continuo real, pero "
            "arrastran el error de la digitalizacion.")
        if fiabilidad["nivel"] == "alta":
            fiabilidad["nivel"] = "reducida"
            fiabilidad["fiable"] = False

    return jsonify({
        "archivo": subido.filename,
        "formato": ("DICOM" if dicom_info else
                    "IMAGEN" if imagen_info else "CSV"),
        "dicom": dicom_info,
        "imagen": imagen_info,
        "aviso": aviso,
        "prediccion": {
            "clase": resultado["clase"],
            "clase_indice": resultado["clase_indice"],
            "probabilidad": resultado["probabilidad_positiva"],
            "umbral": resultado["umbral"],
            "margen": resultado["margen"],
            "clases": resultado["clases"],
        },
        "hrv": resultado.get("hrv", {}),
        "hrv_orden": FEATURE_NAMES,
        "hrv_fiabilidad": fiabilidad,
        "modelo": {
            "nombre": modelo.cfg.model,
            "derivaciones": list(modelo.cfg.leads) or "las 12",
            "run": modelo.run_dir.name,
            "motivo": ("entrada digitalizada de imagen: se usa el modelo de la "
                       "tira de ritmo, que es lo unico que el papel aporta con "
                       "tiempo continuo real"
                       if modelo is predictor_imagen else
                       "entrada digital completa: se usa el modelo de 12 derivaciones"),
        },
        "trazado": {
            "derivaciones": LEAD_NAMES,
            "fs": DISPLAY_FS,
            "datos": trazado.tolist(),
            "picos_r": (picos // paso).tolist(),
        },
    })


@app.errorhandler(413)
def demasiado_grande(_):
    return jsonify({
        "error": f"El archivo supera el limite de "
                 f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
    }), 413


# --------------------------------------------------------------------------

def main() -> None:
    global predictor, predictor_imagen

    p = argparse.ArgumentParser(description="Servidor de la herramienta de apoyo.")
    p.add_argument("--task", default="afib_vs_rest",
                   choices=["afib_vs_rest", "af_vs_afib"],
                   help="Que pregunta responde la aplicacion. Selecciona los DOS "
                        "modelos -12 derivaciones y derivacion II- de esa tarea: "
                        "mezclarlos daria dos preguntas distintas para el mismo "
                        "paciente segun el formato del archivo subido.")
    p.add_argument("--run-dir", type=Path, default=None,
                   help="Modelo para señal digital. Por defecto, la corrida de la "
                        "tarea con mayor AUPRC en validacion.")
    # Se escucha solo en localhost por defecto. Exponer en la red un modelo que
    # emite algo parecido a un juicio clinico exige, como minimo, una decision
    # consciente de quien lo despliega.
    p.add_argument("--run-dir-imagen", type=Path, default=None,
                   help="Modelo para entradas digitalizadas de imagen "
                        "(derivacion II). Con --sin-modelo-imagen se desactiva.")
    p.add_argument("--sin-modelo-imagen", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--device", default="cpu",
                   help="cpu es lo adecuado para servir: una peticion suelta no "
                        "amortiza el traslado a GPU")
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()

    if a.run_dir is None:
        a.run_dir = mejor_run(a.task, "hrv")
        if a.run_dir is None:
            raise SystemExit(f"No hay ningun modelo entrenado para la tarea {a.task}. "
                             f"Entrena con: python -m afdet.train --task {a.task} "
                             f"--model se_resnet1d --use-hrv")
    if a.run_dir_imagen is None:
        a.run_dir_imagen = mejor_run(a.task, "hrv_II")

    if not (a.run_dir / "best.pt").exists():
        raise SystemExit(f"No encuentro un modelo entrenado en {a.run_dir}")

    print(f"Tarea: {a.task}")
    print(f"Cargando modelo desde {a.run_dir.name} ...")
    predictor = AFPredictor(a.run_dir, a.device)
    print(f"  tarea:  {predictor.cfg.task}")
    print(f"  clases: {predictor.cfg.class_names}")
    print(f"  umbral: {predictor.threshold:.4f}")
    print(f"  HRV:    {'si' if predictor.cfg.use_hrv else 'no'}")
    if not a.sin_modelo_imagen and a.run_dir_imagen and (a.run_dir_imagen / "best.pt").exists():
        predictor_imagen = AFPredictor(a.run_dir_imagen, a.device)
        print(f"Modelo para imagen: {a.run_dir_imagen.name}")
        print(f"  derivaciones: {list(predictor_imagen.cfg.leads)}")
        print(f"  umbral:       {predictor_imagen.threshold:.4f}")
    else:
        print("Sin modelo especifico para imagen: se usara el de 12 derivaciones, "
              "cuyo resultado desde papel no es fiable.")

    print(f"\nAbre  http://{a.host}:{a.port}  en el navegador.\n")

    app.run(host=a.host, port=a.port, debug=a.debug)


if __name__ == "__main__":
    main()
