# -*- coding: utf-8 -*-

# ============================================================
# PARTE 1 - PREPARAR
# ============================================================

# revisar librerias
# revisar rutas
# revisar archivos
# mirar dispositivo
# comprobar que todo cargue



import os
import sys
from pathlib import Path

# --- Localiza la carpeta del proyecto -----------------------------------------
# Si mueves el proyecto o lo llevas a otro equipo, escribe la ruta a mano aquí:
PROJECT_DIR = None          # p. ej. r"C:\Users\ingeg\Documentos\af_detection"

if PROJECT_DIR is None:
    candidatos = []
    try:                                    # al ejecutar el archivo entero
        candidatos.append(Path(__file__).resolve().parent)
    except NameError:                       # al ejecutar celda a celda
        pass
    candidatos.append(Path(os.getcwd()))
    candidatos.append(Path(os.getcwd()) / "af_detection")
    PROJECT_DIR = next(
        (c for c in candidatos if (c / "afdet" / "config.py").exists()), None)

if PROJECT_DIR is None:
    raise RuntimeError(
        "No encuentro la carpeta del proyecto. Edita PROJECT_DIR arriba con la "
        "ruta a la carpeta 'af_detection' (la que contiene la subcarpeta 'afdet')."
    )

PROJECT_DIR = Path(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
os.chdir(PROJECT_DIR)
print(f"Proyecto: {PROJECT_DIR}\n")

# --- Dependencias --------------------------------------------------------------
# Se comprueban por separado las del pipeline y las opcionales, porque el
# proyecto funciona sin las segundas (solo pierde formatos de entrada).
faltan_basicas, faltan_opcionales = [], []
for paquete, nombre, opcional in [
        ("torch", "torch", False), ("numpy", "numpy", False),
        ("pandas", "pandas", False), ("scipy", "scipy", False),
        ("sklearn", "scikit-learn", False), ("matplotlib", "matplotlib", False),
        ("openpyxl", "openpyxl", False),
        ("flask", "flask", True),          # aplicación web
        ("pydicom", "pydicom", True),      # lectura de ECG en DICOM
        ("pymupdf", "pymupdf", True),      # lectura de ECG en PDF
        ("skimage", "scikit-image", True), # digitalización desde imagen
        ("PIL", "pillow", True)]:
    try:
        __import__(paquete)
    except ImportError:
        (faltan_opcionales if opcional else faltan_basicas).append(nombre)

if faltan_basicas:
    raise RuntimeError(
        "Faltan paquetes imprescindibles: " + ", ".join(faltan_basicas) +
        "\nInstálalos desde la consola de Spyder con:\n"
        "    !pip install " + " ".join(faltan_basicas))
if faltan_opcionales:
    print("AVISO: faltan paquetes opcionales:", ", ".join(faltan_opcionales))
    print("       Sin ellos no funcionan la app web ni los formatos DICOM/PDF.")
    print("       !pip install " + " ".join(faltan_opcionales) + "\n")

import numpy as np
import pandas as pd
import torch

from afdet.config import (Config, TASKS, DIAGNOSTICS_XLSX,
                          DENOISED_ECG_DIR, RAW_ECG_DIR)
from afdet.utils import get_device

# En un Mac con chip M, `mps` usa la GPU integrada y acelera el entrenamiento
# unas 4 veces frente a la CPU. En Windows con tarjeta NVIDIA sería `cuda`.
print(f"PyTorch {torch.__version__} | dispositivo de cálculo: {get_device()}\n")

# --- Datos ---------------------------------------------------------------------
print("Datos:")
todo_ok = True
for etiqueta, ruta in [("Diagnostics.xlsx (etiquetas)", DIAGNOSTICS_XLSX),
                       ("ECG crudo", RAW_ECG_DIR),
                       ("ECG filtrado", DENOISED_ECG_DIR)]:
    existe = Path(ruta).exists()
    todo_ok &= existe
    print(f"  [{'OK' if existe else 'NO ENCONTRADO':14s}] {etiqueta}: {ruta}")

if not todo_ok:
    print("\nEdita las rutas que fallan en afdet/config.py "
          "(DIAGNOSTICS_XLSX, RAW_ECG_DIR, DENOISED_ECG_DIR).")
else:
    print("\nTodo listo. Puedes continuar con la celda 2.")



# ============================================================
# PARTE 2 - DATOS
# ============================================================

# cargar datos
# revisar cantidad
# mirar clases
# revisar columnas
# definir que casos voy a usar
# AFIB vs resto
# AF vs AFIB




from afdet.data import load_diagnostics, select_records

diag = load_diagnostics()
print(f"Base completa: {len(diag)} registros\n")
print("Distribución de ritmos:")
print(diag["Rhythm"].value_counts().to_string())

# --- ELIGE AQUÍ LA TAREA -------------------------------------------------------
# Cambia esta línea para trabajar con una u otra. Todo lo demás se adapta solo.
TAREA = "afib_vs_rest"        # "afib_vs_rest" | "af_vs_afib" | "atrial_vs_rest"

cfg_vista = Config(task=TAREA)
cohorte = select_records(cfg_vista)

print(f"\n--- Tarea '{TAREA}': {len(cohorte)} registros ---")
print(f"  clase 0 = {cfg_vista.class_names[0]}: {(cohorte.label == 0).sum()}")
print(f"  clase 1 = {cfg_vista.class_names[1]}: {(cohorte.label == 1).sum()}")
print(f"  prevalencia de la clase positiva: {cohorte.label.mean():.3f}")

# La prevalencia importa mucho más de lo que parece: determina qué métricas
# tienen sentido. Con prevalencia 0,167, un modelo que respondiera «no» siempre
# acertaría el 83 % de las veces. Por eso este trabajo no reporta exactitud sola
# (ver celda 7).

print(f"\nEdad: {cohorte.PatientAge.mean():.1f} ± {cohorte.PatientAge.std():.1f} años")
print("\nCaracterísticas clínicas por ritmo (del propio Diagnostics.xlsx):")
print(cohorte.groupby("Rhythm")[["PatientAge", "VentricularRate", "AtrialRate"]]
      .mean().round(1).to_string())


# ============================================================
# PARTE 3 - REVISAR
# ============================================================

# revisar datos faltantes
# mirar si hay nan
# revisar ECG dañados
# tratar de recuperar los que se puedan
# volver a procesar si hace falta













from afdet.data import read_ecg_csv
import glob

print("Buscando archivos con valores no numéricos...")
print("(tarda ~1 min: recorre los 10.646 archivos)\n")

afectados = []
for archivo in sorted(glob.glob(str(DENOISED_ECG_DIR / "*.csv"))):
    x = pd.read_csv(archivo, header=None).to_numpy(np.float32)
    if np.isnan(x).any():
        n_deriv = int(np.isnan(x).any(axis=0).sum())
        afectados.append((Path(archivo).stem, int(np.isnan(x).sum()), n_deriv))

print(f"Archivos con NaN: {len(afectados)} de 10.646\n")
for nombre, n_nan, n_deriv in afectados[:6]:
    ritmo = diag.loc[diag.FileName == nombre, "Rhythm"]
    ritmo = ritmo.iloc[0] if len(ritmo) else "?"
    print(f"  {nombre}  ritmo={ritmo:5s}  {n_nan:6d} valores NaN "
          f"en {n_deriv} derivación(es)")
if len(afectados) > 6:
    print(f"  ... y {len(afectados) - 6} más")

print("\nComprobación de que el crudo SÍ está intacto:")
for nombre, _, _ in afectados[:3]:
    crudo = RAW_ECG_DIR / f"{nombre}.csv"
    if crudo.exists():
        x = read_ecg_csv(crudo, "raw")
        print(f"  {nombre}: {int(np.isnan(x).sum())} NaN en el archivo crudo")



# ============================================================
# PARTE 4 - SEPARAR
# ============================================================

# separar train val test
# revisar que no se mezclen
# guardar cache
# no cargar todo en memoria
# revisar que cada ECG quede bien


from afdet.data import build_cache, make_splits

cfg = Config(
    task=TAREA,
    signal_source="denoised",   # "denoised" (ya filtrado) o "raw" (filtramos aquí)
)

build_cache(cfg)                 # incluye la reparación de NaN de la celda 3
splits = make_splits(cfg)        # partición determinista dada la semilla

X = np.load(cfg.cache_path / "signals.npy", mmap_mode="r")
print(f"\nSeñales en caché: {X.shape}  ({X.nbytes / 1e9:.2f} GB en disco)")
print("Se abre en modo memoria-mapeada: no se carga entero en RAM.")


# ============================================================
# PARTE 5 - SEÑAL
# ============================================================

# mirar algunos ECG
# revisar señal
# detectar picos
# revisar ruido
# probar detector
# sacar RR
# calcular HRV
# comparar resultados

import matplotlib.pyplot as plt
from afdet.features import detect_r_peaks, hrv_features, FEATURE_NAMES
from afdet.config import LEAD_NAMES

meta = pd.read_csv(cfg.cache_path / "meta.csv")

INDICE = 0                       # cambia el número para ver otro paciente
DERIVACIONES = ["II", "V1"]      # II muestra el ritmo; V1, las ondas auriculares

registro = np.asarray(X[INDICE], dtype=np.float64)
picos = detect_r_peaks(registro)
tiempo = np.arange(registro.shape[1]) / 500.0

fig, axes = plt.subplots(len(DERIVACIONES), 1,
                         figsize=(14, 3 * len(DERIVACIONES)), sharex=True)
axes = np.atleast_1d(axes)
for ax, nombre in zip(axes, DERIVACIONES):
    k = LEAD_NAMES.index(nombre)
    ax.plot(tiempo, registro[k], lw=0.8, color="firebrick")
    ax.plot(tiempo[picos], registro[k][picos], "v", color="navy", ms=7,
            label=f"{len(picos)} picos R detectados")
    ax.set_ylabel(f"{nombre} (µV)")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("Tiempo (s)")
fig.suptitle(f"{meta.FileName[INDICE]} — ritmo anotado: {meta.Rhythm[INDICE]}")
fig.tight_layout()
plt.show()

print("Las 13 medidas de variabilidad del RR de este registro:\n")
for nombre, valor in zip(FEATURE_NAMES, hrv_features(registro)):
    print(f"  {nombre:24s} {valor:10.3f}")

# Cómo leer estas cifras en la sustentación:
#   · pnn50 alto (>0,3) y cv_rr alto  -> RR irregular  -> sugiere fibrilación
#   · pnn50 ~0 y sdnn de pocos ms     -> RR regular    -> sugiere flutter o sinusal
#   · poincare_ratio cercano a 1      -> nube difusa   -> fibrilación
print(f"\nRitmo real de este registro: {meta.Rhythm[INDICE]}")


# ============================================================
# PARTE 6 - MODELO
# ============================================================

# definir modelo
# probar resnet
# dejar cnn para comparar
# usar 12 derivaciones
# agregar HRV
# configurar entrenamiento
# revisar balance
# normalizar
# guardar mejor modelo


from afdet.train import train

cfg = Config(
    task=TAREA,
    model="se_resnet1d",     # "se_resnet1d" (propuesto) | "baseline_cnn" (partida)
    use_hrv=True,            # añade la rama de variabilidad del RR
    leads=(),                # () = las 12 derivaciones; ("II",) = solo la tira de ritmo
    signal_source="denoised",
    epochs=60,               # pon 3 la primera vez para comprobar que corre
    batch_size=32,
    lr=1e-3,
    balance="pos_weight",    # pondera la clase minoritaria en la función de pérdida
    augment=True,            # aumento de datos, solo como regularizador
    threshold_rule="youden", # ver celda 7 sobre la elección del umbral
    seed=1,
    run_name="entregable",
)

resultado = train(cfg)
# La corrida queda en su propia variable: las celdas 7 y 8 la usan por nombre y
# no a traves de `cfg`, que para entonces puede ser el de otra celda.
RUN_DIR = Path(resultado["run_dir"])
print(f"\nArtefactos guardados en: {resultado['run_dir']}")
print("  best.pt        — pesos del modelo")
print("  training.json  — configuración, historia y umbral elegido")
print("  splits.json    — qué registro fue a cada conjunto")

# ============================================================
# PARTE 7 - RESULTADOS
# ============================================================

# evaluar modelo
# revisar sensibilidad
# especificidad
# auc
# matriz de confusion
# revisar precision
# probar umbral
# usar validacion para escogerlo
# dejar test para el final
from afdet.evaluate import evaluate

# La celda 6 tarda entre 12 y 60 minutos, asi que en una demostracion se salta
# y se trabaja sobre la corrida ya entrenada. Sin esta comprobacion se evaluaria
# el `cfg` que quedo de la celda 4 —otra configuracion, otra carpeta— y el error
# seria un FileNotFoundError que no explica nada.
from afdet.config import ARTIFACTS_DIR

RUN_DIR = globals().get("RUN_DIR") or (
    ARTIFACTS_DIR / f"{TAREA}__se_resnet1d_hrv__entregable")
if not (RUN_DIR / "training.json").exists():
    raise FileNotFoundError(
        f"No hay una corrida entrenada en {RUN_DIR}.\n"
        "Ejecuta la celda 6, o apunta RUN_DIR a una carpeta de artifacts/ "
        "que ya contenga training.json y best.pt.")
print(f"Corrida evaluada: {RUN_DIR.name}\n")

reporte = evaluate(RUN_DIR, split="test", n_boot=2000, show=True)

print(f"\nResumen: AUROC {reporte['auroc']:.4f} | AUPRC {reporte['auprc']:.4f}")
print(f"Sensibilidad {reporte['sensitivity']:.4f} | "
      f"Especificidad {reporte['specificity']:.4f}")
print(f"\nFiguras guardadas en {RUN_DIR / 'figures'}:")
print("  roc, pr, confusion, calibration, scores, history")

# La curva de CALIBRACIÓN  mide si
#  Si dice «85 %», ¿acierta
# el 85 % de esas veces? Un modelo puede tener AUROC alto y estar mal calibrado,
# y en una herramienta de apoyo eso importa: el clínico lee ese número.


# ============================================================
# PARTE 8 - ERRORES
# ============================================================

# mirar donde falla
# revisar falsos positivos
# revisar falsos negativos
# mirar flutter
# comparar con sinusales
# revisar casos con mucha confianza


from afdet.config import ARTIFACTS_DIR

RUN_DIR = globals().get("RUN_DIR") or (
    ARTIFACTS_DIR / f"{TAREA}__se_resnet1d_hrv__entregable")
if not (RUN_DIR / "training.json").exists():
    raise FileNotFoundError(
        f"No hay una corrida entrenada en {RUN_DIR}.\n"
        "Ejecuta la celda 6, o apunta RUN_DIR a una carpeta de artifacts/ "
        "que ya contenga training.json y best.pt.")
print(f"Corrida evaluada: {RUN_DIR.name}\n")

pred = pd.read_csv(RUN_DIR / "predictions_test.csv")
errores = pred[~pred["correcto"]]

print(f"{len(errores)} errores sobre {len(pred)} registros de test\n")

# --- Tasa de error por ritmo ---------------------------------------------------
# Se mira la TASA, no el recuento: hay 604 bradicardias y 63 flutter en el test,
# así que contar errores en bruto haría que la bradicardia dominara la tabla por
# tamaño aunque su tasa fuera veinte veces menor.
negativos = pred[pred.y_true == 0]
if len(negativos):
    tabla = negativos.groupby("Rhythm").agg(
        n=("y_pred", "size"), falsos_positivos=("y_pred", "sum"),
        prob_media=("y_prob", "mean"))
    tabla["tasa"] = tabla.falsos_positivos / tabla.n
    print("Falsos positivos por ritmo (los que el modelo confunde con la clase positiva):")
    print(tabla.sort_values("tasa", ascending=False).round(3).to_string())

# --- Los casos concretos -------------------------------------------------------
print("\nLos 10 errores más graves (probabilidad más lejos de la verdad):")
errores = errores.assign(
    gravedad=(errores.y_prob - errores.y_true).abs()).sort_values(
        "gravedad", ascending=False)
print(errores.head(10)[["FileName", "Rhythm", "y_prob", "PatientAge",
                        "VentricularRate", "AtrialRate"]].to_string(index=False))

print("\nMedias clínicas: aciertos frente a fallos")
print(pred.groupby("correcto")[["PatientAge", "VentricularRate",
                                "AtrialRate", "QRSDuration"]]
      .mean().round(1).to_string())


# ============================================================
# PARTE 9 - PRUEBAS
# ============================================================

# correr varias semillas
# comparar resultados
# revisar promedio
# mirar variacion
# comparar modelos
# revisar si HRV ayuda
# revisar estabilidad


from afdet.sweep import aggregate, paired_comparison

for etiqueta, ruta in [("af_vs_afib  (clasificación diferencial)",
                        "artifacts/sweep/corridas.csv"),
                       ("afib_vs_rest (detección de FA)",
                        "artifacts/sweep__afib_vs_rest/corridas.csv")]:
    if not Path(ruta).exists():
        print(f"\n{etiqueta}: sin barrido registrado en {ruta}")
        continue
    df = pd.read_csv(ruta)
    print(f"\n{'=' * 78}\n{etiqueta} — {len(df)} corridas\n{'=' * 78}")
    print(aggregate(df).to_string(index=False))

    # Comparación PAREADA: como todas las configuraciones comparten la lista de
    # semillas, comparten partición semilla a semilla. La diferencia dentro de
    # cada semilla cancela el efecto del reparto y es mucho más sensible que
    # comparar dos medias independientes.
    etiquetas = list(df.configuracion.unique())
    for base, variante in zip(etiquetas, etiquetas[1:]):
        c = paired_comparison(df, base, variante, "auroc")
        if c:
            print(f"\n  {variante}  frente a  {base}  [AUROC]")
            print(f"    {c['media_base']:.4f} -> {c['media_variante']:.4f}   "
                  f"diferencia {c['diferencia_media']:+.4f} ± {c['diferencia_std']:.4f}")
            print(f"    mejora en {c['semillas_que_mejoran']} de "
                  f"{c['n_semillas']} semillas")


# ============================================================ 
# PARTE 10 - PAPEL 
# ============================================================ 
# probar ECG impreso 
# comparar con digital 
# revisar perdida de informacion 
# probar lead II # comparar resultados 
# revisar que modelo funciona mejor

ruta_papel = Path("artifacts/sweep/degradacion_papel.csv")
if ruta_papel.exists():
    dp = pd.read_csv(ruta_papel)
    print(f"Registros evaluados: {dp.registro.nunique()} | "
          f"semillas: {dp.semilla.nunique()} | vías: {sorted(dp.via.unique())}\n")

    resumen = (dp.groupby(["modelo", "semilla"])
                 .agg(desplazamiento=("desplazamiento", "mean"),
                      tasa_vuelco=("vuelco", "mean"),
                      acierto_csv=("acierto_csv", "mean"),
                      acierto_papel=("acierto_papel", "mean"))
                 .reset_index()
                 .groupby("modelo")
                 .agg(["mean", "std"]).round(3))
    print(resumen.to_string())

    print("\nPor vía de digitalización (desplazamiento medio de la probabilidad):")
    print(dp.groupby(["modelo", "via"])[["desplazamiento", "vuelco"]]
            .mean().round(3).to_string())

    # LA PRUEBA DE QUE LA CAUSA ES EL FORMATO Y NO LA DIGITALIZACIÓN:
    # para el modelo de 12 derivaciones, el PDF vectorial —extracción
    # prácticamente sin pérdida— es TAN MALO como el PNG. Si el problema fuera
    # la calidad de la digitalización, esa columna debería ser mucho mejor.
    # Para el de derivación II, en cambio, el PDF es once veces mejor que el
    # PNG, que es lo esperable cuando lo único que queda es el error de
    # digitalizar.
else:
    print("Sin datos de degradación por papel.")
    print("Genéralos con:  python -m afdet.paper_eval --seeds 1 2 3 4 5")


# ============================================================
# PARTE 11 - PROBAR UNO
# ============================================================

# cargar un ECG
# probar csv
# probar dicom
# probar pdf
# revisar frecuencia
# organizar señal
# convertir unidades
# reconstruir derivaciones si faltan

# mostrar resultado
# mostrar probabilidad
# mostrar umbral
# avisar si esta muy cerca


from afdet.predict import AFPredictor
from afdet.config import ARTIFACTS_DIR

# Misma resolucion que en las celdas 7 y 8: si no se entreno en esta sesion, se
# carga la corrida ya entregada en vez de fallar por una carpeta inexistente.
RUN_DIR = globals().get("RUN_DIR") or (
    ARTIFACTS_DIR / f"{TAREA}__se_resnet1d_hrv__entregable")

predictor = AFPredictor(RUN_DIR, device="cpu")

# --- Un ECG del dataset --------------------------------------------------------
# `meta` viene de la celda 5; se relee del cache si se llego aqui directamente,
# que es lo habitual cuando esta celda se usa como demostracion suelta.
if "meta" not in globals():
    meta = pd.read_csv(Config(task=TAREA, signal_source="denoised").cache_path
                       / "meta.csv")

archivo = DENOISED_ECG_DIR / f"{meta.FileName[0]}.csv"
salida = predictor.predict_csv(archivo)

print(f"Archivo:      {Path(salida['archivo']).name}")
print(f"Ritmo real:   {meta.Rhythm[0]}")
print(f"Predicción:   {salida['clase']}")
print(f"Probabilidad: {salida['probabilidad_positiva']:.4f} "
      f"(umbral {salida['umbral']:.4f})")

# El margen respecto al umbral es información clínica, no un detalle: una
# probabilidad pegada al umbral significa que un cambio mínimo en la señal
# habría invertido la respuesta. Darla como un veredicto seco, sin señalarlo,
# es lo que convierte una herramienta de apoyo en una fuente de errores.
if salida["margen"] < 0.10:
    print("\nAVISO: la probabilidad está muy cerca del umbral. Decisión poco firme.")

# --- Un ECG en PDF, de los generados para demostraciones -----------------------
demo_pdf = Path("demos/ecg_04.pdf")
if demo_pdf.exists():
    from afdet.image_io import read_ecg_document
    doc = read_ecg_document(demo_pdf.read_bytes())
    print(f"\n--- {demo_pdf.name} ---")
    print(f"  vía de extracción: {doc.origen}   formato: {doc.layout}")
    print(f"  derivaciones extraídas: {len(doc.derivaciones_extraidas)}/12")
    print(f"  tira de ritmo: {doc.tira_ritmo} ({doc.duracion_util_s:.2f} s continuos)")
    r = predictor.predict_array(doc.signal)
    print(f"  predicción: {r['clase']}  p={r['probabilidad_positiva']:.4f}")
    print("\n  (En la app web este archivo se enruta al modelo de derivación II,")
    print("   que es el entrenado para lo que el papel realmente aporta.)")



# ============================================================
# PARTE 12 - APP
# ============================================================

# hacer interfaz
# cargar archivo
# identificar formato
# escoger modelo
# correr prediccion
# mostrar resultado
# mostrar RR
# poner avisos


print("Para levantar la aplicación web, en una terminal:\n")
print(f"    cd {PROJECT_DIR}")
print("    python -m webapp.app\n")
print("Y abre http://127.0.0.1:5000 en el navegador.\n")
print("Opciones útiles:")
print("    --task af_vs_afib     sirve la otra tarea (los DOS modelos de esa tarea)")
print("    --port 5001           otro puerto, para tener las dos a la vez")
print("    --sin-modelo-imagen   desactiva el enrutado a derivación II")
print("\nEscucha solo en 127.0.0.1. Exponerla en la red exige pasar --host,")
print("que es una decisión que conviene tomar de forma consciente.")

# ============================================================
# PARTE 13 - DEMOS
# ============================================================

# cargar ejemplos
# probar casos faciles
# probar casos dificiles
# revisar resultados
# mirar errores
# revisar flutter

demos = Path("demos")
if (demos / "clave.csv").exists():
    clave = pd.read_csv(demos / "clave.csv")
    print(f"{len(clave)} ECG de demostración disponibles en {demos.resolve()}\n")
    print(clave[["archivo", "ritmo_real", "clase_real",
                 "prediccion_desde_pdf", "probabilidad_AFIB", "nota"]]
          .to_string(index=False))
    print(f"\nAciertos: {clave.acierta.sum()}/{len(clave)}  "
          f"(tanda 1: {clave.head(10).acierta.sum()}/10, "
          f"tanda 2: {clave.tail(10).acierta.sum()}/10)")
else:
    print("Para generar ECG en PDF a partir de un registro del dataset:\n")
    print("    python tools/ecg_a_imagen.py <ECG.csv> <salida.pdf>\n")
    print("Y para generar un DICOM de prueba:\n")
    print("    python tools/csv_a_dicom.py <ECG.csv> <salida.dcm>")

# ============================================================
# PARTE 14 - FINAL
# ============================================================
# juntar resultados
# comparar modelos
# revisar semillas
# revisar HRV
# comparar papel y digital
# revisar limitaciones

# pendientes
# mejorar flutter
# probar otras variables
# probar una derivacion
# segunda etapa AF vs AFIB
# validar con otra base

RESUMEN = """
================================================================================
 QUÉ SE CONSTRUYÓ
================================================================================

 Un pipeline reproducible que resuelve dos problemas distintos sobre la base
 Chapman-Shaoxing, con una aplicación web que acepta tres formatos de entrada.

   · Detección de fibrilación auricular (afib_vs_rest)
       AUROC 0,9974 ± 0,0004   AUPRC 0,9851 ± 0,0027
       Sensibilidad 0,9895 ± 0,0085   Especificidad 0,9753 ± 0,0060

   · Clasificación diferencial flutter/fibrilación (af_vs_afib)
       AUROC 0,942 ± 0,012   frente a 0,851 ± 0,036 del planteamiento de partida

 Todas las cifras son media ± desviación sobre 5 semillas, nunca de una corrida.

================================================================================
 LOS CINCO HALLAZGOS, Y CUÁL ES SU PESO PROBATORIO
================================================================================

 1. LA ARQUITECTURA RESIDUAL MEJORA DE FORMA CONSISTENTE.
    +0,079 ± 0,029 de AUROC, mejor en 5 de 5 semillas. Es el efecto más sólido.

 2. LOS ERRORES SE CONCENTRAN EN EL FLUTTER, Y TIENE EXPLICACIÓN CLÍNICA.
    El 83 % de los falsos positivos son arritmias auriculares. El flutter de
    conducción variable produce un RR tan irregular como el de una fibrilación;
    lo que los separa son las ondas F, un rasgo morfológico.

 3. LA RAMA DE HRV NO MEJORA LA DISCRIMINACIÓN, PERO ESTABILIZA EL MODELO.
    La ganancia de AUROC queda dentro del ruido. Lo que sí hace es reducir 4,7
    veces la dispersión de la sensibilidad entre semillas. Es un resultado
    distinto del que parecía con una corrida, y más útil para una herramienta
    clínica: un sistema cuya sensibilidad oscila ±0,061 según cómo se entrenó
    no es defendible.

 4. DESDE PAPEL, EL LÍMITE NO ES LA DIGITALIZACIÓN SINO EL FORMATO.
    Un ECG impreso 3×4 no contiene 10 s de las 12 derivaciones. El modelo de 12
    derivaciones cambia de clase en uno de cada tres registros al pasar por
    papel; el de derivación II, en uno de cada dieciséis.

 5. EL COSTE DE USAR UNA SOLA DERIVACIÓN DEPENDE DE LA TAREA.
    −0,0030 en detección frente a −0,0383 en clasificación diferencial: trece
    veces menos. Detectar fibrilación se apoya en la irregularidad del RR, que
    la derivación II muestra igual de bien; distinguirla del flutter necesita
    las ondas F, visibles en III, aVF y V1.

    Conclusión práctica: la detección de FA desde un ECG impreso es una vía
    practicable; la clasificación diferencial no lo es.

================================================================================
 LO QUE HUBO QUE CORREGIR DEL PLANTEAMIENTO INICIAL
================================================================================

 · El test se usaba como conjunto de validación Y para el early stopping.
 · El segundo entrenamiento continuaba sobre pesos ya contaminados.
 · El desbalance se corregía dos veces (aumento-balanceo Y class_weight).
 · Las señales entraban sin normalizar.
 · El reshape masivo podía desalinear señales y etiquetas en silencio.
 · El umbral 0,5 era arbitrario.
 · No había semillas fijas ni se guardaba el modelo.


================================================================================
"""
print(RESUMEN)
