"""Experimento 6 — Clasificar un registro y entender la respuesta.

Carga el modelo entregable, clasifica un registro y desglosa de dónde sale
cada número de la respuesta: el logit, la probabilidad, el umbral, el
margen y los trece descriptores que entraron a la rama densa.

    python experimentos/06_clasificar_un_registro.py
    python experimentos/06_clasificar_un_registro.py --ritmo aleteo
    python experimentos/06_clasificar_un_registro.py --archivo datos/demos/ecg_16.pdf
    python experimentos/06_clasificar_un_registro.py --todos
"""
import argparse
from pathlib import Path

import numpy as np

from _comun import (DATOS, EJEMPLOS, FS, MODELOS, esperado, exigir_modelo,
                    leer_csv_ecg, nota, paso, ruta_ejemplo, titulo)
from afdet.features import FEATURE_NAMES


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ritmo", default="afib", choices=list(EJEMPLOS))
    ap.add_argument("--archivo", type=Path, default=None)
    ap.add_argument("--todos", action="store_true",
                    help="Clasifica todos los registros de ejemplo")
    ap.add_argument("--modelo", type=Path, default=None,
                    help="Directorio de una corrida concreta")
    a = ap.parse_args()

    titulo("EXPERIMENTO 6 — Clasificar un registro")

    import torch                                        # noqa: F401
    from afdet.predict import AFPredictor

    run = a.modelo or exigir_modelo()
    paso(1, f"Cargar el modelo desde {run.name}")
    p = AFPredictor(run, "cpu")
    print(f"    Tarea                {p.cfg.task}")
    print(f"    Clases               {p.cfg.class_names}")
    print(f"    Arquitectura         {p.cfg.model}")
    print(f"    Derivaciones         {list(p.cfg.leads) or 'las 12'}")
    print(f"    Rama de descriptores {'sí' if p.cfg.use_hrv else 'no'}")
    print(f"    Umbral               {p.threshold:.4f} "
          f"({p.cfg.threshold_rule} sobre validación)")
    print(f"    Normalización        {p.cfg.normalization}")
    print(f"    Frecuencia           {p.cfg.target_fs} Hz")
    nota("El umbral viaja dentro del punto de control. No es 0,5: 0,5 es "
         "óptimo solo si las clases están balanceadas y los dos errores "
         "cuestan lo mismo, y aquí no se cumple ninguna de las dos cosas.")

    if a.todos:
        paso(2, "Clasificar todos los ejemplos")
        print(f"    {"registro":<22} {'clase':<10} {'probabilidad':>14} "
              f"{'logit':>9} {'margen':>8}")
        for clave in EJEMPLOS:
            try:
                x = leer_csv_ecg(ruta_ejemplo(clave))
            except SystemExit:
                continue
            r = p.predict_array(x)
            logit = float(np.log(max(r["probabilidad_positiva"], 1e-30) /
                                 max(1 - r["probabilidad_positiva"], 1e-30)))
            print(f"    {clave:<22} {r['clase']:<10} "
                  f"{r['probabilidad_positiva']:>14.6f} {logit:>9.2f} "
                  f"{r['margen']:>8.4f}")
        esperado("Fibrilación muy por encima del umbral, ritmo sinusal muy "
                 "por debajo, y el aleteo... por encima. Ese último es el "
                 "modo de fallo conocido: sobre aleteo auricular el modelo "
                 "marca positivo el 41 % de las veces.")
        return

    paso(2, "Leer el registro")
    if a.archivo and a.archivo.suffix.lower() == ".dcm":
        from afdet.dicom_io import read_ecg_dicom
        dic = read_ecg_dicom(a.archivo.read_bytes())
        x = np.asarray(dic.signal, dtype=np.float64)
        print(f"    {a.archivo.name}: DICOM de forma de onda")
        print(f"    forma normalizada    {x.shape[0]} derivaciones x "
              f"{x.shape[1]} muestras")
        print(f"    frecuencia original  {dic.fs_original:g} Hz "
              f"({dic.duracion_original_s:.1f} s, "
              f"{dic.n_canales_archivo} canales en el archivo)")
        if dic.equipo:
            print(f"    equipo               {dic.equipo}")
        if dic.derivaciones_derivadas:
            print(f"    reconstruidas        "
                  f"{', '.join(dic.derivaciones_derivadas)}")
        for av in dic.avisos:
            nota(av)
    elif a.archivo and a.archivo.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg"):
        from afdet.image_io import read_ecg_document
        doc = read_ecg_document(a.archivo.read_bytes())
        x = doc.signal.astype(np.float64)
        print(f"    {a.archivo.name}: digitalizado por vía {doc.origen}")
        nota("Para una entrada de papel, la herramienta usa el modelo de "
             "derivación II, no este. Aquí estamos haciéndolo a mano, así "
             "que el resultado no es el que daría la aplicación.")
    else:
        ruta = a.archivo or ruta_ejemplo(a.ritmo)
        x = leer_csv_ecg(ruta)
        print(f"    {ruta.name}: {x.shape[0]} derivaciones, "
              f"{x.shape[1]} muestras")

    paso(3, "Clasificar")
    r = p.predict_array(x)
    prob = r["probabilidad_positiva"]
    logit = float(np.log(max(prob, 1e-30) / max(1 - prob, 1e-30)))
    print(f"    Logit z                 {logit:>14.4f}")
    print(f"    Probabilidad = s(z)     {prob:>14.6f}")
    print(f"    Umbral                  {r['umbral']:>14.4f}")
    print(f"    Margen |p - umbral|     {r['margen']:>14.4f}")
    print(f"    Clase                   {r['clase']:>14}")
    firmeza = ("firme" if r["margen"] > 0.20 else
               "poco firme" if r["margen"] > 0.05 else "muy poco firme")
    print(f"    Firmeza de la decisión  {firmeza:>14}")
    esperado("El modelo devuelve un logit y la probabilidad se obtiene "
             "aplicando la sigmoide. No al revés: la función de pérdida "
             "combina sigmoide y entropía cruzada en una sola operación "
             "estable, y con z = -45 la probabilidad en precisión simple es "
             "exactamente cero.")

    paso(4, "Los trece descriptores que entraron a la rama densa")
    if "hrv" in r:
        for i, (nombre, valor) in enumerate(r["hrv"].items(), start=1):
            print(f"    {i:>2} {nombre:<24} {valor:>12.4f}")
    else:
        print("    Este modelo no usa la rama de descriptores.")

    paso(5, "Cómo se estandarizan dentro del modelo")
    if hasattr(p.model, "hrv_mean"):
        media = p.model.hrv_mean.numpy()
        desv = p.model.hrv_std.numpy()
        crudo = np.array(list(r.get("hrv", {}).values()), dtype=np.float32)
        print(f"    {'descriptor':<24} {'crudo':>11} {'media':>11} "
              f"{'desv.':>10} {'estandarizado':>14}")
        for i, nombre in enumerate(FEATURE_NAMES):
            if i < len(crudo):
                est = (crudo[i] - media[i]) / desv[i]
                print(f"    {nombre:<24} {crudo[i]:>11.3f} {media[i]:>11.3f} "
                      f"{desv[i]:>10.3f} {est:>14.3f}")
        nota("La media y la desviación se calcularon SOLO sobre el conjunto "
             "de entrenamiento y viajan dentro del punto de control como "
             "buffers. Es el único parámetro del flujo ajustado con datos, y "
             "por eso es el único punto por el que podría filtrarse "
             "información entre particiones.")

    nota("")
    nota("Siguiente:  python experimentos/07_barrer_el_umbral.py")


if __name__ == "__main__":
    main()
