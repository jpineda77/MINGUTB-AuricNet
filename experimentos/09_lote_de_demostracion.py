"""Experimento 9 — Los veinte ECG de demostración, de una vez.

Pasa los veinte electrocardiogramas de demostración por el modelo y
compara con la clave. Reproduce la tabla 8.6 del documento y es la
verificación de que el despliegue es determinista: si tus veinte
probabilidades coinciden con las de la clave, estás ejecutando el mismo
modelo que produjo los resultados publicados.

    python experimentos/09_lote_de_demostracion.py
    python experimentos/09_lote_de_demostracion.py --via servidor
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _comun import DATOS, MODELOS, esperado, exigir_modelo, nota, paso, titulo

DEMOS = DATOS / "demos"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--via", default="directo", choices=["directo", "servidor"],
                    help="«directo» carga el modelo en este proceso; "
                         "«servidor» llama a la aplicación en 127.0.0.1:5001")
    ap.add_argument("--puerto", type=int, default=5001)
    a = ap.parse_args()

    titulo("EXPERIMENTO 9 — Los veinte ECG de demostración")

    clave_p = DEMOS / "clave.csv"
    if not clave_p.exists():
        raise SystemExit(f"No encuentro {clave_p}")
    clave = pd.read_csv(clave_p)
    print(f"    {len(clave)} registros en la clave")

    if a.via == "servidor":
        filas = _por_servidor(clave, a.puerto)
    else:
        filas = _directo(clave)

    d = pd.DataFrame(filas)

    paso(1, "Resultado registro por registro")
    print(f"    {'archivo':<12} {'ritmo real':<28} {'predicción':<9} "
          f"{'p':>8} {'clave':>8} {'margen':>8} {'ok':>4}")
    for _, r in d.iterrows():
        print(f"    {r['archivo']:<12} {r['ritmo_real']:<28} "
              f"{r['prediccion']:<9} {r['probabilidad']:>8.4f} "
              f"{r['p_clave']:>8.4f} {r['margen']:>8.4f} "
              f"{'sí' if r['acierta'] else 'NO':>4}")

    paso(2, "Resumen")
    rep, dif = d.head(10), d.tail(10)
    print(f"    Aciertos totales                 {d['acierta'].sum()}/{len(d)}")
    print(f"    Tanda 1 (muestreo representativo) {rep['acierta'].sum()}/10")
    print(f"    Tanda 2 (casos difíciles)         {dif['acierta'].sum()}/10")
    coincide = (abs(d["probabilidad"] - d["p_clave"]) < 0.005).sum()
    print(f"    Coinciden con la clave (<0,005)   {coincide}/{len(d)}")
    print(f"    Tiempo por registro               "
          f"mediana {d['segundos'].median():.2f} s, "
          f"máximo {d['segundos'].max():.2f} s")
    esperado("10 de 10 en la primera tanda y 5 de 10 en la segunda, y las "
             "veinte probabilidades coincidiendo con la clave. La segunda "
             "tanda NO mide rendimiento: está escogida a propósito entre los "
             "errores y los casos límite del propio modelo.")

    paso(3, "Los cinco fallos, que son el material valioso")
    for _, r in d[~d["acierta"]].iterrows():
        print(f"    {r['archivo']}  {r['ritmo_real']:<24} -> "
              f"{r['prediccion']} con p = {r['probabilidad']:.4f}")
    nota("")
    nota("Dos son falsos negativos: fibrilaciones que el modelo pierde.")
    nota("Tres son aleteo auricular clasificado como fibrilación, con")
    nota("probabilidades entre 0,82 y 0,94. El modelo no está indeciso:")
    nota("está seguro y equivocado, y ningún indicador de confianza protege")
    nota("contra eso. Es el modo de fallo que determina cómo debe usarse la")
    nota("herramienta.")

    salida = Path("salidas") / "09_lote_demostracion.csv"
    salida.parent.mkdir(exist_ok=True)
    d.to_csv(salida, index=False)
    print(f"\n    Resultado guardado en  {salida}")


def _directo(clave):
    from afdet.image_io import read_ecg_document
    from afdet.predict import AFPredictor

    run = MODELOS / "derivacion_ii"
    if not (run / "best.pt").exists():
        run = exigir_modelo()
    print(f"    modelo: {run.name}")
    p = AFPredictor(run, "cpu")

    filas = []
    for _, r in clave.iterrows():
        ruta = DEMOS / r["archivo"]
        t0 = time.time()
        doc = read_ecg_document(ruta.read_bytes())
        res = p.predict_array(doc.signal.astype(np.float64))
        dt = time.time() - t0
        filas.append(_fila(r, res, dt, doc.origen))
    return filas


def _por_servidor(clave, puerto):
    import requests
    base = f"http://127.0.0.1:{puerto}/api/predecir"
    print(f"    servidor: {base}")
    filas = []
    for _, r in clave.iterrows():
        ruta = DEMOS / r["archivo"]
        t0 = time.time()
        with open(ruta, "rb") as fh:
            resp = requests.post(base, files={"archivo": (ruta.name, fh)})
        dt = time.time() - t0
        j = resp.json()
        if "prediccion" not in j:
            raise SystemExit(f"{ruta.name}: {j.get('error')}")
        pr = j["prediccion"]
        filas.append(_fila(r, {"clase": pr["clase"],
                               "probabilidad_positiva": pr["probabilidad"],
                               "umbral": pr["umbral"],
                               "margen": pr["margen"]}, dt,
                           (j.get("imagen") or {}).get("origen", "")))
    return filas


def _fila(r, res, dt, origen):
    acierta = (res["clase"] == "AFIB") == (r["clase_real"] == "AFIB")
    return {
        "archivo": r["archivo"],
        "ritmo_real": _nombre_ritmo(r["ritmo_real"]),
        "prediccion": res["clase"],
        "probabilidad": round(res["probabilidad_positiva"], 4),
        "p_clave": r["probabilidad_AFIB"],
        "umbral": round(res["umbral"], 4),
        "margen": round(res["margen"], 4),
        "acierta": bool(acierta),
        "origen": origen,
        "segundos": round(dt, 2),
    }


NOMBRES = {"AFIB": "Fibrilación auricular", "AF": "Aleteo auricular",
           "SR": "Ritmo sinusal", "SB": "Bradicardia sinusal",
           "ST": "Taquicardia sinusal", "SVT": "Taq. supraventricular",
           "AT": "Taquicardia auricular", "SA": "Arritmia sinusal"}


def _nombre_ritmo(c):
    return NOMBRES.get(str(c).strip(), str(c))


if __name__ == "__main__":
    main()
