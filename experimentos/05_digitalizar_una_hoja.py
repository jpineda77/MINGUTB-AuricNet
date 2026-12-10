"""Experimento 5 — Digitalizar una hoja de ECG impresa.

Toma un PDF o una imagen de un electrocardiograma impreso, recupera la
señal, dice por qué vía lo hizo y con qué confianza, y guarda la
previsualización con la traza extraída superpuesta sobre el original.

Es el experimento que demuestra el límite del papel: un formato 3x4 no
contiene diez segundos de las doce derivaciones.

    python experimentos/05_digitalizar_una_hoja.py
    python experimentos/05_digitalizar_una_hoja.py --archivo datos/demos/ecg_16.pdf
    python experimentos/05_digitalizar_una_hoja.py --generar-desde-csv
"""
import argparse
import base64
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _comun import (DATOS, FS, SALIDA, esperado, guardar_figura, leer_csv_ecg,
                    nota, paso, ruta_ejemplo, titulo)
from afdet.config import LEAD_NAMES
from afdet.features import detect_r_peaks, hrv_features

NAVY, ROJO = "#2C4293", "#D03B3B"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archivo", type=Path, default=None,
                    help="PDF o imagen de un ECG impreso")
    ap.add_argument("--generar-desde-csv", action="store_true",
                    help="Renderiza un registro de ejemplo como hoja y lo "
                         "vuelve a digitalizar: el experimento de ida y vuelta")
    a = ap.parse_args()

    titulo("EXPERIMENTO 5 — Digitalizar una hoja impresa")

    try:
        from afdet.image_io import read_ecg_document
    except ImportError as exc:
        raise SystemExit(
            f"Falta una dependencia de digitalización ({exc}).\n"
            f"Instala:  pip install pymupdf scikit-image pillow")

    original = None
    if a.generar_desde_csv:
        paso(0, "Generar la hoja a partir de un registro conocido")
        ruta_csv = ruta_ejemplo("afib")
        original = leer_csv_ecg(ruta_csv)
        destino = SALIDA / "05_hoja_generada.pdf"
        _renderizar(ruta_csv, destino)
        archivo = destino
        print(f"    Hoja generada en  salidas/{destino.name}")
        nota("Ahora se vuelve a leer. Como conocemos la señal original, "
             "podemos medir exactamente cuánto se pierde en el recorrido.")
    else:
        archivo = a.archivo or (DATOS / "demos" / "ecg_04.pdf")
        if not archivo.exists():
            raise SystemExit(
                f"No encuentro {archivo}.\n"
                f"Usa --archivo con un PDF o una imagen, o "
                f"--generar-desde-csv para crear una hoja de prueba.")

    paso(1, f"Leer {archivo.name}")
    datos = archivo.read_bytes()
    print(f"    Tamaño  {len(datos) / 1024:.0f} kB")
    r = read_ecg_document(datos)

    paso(2, "Qué dice el digitalizador")
    print(f"    Vía empleada             {r.origen}")
    print(f"    Formato detectado        {r.layout}")
    print(f"    Escala                   {r.px_por_mm:.2f} px/mm")
    print(f"    Confianza                {r.confianza}")
    print(f"    Tira de ritmo            {r.tira_ritmo or 'no detectada'}")
    print(f"    Tiempo continuo real     {r.duracion_util_s:.1f} s")
    print(f"    Derivaciones extraídas   {len(r.derivaciones_extraidas)}")
    print(f"    Derivaciones ausentes    "
          f"{', '.join(r.derivaciones_ausentes) or 'ninguna'}")
    esperado("Si el PDF viene de un equipo o de un visor clínico, la vía "
             "debería ser «pdf_vectorial» y la confianza «alta»: en esa vía "
             "la escala es exacta (72/25,4 = 2,835 px/mm) y no hay "
             "cuadrícula que detectar.")

    paso(3, "Segundos reales por derivación")
    seg = r.segundos_por_derivacion
    grupos = {}
    for der, s in seg.items():
        grupos.setdefault(round(float(s), 1), []).append(der)
    for s in sorted(grupos, reverse=True):
        ders = grupos[s]
        print(f"    {s:>5.1f} s  ->  {len(ders):>2} derivación(es): "
              f"{', '.join(ders)}")
    esperado("Aquí está el límite del papel. En un formato 3x4 solo la tira "
             "de ritmo tiene los diez segundos; las otras once tienen 2,5 s "
             "y se repiten hasta llenar la ventana del modelo. Esa repetición "
             "introduce una periodicidad artificial, y por eso la herramienta "
             "usa el modelo de derivación II para toda entrada en papel.")

    paso(4, "Avisos que emite")
    for i, av in enumerate(r.avisos, start=1):
        for linea in _trozos(av, 66):
            print(f"    {linea}" if i else linea)
        print()

    paso(5, "La señal recuperada")
    x = r.signal.astype(np.float64)
    picos = detect_r_peaks(x, FS)
    v = hrv_features(x, FS)
    print(f"    Forma                {x.shape}")
    print(f"    Picos R detectados   {len(picos)}")
    print(f"    Frecuencia           {v[1]:.1f} lpm")
    print(f"    RR medio             {v[2]:.1f} ms")
    print(f"    SDNN                 {v[3]:.1f} ms")
    print(f"    pNN50                {v[5]:.3f}")

    if original is not None:
        paso(6, "Cuánto se perdió en el recorrido")
        ii_orig = original[1][:x.shape[1]]
        ii_dig = x[1][:len(ii_orig)]
        c = np.corrcoef(ii_orig, ii_dig)[0, 1]
        vo = hrv_features(original, FS)
        print(f"    Correlación de la derivación II   {c:.4f}")
        print(f"    {'descriptor':<20} {'original':>10} {'papel':>10} {'dif':>9}")
        for d, i in (("frecuencia (lpm)", 1), ("RR medio (ms)", 2),
                     ("SDNN (ms)", 3), ("pNN50", 5)):
            print(f"    {d:<20} {vo[i]:>10.3f} {v[i]:>10.3f} "
                  f"{v[i] - vo[i]:>9.3f}")
        esperado("Por la vía vectorial la correlación suele pasar de 0,99. "
                 "Lo que se degrada no es la forma de la señal: es que el "
                 "papel no contiene la información de las once derivaciones "
                 "restantes.")

    paso(7, "Previsualización y trazado recuperado")
    if r.preview_png_b64:
        p = SALIDA / f"05_previsualizacion_{archivo.stem}.png"
        p.write_bytes(base64.b64decode(r.preview_png_b64))
        print(f"    Previsualización en  salidas/{p.name}")
        nota("Ábrela. La línea azul es lo que el sistema leyó del papel. Si "
             "se aparta del trazado impreso, salta a una línea de la "
             "cuadrícula o pierde algún tramo, la clasificación no vale. "
             "Esta imagen es la pieza de seguridad de toda la vía de papel.")

    t = np.arange(x.shape[1]) / FS
    fig, ejes = plt.subplots(4, 1, figsize=(11, 7), sharex=True)
    for ax, k in zip(ejes, [0, 1, 6, 11]):
        ax.plot(t, x[k], color=NAVY, lw=0.8)
        if k == 1:
            for p_ in picos:
                ax.axvline(p_ / FS, color=ROJO, lw=0.8, alpha=0.7)
        ax.set_ylabel(LEAD_NAMES[k], rotation=0, ha="right", va="center")
        ax.grid(alpha=0.18, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ejes[-1].set_xlabel("tiempo (s)")
    fig.suptitle(f"Señal recuperada de {archivo.name} "
                 f"(vía {r.origen}; marcas rojas = picos R en II)", fontsize=10)
    fig.tight_layout()
    guardar_figura(fig, f"05_recuperada_{archivo.stem}.png")
    plt.close(fig)

    nota("")
    nota("Cosas que vale la pena probar:")
    nota("  --archivo datos/demos/ecg_16.pdf   un aleteo auricular; mira las")
    nota("                                     ondas F en dientes de sierra")
    nota("  --generar-desde-csv                el recorrido completo, con la")
    nota("                                     señal original como referencia")
    nota("")
    nota("Siguiente:  python experimentos/06_clasificar_un_registro.py")


def _renderizar(ruta_csv, destino):
    import subprocess
    import sys
    raiz = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, str(raiz / "tools" / "ecg_a_imagen.py"),
                    str(ruta_csv), str(destino)], check=True)


def _trozos(texto, ancho):
    palabras, linea, out = texto.split(), "", []
    for p in palabras:
        if len(linea) + len(p) + 1 > ancho:
            out.append(linea); linea = p
        else:
            linea = f"{linea} {p}".strip()
    if linea:
        out.append(linea)
    return out


if __name__ == "__main__":
    main()
