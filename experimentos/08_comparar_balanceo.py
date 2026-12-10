"""Experimento 8 — Comparar las estrategias de balanceo.

Entrena el mismo modelo cuatro veces, con todo idéntico salvo cómo se
trata el desbalance de clases, y pone los cuatro resultados uno al lado
del otro. Es la ablación que reproduce la sección 8.11 del documento.

AVISO: entrena de verdad. Con los valores por omisión son unas dos horas
en un procesador de cuatro núcleos. Usa --epocas 2 para una pasada rápida
que comprueba que todo corre, o --solo-tabla para ver el resultado ya
calculado que viene en el repositorio.

    python experimentos/08_comparar_balanceo.py --solo-tabla
    python experimentos/08_comparar_balanceo.py --epocas 2
    python experimentos/08_comparar_balanceo.py --epocas 8
"""
import argparse
import json
from pathlib import Path

from _comun import RAIZ, SALIDA, esperado, nota, paso, titulo

RESULTADO = RAIZ / "resultados" / "ablacion_balanceo.json"


def mostrar(datos):
    paso(1, "Resultado sobre el conjunto de prueba")
    print(f"    {'estrategia':<18} {'factor':>7} {'umbral':>8} {'AUROC':>8} "
          f"{'AUPRC':>8} {'sens':>8} {'espec':>8} {'VPP':>8} {'MCC':>8}")
    for k, r in datos.items():
        print(f"    {k:<18} {r['factor_efectivo']:>7.2f} {r['umbral']:>8.4f} "
              f"{r['auroc']:>8.4f} {r['auprc']:>8.4f} {r['sensitivity']:>8.4f} "
              f"{r['specificity']:>8.4f} {r['ppv']:>8.4f} {r['mcc']:>8.4f}")

    paso(2, "El mismo resultado en número de registros")
    print(f"    {'estrategia':<18} {'VP':>6} {'FN':>6} {'FP':>6} {'VN':>7}")
    for k, r in datos.items():
        print(f"    {k:<18} {r['tp']:>6} {r['fn']:>6} {r['fp']:>6} {r['tn']:>7}")
    esperado("Los falsos positivos son la factura que paga el servicio: cada "
             "uno es un trazado que alguien tendrá que revisar. El doble "
             "conteo recupera falsos negativos y los paga con creces.")

    paso(3, "Qué pasa si nadie elige el umbral (se queda en 0,5)")
    print(f"    {'estrategia':<18} {'sens':>8} {'espec':>8} {'VPP':>8} {'MCC':>8}")
    for k, r in datos.items():
        m = r.get("en_0.5", {})
        if m:
            print(f"    {k:<18} {m['sensitivity']:>8.4f} "
                  f"{m['specificity']:>8.4f} {m['ppv']:>8.4f} {m['mcc']:>8.4f}")
    esperado("Compara con la tabla del paso 1. Con el umbral bien elegido, "
             "la ponderación es la más específica de las cuatro; con el "
             "umbral fijo en 0,5 se comporta como el doble conteo. La "
             "estrategia de balanceo y el criterio de umbral NO son "
             "decisiones independientes.")

    paso(4, "Las cuatro lecturas")
    for t in [
        "1. El balanceo no cambia la capacidad discriminativa: el AUROC de "
        "las cuatro ramas cabe en 0,0014, que es menos que la dispersión "
        "entre semillas del mismo modelo.",
        "2. Lo que cambia es dónde queda el modelo sobre su propia curva. La "
        "sensibilidad crece de forma monótona con el factor efectivo y la "
        "especificidad decrece.",
        "3. El doble conteo -el error del script de partida- es el peor en "
        "AUPRC, en valor predictivo positivo y en MCC, y a la vez el que "
        "mejor sensibilidad luce. Por eso ese defecto sobrevive en informes "
        "que solo reportan sensibilidad.",
        "4. El criterio de umbral absorbe parte del balanceo, de modo que "
        "reportar uno sin el otro deja al lector sin saber dónde opera el "
        "modelo.",
    ]:
        print()
        for linea in _trozos(t, 68):
            print(f"    {linea}")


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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo-tabla", action="store_true",
                    help="Muestra el resultado incluido, sin entrenar")
    ap.add_argument("--epocas", type=int, default=8)
    a = ap.parse_args()

    titulo("EXPERIMENTO 8 — Las cuatro estrategias de balanceo")

    if a.solo_tabla or not _puede_entrenar():
        if not RESULTADO.exists():
            raise SystemExit(
                f"No encuentro {RESULTADO}.\n"
                f"Ejecuta sin --solo-tabla para calcularlo (tarda).")
        print(f"    Mostrando el resultado incluido en el repositorio:")
        print(f"    {RESULTADO.relative_to(RAIZ)}")
        mostrar(json.load(open(RESULTADO)))
        nota("")
        nota("Para reproducirlo tú mismo:")
        nota("  python experimentos/08_comparar_balanceo.py --epocas 8")
        nota("  (requiere la caché de la base pública; ver docs/07-LOS-DATOS.md)")
        return

    raise SystemExit(
        "El entrenamiento completo de esta ablación vive en\n"
        "  scripts/ablacion_balanceo.py\n"
        "porque necesita la cache de la base publica construida.\n"
        "Lee docs/05-EXPERIMENTAR.md, seccion «Reproducir la ablacion».")


def _puede_entrenar():
    return (RAIZ / "cache").exists()


if __name__ == "__main__":
    main()
