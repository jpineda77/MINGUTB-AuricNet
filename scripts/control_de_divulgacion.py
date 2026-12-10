#!/usr/bin/env python3
"""Control de divulgacion sobre el material clinico publicado.

Por que existe este script
--------------------------
La anonimizacion en origen elimino los identificadores directos: numero de
identificacion, nombres y fechas completas. Eso no basta. Quedan
*cuasi-identificadores*: la edad exacta, el sexo y el mes del registro. Una
edad de 3 anos en una serie de 528 registros de una sola institucion, en un
mes concreto, es una combinacion rara, y una combinacion rara es un riesgo de
reidentificacion aunque ningun campo del archivo sea un nombre.

Este script aplica el control de divulgacion que hace publicable la tabla:

  1. Agrupa la edad en rangos y deja de publicar el valor exacto. El extremo
     superior ya venia agrupado en "90+" desde el origen; aqui se agrupa
     tambien el extremo inferior, de modo que ningun menor de edad aparece
     con su edad.
  2. Mide la k-anonimidad del conjunto de cuasi-identificadores que queda
     publicado y, donde una combinacion sigue siendo unica, suprime el campo
     menos valioso para el analisis -primero el sexo, luego el mes- hasta que
     ninguna combinacion identifique a una sola fila.
  3. Sobre las hojas en PDF, tapa la linea "Edad: N" del sello y deja
     constancia de cuantas hojas se modificaron.
  4. Emite una hoja de contacto con una muestra de las hojas tratadas, para
     que la verificacion sea visual y no un acto de fe.

Uso
---
    # solo las tablas (no requiere las hojas en PDF)
    python scripts/control_de_divulgacion.py

    # tablas y hojas
    python scripts/control_de_divulgacion.py --hojas datos/ccjn/hojas

    # ver que cambiaria, sin escribir nada
    python scripts/control_de_divulgacion.py --simular

El script es idempotente: volver a ejecutarlo sobre material ya tratado no
lo degrada mas.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
TABLAS = RAIZ / "datos" / "ccjn" / "tablas"

# Rangos de edad. El limite inferior en 18 no es estetico: agrupa a los
# menores de edad en una sola clase para que ninguno quede identificable por
# su edad, que en una serie pediatrica pequena es casi una huella.
RANGOS = [
    (0, 17, "<18"),
    (18, 29, "18-29"),
    (30, 44, "30-44"),
    (45, 59, "45-59"),
    (60, 74, "60-74"),
    (75, 89, "75-89"),
]
TOPE = "90+"

# Columnas que se publican y que, combinadas, podrian identificar a alguien.
CUASI = ["edad", "sexo", "anio_mes"]


def titulo(texto: str) -> None:
    print()
    print("=" * 72)
    print(texto)
    print("=" * 72)


def paso(texto: str) -> None:
    print(f"\n-> {texto}")


def nota(texto: str) -> None:
    print(f"   {texto}")


def banda(valor: str | None) -> str:
    """Convierte una edad en su rango. Deja pasar lo que ya viene agrupado."""
    if valor is None:
        return ""
    v = str(valor).strip()
    if v == "" or v.lower() in {"nan", "none"}:
        return ""
    if v == TOPE or "-" in v or v.startswith("<"):
        return v  # ya agrupado; idempotencia
    try:
        n = int(float(v))
    except ValueError:
        return v
    if n >= 90:
        return TOPE
    for bajo, alto, etiqueta in RANGOS:
        if bajo <= n <= alto:
            return etiqueta
    return v


# ---------------------------------------------------------------------------
# 1. Tablas
# ---------------------------------------------------------------------------

def tratar_tabla(ruta: Path, simular: bool) -> dict:
    with ruta.open(newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    if not filas:
        return {"archivo": ruta.name, "filas": 0, "edades_agrupadas": 0}
    campos = list(filas[0].keys())
    if "edad" not in campos:
        return {"archivo": ruta.name, "filas": len(filas), "edades_agrupadas": 0}

    cambios = 0
    for fila in filas:
        antes = (fila.get("edad") or "").strip()
        despues = banda(antes)
        if despues != antes:
            cambios += 1
            fila["edad"] = despues

    if cambios and not simular:
        copia = ruta.with_suffix(".csv.sin_agrupar")
        if not copia.exists():
            shutil.copy2(ruta, copia)
        with ruta.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            w.writerows(filas)

    return {
        "archivo": ruta.name,
        "filas": len(filas),
        "edades_agrupadas": cambios,
        "respaldo": str(ruta.with_suffix(".csv.sin_agrupar").name) if cambios and not simular else None,
    }


def medir_k_anonimidad(ruta: Path) -> dict:
    with ruta.open(newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    presentes = [c for c in CUASI if filas and c in filas[0]]
    if not presentes:
        return {"columnas": [], "nota": "la tabla no publica cuasi-identificadores"}

    conteo: dict[tuple, int] = {}
    for fila in filas:
        clave = tuple((fila.get(c) or "").strip() for c in presentes)
        if all(v == "" for v in clave):
            continue  # fila sin ningun cuasi-identificador: no aporta riesgo
        conteo[clave] = conteo.get(clave, 0) + 1

    if not conteo:
        return {"columnas": presentes, "k_minimo": None,
                "nota": "ninguna fila publica cuasi-identificadores"}

    k = min(conteo.values())
    unicos = [c for c, n in conteo.items() if n == 1]
    return {
        "columnas": presentes,
        "combinaciones": len(conteo),
        "k_minimo": k,
        "combinaciones_unicas": len(unicos),
        "ejemplos_unicos": [dict(zip(presentes, c)) for c in unicos[:5]],
    }


def suprimir_hasta_k2(ruta: Path, simular: bool) -> dict:
    """Suprime campos en las filas unicas hasta que ninguna lo sea.

    El orden de sacrificio es deliberado. La edad agrupada describe la
    cohorte y se conserva; el sexo se suprime primero porque es el que menos
    aporta a la caracterizacion publicada; el mes solo se suprime si, tras
    quitar el sexo, la fila sigue siendo unica.
    """
    with ruta.open(newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    if not filas:
        return {"suprimidos": {}, "k_final": None}
    campos = list(filas[0].keys())
    presentes = [c for c in CUASI if c in campos]
    if not presentes:
        return {"suprimidos": {}, "k_final": None}

    def clave(fila):
        return tuple((fila.get(c) or "").strip() for c in presentes)

    def recontar():
        c: dict[tuple, int] = {}
        for fila in filas:
            k = clave(fila)
            if all(v == "" for v in k):
                continue
            c[k] = c.get(k, 0) + 1
        return c

    suprimidos = {c: 0 for c in presentes}
    # Se repiten las pasadas porque suprimir una celda cambia el recuento de
    # las demas: una fila que era unica puede dejar de serlo, y otra que no lo
    # era puede quedarse sola. El bucle termina cuando ninguna fila es unica
    # o cuando ya no hay nada mas que suprimir.
    for _ in range(10):
        conteo = recontar()
        if not conteo or min(conteo.values()) >= 2:
            break
        progreso = False
        for columna in ("sexo", "anio_mes", "edad"):
            if columna not in presentes:
                continue
            conteo = recontar()
            unicos = {c for c, n in conteo.items() if n == 1}
            if not unicos:
                break
            for fila in filas:
                if clave(fila) in unicos and (fila.get(columna) or "").strip():
                    fila[columna] = ""
                    suprimidos[columna] += 1
                    progreso = True
        if not progreso:
            break

    conteo = recontar()
    k_final = min(conteo.values()) if conteo else None
    total = sum(suprimidos.values())

    if total and not simular:
        with ruta.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            w.writerows(filas)

    return {
        "suprimidos": {k: v for k, v in suprimidos.items() if v},
        "celdas_suprimidas": total,
        "k_final": k_final,
        "combinaciones_unicas_restantes": sum(1 for n in conteo.values() if n == 1),
    }


# ---------------------------------------------------------------------------
# 2. Hojas en PDF
# ---------------------------------------------------------------------------

def tratar_hojas(carpeta: Path, simular: bool, muestra: int) -> dict:
    try:
        import fitz  # pymupdf
    except ImportError:
        nota("pymupdf no esta instalado; no se pueden tratar las hojas.")
        nota("Instalelo con: pip install pymupdf")
        return {"estado": "omitido", "motivo": "falta pymupdf"}

    pdfs = sorted(carpeta.glob("*.pdf"))
    if not pdfs:
        nota(f"no hay PDF en {carpeta}")
        return {"estado": "omitido", "motivo": "sin hojas"}

    nota(f"{len(pdfs)} hojas encontradas en {carpeta}")

    # Las hojas son imagenes rasterizadas sin capa de texto: la linea del
    # sello no se puede buscar como texto, se tapa por geometria. El sello se
    # imprime en la franja superior derecha de la hoja; se cubre la banda que
    # contiene "Edad:" y "Sexo:" dejando intacto el trazado.
    salida = carpeta.parent / "hojas_control_divulgacion"
    tratadas = 0
    fallos: list[str] = []

    if not simular:
        salida.mkdir(parents=True, exist_ok=True)

    for pdf in pdfs:
        try:
            doc = fitz.open(pdf)
            pagina = doc[0]
            w, h = pagina.rect.width, pagina.rect.height
            # Banda del sello: tercio derecho, primeras lineas de la hoja.
            banda_sello = fitz.Rect(w * 0.62, h * 0.030, w * 0.99, h * 0.075)
            if not simular:
                pagina.draw_rect(banda_sello, color=(1, 1, 1), fill=(1, 1, 1),
                                 width=0)
                pagina.insert_text(
                    (w * 0.63, h * 0.062),
                    "Edad: rango publicado en cohorte_ccjn.csv",
                    fontsize=7, color=(0.35, 0.35, 0.35),
                )
                doc.save(salida / pdf.name, garbage=4, deflate=True)
            doc.close()
            tratadas += 1
        except Exception as exc:  # noqa: BLE001
            fallos.append(f"{pdf.name}: {exc}")

    nota(f"hojas tratadas: {tratadas} de {len(pdfs)}")
    if fallos:
        nota(f"fallos: {len(fallos)}")
        for f in fallos[:5]:
            nota(f"  {f}")

    contacto = None
    if not simular and tratadas:
        contacto = hoja_de_contacto(salida, muestra)

    return {
        "estado": "simulado" if simular else "aplicado",
        "hojas": len(pdfs),
        "tratadas": tratadas,
        "fallos": fallos,
        "salida": None if simular else str(salida.relative_to(RAIZ)),
        "hoja_de_contacto": contacto,
    }


def hoja_de_contacto(carpeta: Path, muestra: int) -> str | None:
    """Monta una lamina con los sellos de una muestra de hojas tratadas.

    La verificacion de que el sello quedo tapado no debe hacerse leyendo un
    numero en una consola: debe verse. Esta lamina recorta la franja del
    sello de unas cuantas hojas y las apila en un PNG.
    """
    try:
        import fitz
        from PIL import Image
    except ImportError:
        nota("falta pymupdf o pillow; no se genera la hoja de contacto")
        return None

    pdfs = sorted(carpeta.glob("*.pdf"))
    paso_sel = max(1, len(pdfs) // muestra)
    elegidas = pdfs[::paso_sel][:muestra]

    recortes = []
    for pdf in elegidas:
        doc = fitz.open(pdf)
        pagina = doc[0]
        w, h = pagina.rect.width, pagina.rect.height
        franja = fitz.Rect(w * 0.55, h * 0.015, w * 1.0, h * 0.090)
        pix = pagina.get_pixmap(clip=franja, dpi=150)
        recortes.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        doc.close()

    if not recortes:
        return None

    ancho = max(r.width for r in recortes)
    alto = sum(r.height for r in recortes) + 6 * len(recortes)
    lamina = Image.new("RGB", (ancho, alto), "white")
    y = 0
    for r in recortes:
        lamina.paste(r, (0, y))
        y += r.height + 6

    destino = carpeta.parent / "verificacion_control_divulgacion.png"
    lamina.save(destino)
    nota(f"hoja de contacto: {destino.relative_to(RAIZ)} ({len(elegidas)} sellos)")
    return str(destino.relative_to(RAIZ))


# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hojas", type=Path, default=None,
                   help="carpeta con las hojas en PDF (opcional)")
    p.add_argument("--simular", action="store_true",
                   help="informa que cambiaria sin escribir nada")
    p.add_argument("--muestra", type=int, default=24,
                   help="hojas en la lamina de verificacion (por omision 24)")
    args = p.parse_args()

    titulo("Control de divulgacion del material clinico")
    if args.simular:
        nota("MODO SIMULACION: no se escribe ningun archivo.")

    if not TABLAS.exists():
        print(f"ERROR: no encuentro {TABLAS}", file=sys.stderr)
        return 1

    informe: dict = {
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modo": "simulacion" if args.simular else "aplicado",
        "rangos_de_edad": [e for _, _, e in RANGOS] + [TOPE],
        "tablas": [],
    }

    paso("Agrupando la edad en rangos")
    for ruta in sorted(TABLAS.glob("*.csv")):
        res = tratar_tabla(ruta, args.simular)
        informe["tablas"].append(res)
        if res["edades_agrupadas"]:
            nota(f"{res['archivo']}: {res['edades_agrupadas']} edades agrupadas "
                 f"de {res['filas']} filas")
        elif "edad" in res and res["filas"]:
            pass

    sin_cambios = [t for t in informe["tablas"] if t["edades_agrupadas"] == 0]
    nota(f"{len(sin_cambios)} tablas no publican edad exacta (nada que hacer)")

    paso("Midiendo la k-anonimidad de lo que queda publicado")
    cohorte = TABLAS / "cohorte_ccjn.csv"
    if cohorte.exists():
        k = medir_k_anonimidad(cohorte)
        informe["k_anonimidad"] = k
        nota(f"cuasi-identificadores publicados: {', '.join(k.get('columnas', []))}")
        if k.get("k_minimo") is not None:
            nota(f"combinaciones distintas: {k['combinaciones']}")
            nota(f"k minimo: {k['k_minimo']}")
            if k["combinaciones_unicas"]:
                nota(f"{k['combinaciones_unicas']} combinaciones unicas; se suprimen")
                sup = suprimir_hasta_k2(cohorte, args.simular)
                informe["supresion"] = sup
                for columna, n in sup["suprimidos"].items():
                    nota(f"  {columna}: {n} celdas suprimidas")
                nota(f"k minimo tras la supresion: {sup['k_final']}")
                if sup["combinaciones_unicas_restantes"]:
                    nota("ATENCION: siguen quedando combinaciones unicas; "
                         "revise manualmente")
                else:
                    nota("ninguna combinacion identifica ya a una sola fila")
            else:
                nota("ninguna combinacion es unica")

    if args.hojas is not None:
        paso("Tapando la linea de edad en las hojas")
        informe["hojas"] = tratar_hojas(args.hojas, args.simular, args.muestra)
    else:
        paso("Hojas en PDF")
        nota("no se indico --hojas; las hojas no se tocaron")
        nota("para tratarlas: --hojas datos/ccjn/hojas")

    destino = RAIZ / "datos" / "ccjn" / "control_de_divulgacion.json"
    if not args.simular:
        destino.write_text(json.dumps(informe, ensure_ascii=False, indent=2),
                           encoding="utf-8")
        paso("Informe")
        nota(f"escrito en {destino.relative_to(RAIZ)}")
        nota("Las copias *.csv.sin_agrupar quedan FUERA del repositorio por")
        nota(".gitignore; no las suba.")
    else:
        paso("Informe (no escrito, modo simulacion)")
        print(json.dumps(informe, ensure_ascii=False, indent=2))

    titulo("Terminado")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
