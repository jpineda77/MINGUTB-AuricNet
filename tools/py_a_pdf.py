"""Convierte uno o varios archivos Python a PDF, como listado para entregar.

El codigo se reproduce **verbatim**: no se reformatea, no se reordena y no se
omite nada. Lo unico que se añade es tipografia -numeros de linea, comentarios
en otro color, cabecera por modulo, indice- para que un listado de miles de
lineas se pueda leer en papel.

Se distingue el comentario del codigo a proposito. En este proyecto los
comentarios no son anotaciones marginales: explican por que se tomo cada
decision, y en un entregable son la parte que el lector va a leer de verdad.

Uso:
    python tools/py_a_pdf.py spyder_run.py -o spyder_run.pdf
    python tools/py_a_pdf.py afdet/*.py -o afdet.pdf --titulo "Paquete afdet"
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import pymupdf

CSS = """
body { font-family: sans-serif; font-size: 8pt; color: #1a1a1a; }
h1 { font-size: 15pt; color: #14243a; margin-bottom: 2pt; }
p.sub { font-size: 9pt; color: #667180; margin-top: 0pt; margin-bottom: 10pt; }

/* Cada linea es un div para conservar los saltos exactos del archivo. */
div.l   { font-family: monospace; font-size: 7.6pt; line-height: 1.28;
          margin: 0pt; }
span.n  { color: #a8b2bd; }                       /* numero de linea */
span.c  { color: #2e7d4f; }                       /* comentario */
span.s  { color: #8a2b2b; }                       /* cadena de texto larga */
span.k  { color: #1a1a1a; }                       /* codigo */
div.cel { font-family: sans-serif; font-size: 10.5pt; color: #14243a;
          margin-top: 12pt; margin-bottom: 3pt; }

/* Modo multi-archivo: cabecera de modulo e indice. */
h2.mod  { font-family: sans-serif; font-size: 13pt; color: #14243a;
          margin-top: 20pt; margin-bottom: 1pt;
          border-bottom: 1px solid #c8d0da; padding-bottom: 3pt; }
p.desc  { font-family: sans-serif; font-size: 8.5pt; color: #667180;
          margin-top: 1pt; margin-bottom: 7pt; }
div.idx { font-family: sans-serif; font-size: 9pt; margin-top: 1.5pt;
          margin-bottom: 1.5pt; }
"""

#: Marca de celda de Spyder: una linea que empieza por `# %%`.
RE_CELDA = re.compile(r"^#\s*%%\s*=*\s*$")
RE_TITULO_CELDA = re.compile(r"^#\s+(CELDA\s+\d+.*)$")

COMILLAS = ('"' * 3, "'" * 3)

#: Marca de comentario de cada lenguaje. El proyecto no es solo Python: la
#: aplicacion web lleva plantilla, hoja de estilos y guion de navegador, y en
#: un anexo tienen el mismo derecho a leerse bien.
COMENTARIOS = {
    ".py": ("#",), ".js": ("//", "/*", "*"), ".css": ("/*", "*"),
    ".html": ("<!--", "-->"), ".htm": ("<!--", "-->"),
}


def _marcas(entrada) -> tuple:
    return COMENTARIOS.get(entrada.suffix.lower(), ("#",))


def _clasificar(lineas: list[str], marcas: tuple = ("#",)) -> list[tuple[str, str]]:
    """Etiqueta cada linea como comentario, cadena o codigo.

    El seguimiento de comillas triples es deliberadamente simple. Basta para
    colorear un listado y evita arrastrar un analizador sintactico completo,
    que para imprimir no aporta nada.
    """
    fuera: list[tuple[str, str]] = []
    en_cadena = False
    delimitador = ""

    for linea in lineas:
        limpia = linea.strip()

        if en_cadena:
            fuera.append(("s", linea))
            if delimitador in limpia:
                en_cadena = False
            continue

        abierta = False
        for d in COMILLAS:
            if limpia.startswith(d) or ("= " + d) in limpia:
                if limpia.count(d) < 2:          # abre y no cierra en la misma linea
                    en_cadena, delimitador = True, d
                fuera.append(("s", linea))
                abierta = True
                break
        if not abierta:
            fuera.append(("c" if limpia.startswith(marcas) else "k", linea))

    return fuera


def _resumen(lineas: list[str]) -> str:
    """Primera linea util del docstring del modulo, para el indice."""
    for i, l in enumerate(lineas[:3]):
        if l.lstrip().startswith(COMILLAS):
            texto = l.strip().strip("\"'")
            if not texto and i + 1 < len(lineas):
                texto = lineas[i + 1].strip()
            return texto.rstrip(".")
    return ""


def _cuerpo(entrada: Path, numerar: bool = True) -> list[str]:
    """Listado de un archivo, como fragmentos HTML."""
    lineas = entrada.read_text(encoding="utf-8").splitlines()
    clasificadas = _clasificar(lineas, _marcas(entrada))
    partes: list[str] = []

    for i, (tipo, texto) in enumerate(clasificadas, start=1):
        # El encabezado de celda de Spyder se saca del listado y se pone como
        # titulo: es lo que permite hojear el documento y localizar una celda.
        m = RE_TITULO_CELDA.match(texto)
        if m and i > 1 and RE_CELDA.match(clasificadas[i - 2][1]):
            partes.append(f'<div class="cel">{html.escape(m.group(1))}</div>')
            continue

        # TODOS los espacios se convierten a espacios duros, no solo los de
        # sangria: el maquetador colapsa los multiples, y en un listado eso
        # rompe la alineacion de las tablas dentro de los comentarios y
        # cualquier separacion intencionada. Un listado que no es verbatim no
        # sirve como anexo de un entregable.
        #
        # El ampersand se escapa DOS veces a proposito. El maquetador de
        # PyMuPDF decodifica las entidades en dos pasadas: con un solo escape,
        # un `&nbsp;` que aparezca *dentro del codigo fuente* se convierte en
        # `&amp;nbsp;`, la primera pasada lo devuelve a `&nbsp;` y la segunda
        # lo transforma en un espacio. El listado quedaria alterado -mostrando
        # `replace(" ", " ")` donde el codigo dice `replace(" ", "&nbsp;")`- y
        # sin ningun aviso. Le pasa a cualquier entidad: `&laquo;`, `&#65;`.
        cuerpo = (html.escape(texto)
                  .replace("&amp;", "&amp;amp;")
                  .replace(" ", "&nbsp;"))
        numero = f'<span class="n">{i:4d}</span>&nbsp;&nbsp;' if numerar else ""
        partes.append(f'<div class="l">{numero}'
                      f'<span class="{tipo}">{cuerpo or "&nbsp;"}</span></div>')

    return partes


#: Anchura de un caracter monoespaciado, en fracciones del tamaño de fuente.
#: Courier y las monoespaciadas equivalentes usan 0,6 em.
ANCHO_CARACTER = 0.60

#: Limites del cuerpo de texto. Por debajo de 5,5 pt el listado deja de ser
#: legible en papel, y llegar ahi significa que el codigo tiene lineas
#: absurdamente largas: mejor avisar que imprimir algo ilegible.
FUENTE_MIN, FUENTE_MAX = 5.5, 7.6


def _hoja(tamano: str, apaisado: bool):
    """Rectangulo de pagina, girado si se pide apaisado."""
    r = pymupdf.paper_rect(tamano)
    return pymupdf.Rect(0, 0, r.height, r.width) if apaisado else r


def _fuente_para(entradas: list[Path], tamano: str, numerar: bool,
                 apaisado: bool = False) -> float:
    """Elige el tamaño de fuente para que la línea más larga entre entera.

    Como los espacios se fuerzan a duros para conservar el listado verbatim,
    las líneas no se parten solas: la que no cabe se **recorta**, y lo hace en
    silencio. Un anexo de código con líneas cortadas es peor que inútil, porque
    parece completo. Se mide la línea más larga y se escala la tipografía.
    """
    maximo = 0
    for e in entradas:
        for l in e.read_text(encoding="utf-8").splitlines():
            maximo = max(maximo, len(l))
    if numerar:
        maximo += 6                      # "1234" mas dos espacios

    # 4 % de holgura. El calculo exacto dejaba la linea mas larga a dos decimas
    # de punto del borde, y ahi cualquier redondeo del maquetador la recorta.
    ancho_util = (_hoja(tamano, apaisado).width - 46 * 2) * 0.96
    tam = ancho_util / (maximo * ANCHO_CARACTER) if maximo else FUENTE_MAX
    return max(FUENTE_MIN, min(FUENTE_MAX, tam))


def _componer(partes: list[str], salida: Path, tamano: str,
              fuente: float = FUENTE_MAX, apaisado: bool = False) -> Path:
    cuerpo = "".join(partes)
    css = CSS.replace("font-size: 7.6pt; line-height: 1.28",
                      f"font-size: {fuente:.2f}pt; line-height: 1.28")
    story = pymupdf.Story(html=f"<html><body>{cuerpo}</body></html>",
                          user_css=css, em=8)
    escritor = pymupdf.DocumentWriter(str(salida))
    pagina = _hoja(tamano, apaisado)
    marco = pagina + (46, 46, -46, -54)

    n = 0
    quedan = True
    while quedan:
        dispositivo = escritor.begin_page(pagina)
        quedan, _ = story.place(marco)
        story.draw(dispositivo)
        escritor.end_page()
        n += 1
        if n > 900:
            raise RuntimeError("Mas de 900 paginas; algo va mal en la maquetacion")
    escritor.close()

    _numerar(salida)
    return salida


def py_a_pdf(entradas, salida: Path, titulo: str | None = None,
             tamano: str = "a4", numerar: bool = True,
             apaisado: bool = False) -> Path:
    """Un archivo, o varios en un solo PDF.

    Con varios se antepone un indice: un anexo de codigo de miles de lineas es
    inservible si hay que hojearlo entero para encontrar un modulo.
    """
    if isinstance(entradas, (str, Path)):
        entradas = [entradas]
    entradas = [Path(e) for e in entradas]
    salida = Path(salida)

    fuente = _fuente_para(entradas, tamano, numerar, apaisado)
    if fuente <= FUENTE_MIN + 0.01:
        print(f"AVISO: hay lineas tan largas que la fuente baja a {fuente:.1f} pt "
              f"y se recortarian. Usa --apaisado, o acorta esas lineas.")

    partes: list[str] = []
    if titulo:
        partes.append(f"<h1>{html.escape(titulo)}</h1>")

    if len(entradas) == 1:
        n = len(entradas[0].read_text(encoding="utf-8").splitlines())
        partes.append(f'<p class="sub">{html.escape(entradas[0].name)} — '
                      f'{n} líneas</p>')
        partes += _cuerpo(entradas[0], numerar)
        return _componer(partes, salida, tamano, fuente, apaisado)

    # --- Indice -----------------------------------------------------------
    total = 0
    partes.append('<p class="sub">Contenido</p>')
    for e in entradas:
        lineas = e.read_text(encoding="utf-8").splitlines()
        total += len(lineas)
        desc = _resumen(lineas)
        fila = (f'<div class="idx">&nbsp;&nbsp;<b>{html.escape(e.name)}</b>'
                f'&nbsp;&nbsp;<span style="color:#8a929c">'
                f'{len(lineas)} líneas</span>')
        if desc:
            fila += f'&nbsp;&nbsp;— {html.escape(desc[:76])}'
        partes.append(fila + "</div>")
    partes.append(f'<p class="sub">{len(entradas)} módulos, '
                  f'{total} líneas en total</p>')

    # --- Un bloque por modulo ---------------------------------------------
    for e in entradas:
        lineas = e.read_text(encoding="utf-8").splitlines()
        desc = _resumen(lineas)
        partes.append(f'<h2 class="mod">{html.escape(e.name)}</h2>')
        partes.append(f'<p class="desc">{len(lineas)} líneas'
                      + (f' — {html.escape(desc)}' if desc else "") + "</p>")
        partes += _cuerpo(e, numerar)

    return _componer(partes, salida, tamano, fuente, apaisado)


def _numerar(pdf: Path) -> None:
    """Estampa 'N de M' al pie. Story no lo hace; se añade despues."""
    doc = pymupdf.open(str(pdf))
    total = doc.page_count
    for i, pagina in enumerate(doc, start=1):
        r = pagina.rect
        pagina.insert_text(pymupdf.Point(r.width / 2 - 24, r.height - 28),
                           f"{i} de {total}", fontname="helv", fontsize=8,
                           color=(0.45, 0.45, 0.45))
    # PyMuPDF no deja reescribir sobre el archivo abierto salvo de forma
    # incremental; se guarda a un temporal y se sustituye.
    temporal = pdf.with_suffix(".tmp.pdf")
    doc.save(str(temporal), deflate=True, garbage=3)
    doc.close()
    temporal.replace(pdf)


def main() -> None:
    p = argparse.ArgumentParser(description="Archivos Python -> PDF (listado).")
    p.add_argument("entradas", type=Path, nargs="+",
                   help="Uno o varios .py. Con varios se genera un índice.")
    p.add_argument("-o", "--salida", type=Path, required=True)
    p.add_argument("--titulo", default=None)
    p.add_argument("--tamano", default="a4")
    p.add_argument("--apaisado", action="store_true",
                   help="Orientación horizontal. Necesaria con líneas muy largas.")
    p.add_argument("--sin-numeros", action="store_true",
                   help="Omite la numeración de líneas.")
    a = p.parse_args()

    ruta = py_a_pdf(a.entradas, a.salida, a.titulo, a.tamano,
                    numerar=not a.sin_numeros, apaisado=a.apaisado)
    doc = pymupdf.open(str(ruta))
    print(f"Escrito {ruta}  —  {doc.page_count} páginas, "
          f"{ruta.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
