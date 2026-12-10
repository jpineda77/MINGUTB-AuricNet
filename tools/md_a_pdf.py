"""Convierte un documento Markdown a PDF, para entregarlo impreso.

Sin dependencias nuevas: `markdown` traduce a HTML y PyMuPDF -que ya estaba
instalado para leer ECG en PDF- maqueta ese HTML en paginas. Es una cadena mas
limitada que pandoc o LaTeX, pero suficiente para un documento tecnico con
tablas, codigo y encabezados, y evita pedirle al lector que instale una cadena
de LaTeX de varios gigabytes solo para releer el informe.

Uso:
    python tools/md_a_pdf.py README.md README.pdf
    python tools/md_a_pdf.py README.md README.pdf --titulo "Informe tecnico"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import markdown
import pymupdf

#: Hoja de estilos. PyMuPDF soporta un subconjunto de CSS: sirven fuente,
#: tamaño, margenes, color y bordes de tabla; no hay flexbox ni posicionamiento.
CSS = """
body { font-family: sans-serif; font-size: 9.5pt; line-height: 1.45; color: #1a1a1a; }

h1 { font-size: 19pt; color: #14243a; margin-top: 18pt; margin-bottom: 8pt; }
h2 { font-size: 14pt; color: #14243a; margin-top: 16pt; margin-bottom: 6pt;
     border-bottom: 1px solid #c8d0da; padding-bottom: 3pt; }
h3 { font-size: 11.5pt; color: #26405f; margin-top: 12pt; margin-bottom: 4pt; }
h4 { font-size: 10pt; color: #3d5a7d; margin-top: 10pt; margin-bottom: 3pt; }

p  { margin-top: 4pt; margin-bottom: 4pt; text-align: justify; }
li { margin-top: 2pt; margin-bottom: 2pt; }

code { font-family: monospace; font-size: 8.5pt; color: #8a2b2b; }
pre  { font-family: monospace; font-size: 8pt; background-color: #f2f4f7;
       color: #1a1a1a; padding: 5pt; margin-top: 5pt; margin-bottom: 5pt; }

table { font-size: 8.5pt; margin-top: 6pt; margin-bottom: 8pt; width: 100%; }
th { background-color: #e8edf3; color: #14243a; text-align: left;
     padding: 3pt; border: 1px solid #c8d0da; }
td { padding: 3pt; border: 1px solid #d8dee6; }

blockquote { color: #4a5568; margin-left: 10pt; }
strong { color: #14243a; }
hr { color: #c8d0da; }
"""


def _preparar(texto: str) -> str:
    """Ajustes al Markdown antes de convertirlo.

    Los enlaces relativos a archivos del repositorio (`afdet/config.py`) no
    llevan a ningun sitio en un PDF: se dejan como texto en monoespaciado, que
    es lo que el lector necesita para localizar el archivo.
    """
    def enlace(m):
        etiqueta, destino = m.group(1), m.group(2)
        if destino.startswith(("http://", "https://", "#")):
            return m.group(0)
        return f"`{destino}`" if etiqueta == destino else f"{etiqueta} (`{destino}`)"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", enlace, texto)


def md_a_pdf(entrada: Path, salida: Path, titulo: str | None = None,
             tamano: str = "a4") -> Path:
    texto = _preparar(entrada.read_text(encoding="utf-8"))
    cuerpo = markdown.markdown(
        texto, extensions=["tables", "fenced_code", "sane_lists"])

    if titulo:
        cuerpo = f"<h1>{titulo}</h1>\n{cuerpo}"

    story = pymupdf.Story(html=f"<html><body>{cuerpo}</body></html>",
                          user_css=CSS, em=10)
    escritor = pymupdf.DocumentWriter(str(salida))
    pagina = pymupdf.paper_rect(tamano)
    marco = pagina + (56, 56, -56, -64)      # margenes en puntos

    n = 0
    quedan = True
    while quedan:
        dispositivo = escritor.begin_page(pagina)
        quedan, _ = story.place(marco)
        story.draw(dispositivo)
        escritor.end_page()
        n += 1
        if n > 400:                          # cortafuegos ante un bucle infinito
            raise RuntimeError("Mas de 400 paginas; algo va mal en la maquetacion")
    escritor.close()

    _numerar(salida, tamano)
    return salida


def _numerar(pdf: Path, tamano: str) -> None:
    """Estampa 'pagina N de M' al pie. Story no lo hace, se añade despues."""
    doc = pymupdf.open(str(pdf))
    total = doc.page_count
    for i, pagina in enumerate(doc, start=1):
        r = pagina.rect
        pagina.insert_text(
            pymupdf.Point(r.width / 2 - 30, r.height - 32),
            f"{i} de {total}", fontname="helv", fontsize=8,
            color=(0.45, 0.45, 0.45))
    # PyMuPDF no deja reescribir sobre el archivo abierto salvo de forma
    # incremental; se guarda a un temporal y se sustituye.
    temporal = pdf.with_suffix(".tmp.pdf")
    doc.save(str(temporal), deflate=True, garbage=3)
    doc.close()
    temporal.replace(pdf)


def main() -> None:
    p = argparse.ArgumentParser(description="Markdown -> PDF.")
    p.add_argument("entrada", type=Path)
    p.add_argument("salida", type=Path)
    p.add_argument("--titulo", default=None,
                   help="Titulo que se antepone al documento.")
    p.add_argument("--tamano", default="a4", help="a4, letter...")
    a = p.parse_args()

    ruta = md_a_pdf(a.entrada, a.salida, a.titulo, a.tamano)
    doc = pymupdf.open(str(ruta))
    print(f"Escrito {ruta}  —  {doc.page_count} páginas, "
          f"{ruta.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
