# -*- coding: utf-8 -*-
"""Anonimizacion de los ECG en PDF de la Clinica Cardiovascular Jesus de Nazareth.

QUE PROBLEMA RESUELVE
---------------------
Los PDF que entrega el electrocardiografo Mindray son datos de salud plenamente
identificables por dos vias a la vez:

  1. El nombre del archivo es el documento de identidad del paciente.
  2. La cabecera de la hoja trae quemados el documento, el nombre completo, la
     edad, el sexo y la fecha y hora exacta de la toma.

Este script produce una copia utilizable en investigacion y deja la tabla de
correspondencia separada, para que la reidentificacion siga siendo posible
dentro de la institucion pero imposible fuera de ella.

POR QUE SE REHACE LA PAGINA EN LUGAR DE TAPARLA
-----------------------------------------------
Dibujar un rectangulo blanco sobre el PDF no elimina nada: la imagen JPEG
original sigue incrustada en el archivo y se extrae con dos lineas de pymupdf.
Aqui la pagina se **rasteriza de nuevo**, la redaccion se quema sobre los
pixeles y se escribe un archivo nuevo sin rastro del original ni metadatos.

QUE SE CONSERVA Y POR QUE
-------------------------
Se conservan el trazado completo, la calibracion del pie (25 mm/s, 10 mm/mV,
filtros), las mediciones del equipo (frecuencia ventricular, PR, QRS, QT/QTc,
ejes) y la interpretacion automatica. Todo eso es informacion clinica del
registro, no del paciente, y es justamente lo que convierte esta cohorte en
utilizable: la interpretacion del equipo sirve de preetiqueta para que el
cardiologo confirme en vez de anotar desde cero.

Edad y sexo se extraen a la tabla de cohorte y se vuelven a estampar en la
hoja: son variables clinicas relevantes y no identifican por si solas. Las
edades de 90 anos o mas se agrupan como "90+", que es la practica habitual
porque a esas edades la edad exacta si acota mucho a la persona.

De la fecha solo sobrevive el mes y el ano en la tabla; el orden de los
registros de un mismo paciente se conserva en un indice. La fecha y hora exacta
es un cuasiidentificador: cruzada con el registro de admisiones senala a una
persona concreta.

LA REDACCION ES FIJA, NO DEPENDE DEL OCR
----------------------------------------
Los dos rectangulos que se borran estan fijados en coordenadas de pagina,
verificados sobre la plantilla del equipo. El OCR se usa solo para *leer* edad,
sexo, mediciones e interpretacion. Si el OCR falla, el registro pierde esos
campos pero la anonimizacion se aplica igual. Al reves seria inaceptable.

USO
---
    python tools/anonimizar_ccjn.py \
        --entrada "../ECG PDF CLINICA CARDIOVASCULAR JESUS DE NAZARETH" \
        --salida  "../ccjn_anonimizado" \
        --llave   "../ccjn_LLAVE_NO_DISTRIBUIR"

    # prueba sobre 10 archivos antes de lanzar los 528
    python tools/anonimizar_ccjn.py ... --limite 10
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path

import pymupdf
from PIL import Image

try:
    import pytesseract
    HAY_OCR = True
except Exception:                                    # pragma: no cover
    HAY_OCR = False


# --------------------------------------------------------------------------
# Geometria de la plantilla Mindray (pagina de 792 x 612 pt, apaisada)
# --------------------------------------------------------------------------
# Verificado sobre la plantilla: la columna de mediciones empieza en x = 249 pt
# y la de interpretacion en x = 394 pt, asi que cortar en 236 deja margen.

#: Bloque de identificacion: documento, nombre, edad y sexo.
RECT_IDENTIFICACION = pymupdf.Rect(0, 16, 236, 82)

#: Fecha y hora de la toma, arriba al centro. Se extiende hasta x=388 porque la
#: hora se imprime a continuacion de la fecha y con un rectangulo corto queda a
#: la vista un fragmento como "8:15". Por debajo de y=48 empieza la columna de
#: mediciones (y=53) y a partir de x=394 la de interpretacion: ambas se respetan.
RECT_FECHA_HORA = pymupdf.Rect(226, 16, 388, 48)

#: Regiones de lectura (no de borrado), para recuperar los campos utiles.
REGIONES_LECTURA = {
    # Una sola region para todo el bloque: en franjas de 18 pt de alto el OCR
    # pierde la linea base y falla en la mayoria de los archivos. Se lee ancha y
    # a 200 ppp —no a 400— porque este bloque es texto pequeno y muy junto: a
    # mas resolucion tesseract parte las lineas y se come la de "Sexo".
    # Ampliar la REGION DE LECTURA no amplia la de borrado, que sigue siendo
    # RECT_IDENTIFICACION.
    "identificacion": pymupdf.Rect(0, 12, 330, 95),
    "fecha":          pymupdf.Rect(226, 18, 388, 46),
    "mediciones":     pymupdf.Rect(245, 45, 400, 115),
    "interpretacion": pymupdf.Rect(392, 18, 792, 115),
}

PAGINA_ANCHO, PAGINA_ALTO = 792.0, 612.0


# --------------------------------------------------------------------------
# Registro de la cohorte
# --------------------------------------------------------------------------

@dataclass
class Registro:
    seudonimo: str = ""
    paciente: str = ""
    n_registro: int = 0
    anio_mes: str = ""
    edad: str = ""
    sexo: str = ""
    frecuencia_ventricular: str = ""
    intervalo_pr: str = ""
    duracion_qrs: str = ""
    qt: str = ""
    qtc: str = ""
    ejes_p_qrs_t: str = ""
    pr_no_medible: int = 0
    ritmo_equipo: str = ""
    hallazgos_equipo: str = ""
    interpretacion_equipo: str = ""
    sospecha_fa: int = 0
    archivo_salida: str = ""
    notas: str = ""


# --------------------------------------------------------------------------
# Seudonimizacion
# --------------------------------------------------------------------------

def cargar_o_crear_sal(ruta: Path) -> bytes:
    """La sal vive junto a la tabla de correspondencia, nunca con los datos.

    Sin la sal no se puede recalcular el seudonimo de un documento, de modo que
    un seudonimo filtrado no permite confirmar a quien pertenece por fuerza
    bruta sobre el espacio de cedulas colombianas, que es pequeno.
    """
    if ruta.exists():
        return ruta.read_text().strip().encode()
    sal = secrets.token_hex(32)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(sal)
    os.chmod(ruta, 0o600)
    print(f"[sal] generada en {ruta} — guardala con la tabla de correspondencia")
    return sal.encode()


def seudonimo_estable(documento: str, sal: bytes) -> str:
    return hmac.new(sal, documento.encode(), hashlib.sha256).hexdigest()[:16]


# --------------------------------------------------------------------------
# Lectura de campos
# --------------------------------------------------------------------------

#: Se prefiere espanol: sin el, el OCR pierde las tildes y confunde Q con O en
#: "QRS" y "QT", que son justo los campos que hay que leer. Si el paquete de
#: idioma no esta instalado se cae a ingles y los patrones lo toleran.
_IDIOMA: str | None = None


def _idioma() -> str:
    global _IDIOMA
    if _IDIOMA is None:
        try:
            _IDIOMA = "spa" if "spa" in pytesseract.get_languages() else "eng"
        except Exception:
            _IDIOMA = "eng"
        if _IDIOMA != "spa":
            print("[aviso] tesseract sin paquete de espanol. En macOS: "
                  "brew install tesseract-lang")
    return _IDIOMA


def _ocr(pagina: pymupdf.Page, rect: pymupdf.Rect, dpi: int = 400) -> str:
    if not HAY_OCR:
        return ""
    try:
        pix = pagina.get_pixmap(dpi=dpi, clip=rect)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img, lang=_idioma()).strip()
    except Exception:
        return ""


#: Confusiones tipicas del OCR sobre esta plantilla.
_ARREGLOS = [
    (r"\bDuraci[oó]n?\s*[QO]RS", "Duracion QRS"),
    (r"\bIntervalo\s*[QO]T\s*/\s*[QO]Tc", "Intervalo QT/QTc"),
    (r"\bEjes\s*P\s*/\s*[QO]RS\s*/\s*T", "Ejes P/QRS/T"),
    (r"\b[QO]Tc\s*:\s*Hodges", "QTc:Hodges"),
    (r"Diagn[oó0a][sí5]tico", "Diagnostico"),
    (r"Fibrilaci[oó6][nñ]", "Fibrilacion"),
    (r"Desviaci[oó6][nñ]", "Desviacion"),
    (r"progresi[oó6][nñ]", "progresion"),
    (r"Interpretaci[oó6][nñ]", "Interpretacion"),
]


def _limpiar(texto: str) -> str:
    for patron, reemplazo in _ARREGLOS:
        texto = re.sub(patron, reemplazo, texto, flags=re.I)
    return texto


#: Palabras que de verdad aparecen en los informes de este equipo. Sirven para
#: separar una linea legible de la basura que el OCR produce al tropezar con la
#: linea separadora de columnas o con el borde de la cuadricula.
_LEXICO = re.compile(
    r"ritmo|sinusal|fibrilaci|fl[uú]t|aleteo|taquicard|bradicard|arritmia|"
    r"bloqueo|rama|eje|desviaci|onda|infarto|isquemi|anomal|ECG|normal|anormal|"
    r"dudoso|extras[ií]stol|CVP|ventricular|auricular|intervalo|elevaci|"
    r"descenso|conducci|progresi|derivaci|posible|probable|considerar|marcada|"
    r"significativ|extrema|indeterminad|septal|lateral|inferior|anterior", re.I)


def _tiene_sentido(linea: str) -> bool:
    """Una linea vale si contiene alguna palabra del informe.

    El OCR devuelve cosas como "NIN YN LO" o "A TES MED E TE" cuando atraviesa
    la linea vertical que separa las columnas. Son ruido, no hallazgos, y si
    entran a la tabla contaminan el vocabulario de ritmos.
    """
    return bool(_LEXICO.search(linea))


#: Vocabulario controlado, el mismo de Chapman-Shaoxing, para que las dos
#: cohortes se puedan cruzar sin traducir a mano.
_RITMOS = [
    ("AFIB", r"fibrilaci[oó]n\s+auricular"),
    ("AF",   r"(flutter|aleteo)\s+auricular"),
    ("AT",   r"taquicardia\s+auricular"),
    ("SVT",  r"taquicardia\s+supraventricular"),
    ("ST",   r"taquicardia\s+sinusal"),
    ("SB",   r"bradicard\w*\s+sinusal"),
    ("SA",   r"arritmia\s+sinusal"),
    ("SR",   r"ritmo\s+sinusal"),
]


def clasificar_ritmo(texto: str) -> str:
    """Primer ritmo del vocabulario que aparece en el informe del equipo.

    El orden importa: se busca primero lo raro y especifico. Un informe que diga
    "fibrilacion auricular" y ademas "taquicardia" debe quedar como AFIB, no
    como taquicardia sinusal.
    """
    for etiqueta, patron in _RITMOS:
        if re.search(patron, texto, re.I):
            return etiqueta
    if re.search(r"ritmo\s+indeterminado", texto, re.I):
        return "indeterminado"
    return ""


def _num(texto: str, patron: str) -> str:
    m = re.search(patron, texto, re.I)
    return m.group(1).strip() if m else ""


#: Un OCR sobre una impresion fina se equivoca: lee 568 donde dice 56, o 12
#: donde dice 72. Un valor fuera del rango fisiologico no es un dato raro, es
#: una lectura mala, y entra al analisis como vacio en vez de como ruido.
_RANGOS = {
    "frecuencia_ventricular": (20, 300),
    "intervalo_pr": (60, 400),
    "duracion_qrs": (40, 300),
    "qt": (200, 700),
    "qtc": (200, 700),
}


def _en_rango(campo: str, valor: str) -> str:
    if not valor:
        return ""
    lo, hi = _RANGOS.get(campo, (None, None))
    if lo is None:
        return valor
    try:
        return valor if lo <= int(valor) <= hi else ""
    except ValueError:
        return ""


def leer_campos(pagina: pymupdf.Page) -> dict:
    """Extrae los campos que SI se conservan. Nunca lee documento ni nombre."""
    campos: dict = {}

    # De este bloque solo se extraen edad y sexo. El documento y el nombre se
    # leen tambien, inevitablemente, pero no se guardan en ninguna parte.
    t_ident = _limpiar(_ocr(pagina, REGIONES_LECTURA["identificacion"], dpi=200))
    edad = _num(t_ident, r"Edad:?\s*(\d{1,3})")
    if edad:
        n = int(edad)
        # Por encima de 89 la edad exacta acota demasiado a la persona.
        campos["edad"] = "90+" if n >= 90 else str(n)
    else:
        campos["edad"] = ""

    t_sexo = t_ident
    if re.search(r"mujer|femen", t_sexo, re.I):
        campos["sexo"] = "F"
    elif re.search(r"hombre|mascul|var[oó]n", t_sexo, re.I):
        campos["sexo"] = "M"
    else:
        campos["sexo"] = ""

    t_fecha = _ocr(pagina, REGIONES_LECTURA["fecha"])
    m = re.search(r"(\d{4})[-/](\d{2})", t_fecha)
    campos["anio_mes"] = f"{m.group(1)}-{m.group(2)}" if m else ""

    t_med = _limpiar(_ocr(pagina, REGIONES_LECTURA["mediciones"]))
    campos["frecuencia_ventricular"] = _num(t_med, r"ventricular\s+(\d{1,3})\s*bpm")
    # El equipo escribe "---" cuando no puede medir el PR. En fibrilacion no hay
    # onda P, asi que un PR no medible es en si mismo un indicio y se guarda.
    pr = _num(t_med, r"Intervalo\s+PR\s+(\d{1,3})\s*ms")
    campos["intervalo_pr"] = pr
    campos["pr_no_medible"] = int(bool(re.search(r"Intervalo\s+PR\s+-{2,}", t_med)))
    campos["duracion_qrs"] = _num(t_med, r"QRS\s+(\d{1,3})\s*ms")
    qt = re.search(r"QT/QTc\s+(\d{2,3})\s*/\s*(\d{2,3})", t_med)
    campos["qt"] = qt.group(1) if qt else ""
    campos["qtc"] = qt.group(2) if qt else ""
    campos["ejes_p_qrs_t"] = _num(t_med, r"P/QRS/T\s+([\-\d]+/[\-\d]+/[\-\d]+)")

    descartados = []
    for campo in _RANGOS:
        crudo = campos.get(campo, "")
        limpio = _en_rango(campo, crudo)
        if crudo and not limpio:
            descartados.append(f"{campo}={crudo}")
        campos[campo] = limpio
    if descartados:
        campos["_descartados"] = "OCR fuera de rango: " + ", ".join(descartados)

    t_int = _limpiar(_ocr(pagina, REGIONES_LECTURA["interpretacion"]))
    lineas = [l.strip(" .") for l in t_int.splitlines() if len(l.strip()) > 3]
    # Se descartan el pie de calculo del QTc y el descargo del equipo, que no
    # son hallazgos sino texto fijo de la plantilla.
    lineas = [l for l in lineas
              if not re.match(r"^QTc", l, re.I)
              and not re.match(r"^-{2,}", l)
              and "sin confirmar" not in l.lower()
              and _tiene_sentido(l)]
    campos["interpretacion_equipo"] = " | ".join(lineas)[:240]
    campos["ritmo_equipo"] = clasificar_ritmo(campos["interpretacion_equipo"])
    # Todo lo que no es el ritmo: bloqueos, extrasistoles, alteraciones de onda.
    otros = [l for l in lineas
             if not re.search(r"ritmo sinusal|taquicardia sinusal|bradicard\w* sinusal|"
                              r"arritmia sinusal|ECG (normal|anormal|dudoso)", l, re.I)]
    campos["hallazgos_equipo"] = " | ".join(otros)[:200]

    return campos


#: Terminos del informe del equipo que sugieren arritmia AURICULAR. No son un
#: diagnostico: marcan que registros debe mirar primero el cardiologo.
#:
#: El equipo escribe tambien "Considerar fluter/Fibrilacion ventricular", que es
#: una arritmia ventricular y no tiene nada que ver con lo que busca este
#: trabajo. Buscar solo "fibrilacion" la habria contado como caso positivo, asi
#: que se exige que la palabra auricular aparezca cerca y se excluye ventricular.
PATRON_FA = re.compile(
    r"(fibrilaci\w*|fl[uú]t\w*|aleteo)\s+(?!ventricular)\w*\s*auricular"
    r"|arritmia\s+auricular", re.I)


# --------------------------------------------------------------------------
# Redaccion
# --------------------------------------------------------------------------

def _pt_a_px(rect: pymupdf.Rect, dpi: int) -> tuple[int, int, int, int]:
    f = dpi / 72.0
    return (int(rect.x0 * f), int(rect.y0 * f), int(rect.x1 * f), int(rect.y1 * f))


def redactar(pagina: pymupdf.Page, seudonimo: str, edad: str, sexo: str,
             dpi: int) -> Image.Image:
    """Rasteriza la pagina y borra los bloques identificatorios sobre pixeles."""
    pix = pagina.get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

    from PIL import ImageDraw, ImageFont
    dib = ImageDraw.Draw(img)
    for rect in (RECT_IDENTIFICACION, RECT_FECHA_HORA):
        dib.rectangle(_pt_a_px(rect, dpi), fill=(255, 255, 255))

    # Se vuelve a estampar lo que si puede quedar: el seudonimo y las dos
    # variables clinicas. Asi la hoja sigue siendo utilizable por el cardiologo
    # y trazable dentro del estudio.
    escala = dpi / 72.0
    try:
        fuente = ImageFont.truetype("DejaVuSans.ttf", int(9 * escala))
    except Exception:
        fuente = ImageFont.load_default()
    x, y = int(18 * escala), int(26 * escala)
    dib.text((x, y), f"Registro: {seudonimo}", fill=(0, 0, 0), font=fuente)
    detalle = "  ".join(p for p in (f"Edad: {edad}" if edad else "",
                                    f"Sexo: {sexo}" if sexo else "") if p)
    if detalle:
        dib.text((x, y + int(13 * escala)), detalle, fill=(0, 0, 0), font=fuente)
    dib.text((x, y + int(26 * escala)), "Anonimizado para investigacion",
             fill=(110, 110, 110), font=fuente)
    return img


def guardar(img: Image.Image, destino: Path, formato: str, calidad: int) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    if formato == "png":
        tmp = destino.with_suffix(".png.tmp")
        img.save(tmp, "PNG", optimize=True)
        os.replace(tmp, destino)
        return
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=calidad, optimize=True)
    doc = pymupdf.open()
    pag = doc.new_page(width=PAGINA_ANCHO, height=PAGINA_ALTO)
    pag.insert_image(pymupdf.Rect(0, 0, PAGINA_ANCHO, PAGINA_ALTO),
                     stream=buf.getvalue())
    doc.set_metadata({})                     # sin productor, autor ni fechas
    doc.del_xml_metadata()
    # Se escribe a un temporal y se reemplaza: pymupdf no puede guardar encima
    # de un archivo existente, y una corrida repetida no debe dejar a medias un
    # conjunto que ya estaba bien.
    tmp = destino.with_suffix(destino.suffix + ".tmp")
    doc.save(tmp, garbage=4, deflate=True, clean=True)
    doc.close()
    os.replace(tmp, destino)


# --------------------------------------------------------------------------
# Verificacion posterior
# --------------------------------------------------------------------------

def verificar(destino: Path, formato: str) -> tuple[bool, str]:
    """Relee el archivo ya anonimizado y busca rastros de identificadores.

    Una anonimizacion que no se comprueba es una declaracion de intenciones.
    Se rechaza cualquier secuencia de 6 o mas digitos y cualquier palabra
    alfabetica larga en la franja donde vivia el nombre.
    """
    if not HAY_OCR:
        return True, "sin OCR: verificacion omitida"
    try:
        if formato == "png":
            img = Image.open(destino)
            ancho, alto = img.size
            banda = img.crop((0, 0, int(ancho * 0.32), int(alto * 0.16)))
        else:
            doc = pymupdf.open(destino)
            pix = doc[0].get_pixmap(dpi=300, clip=RECT_IDENTIFICACION)
            banda = Image.open(io.BytesIO(pix.tobytes("png")))
            doc.close()
        texto = pytesseract.image_to_string(banda)
        texto = texto.replace("Registro:", " ").replace("Anonimizado", " ")
        digitos = re.findall(r"\d{6,}", texto)
        if digitos:
            return False, f"quedan {len(digitos)} secuencias largas de digitos"
        palabras = [p for p in re.findall(r"[A-Za-zÁÉÍÓÚÑáéíóúñ]{5,}", texto)
                    if p.lower() not in {"edad", "sexo", "mujer", "hombre",
                                         "registro", "anonimizado", "para",
                                         "investigacion", "ccjn"}]
        if len(palabras) >= 2:
            return False, f"texto alfabetico inesperado ({len(palabras)} palabras)"
        return True, "limpio"
    except Exception as e:
        return False, f"no verificable: {type(e).__name__}"


# --------------------------------------------------------------------------
# Unidad de trabajo (aislada para poder repartirla entre procesos)
# --------------------------------------------------------------------------

def _trabajo(argumento) -> tuple[Registro, dict]:
    (ruta, seudonimo), o = argumento
    paciente, _, n = seudonimo.rpartition("_")
    reg = Registro(seudonimo=seudonimo, paciente=paciente, n_registro=int(n))
    try:
        doc = pymupdf.open(ruta)
        pagina = doc[0]
        campos = leer_campos(pagina) if HAY_OCR else {}
        nota_ocr = campos.pop("_descartados", "")
        for k, v in campos.items():
            if hasattr(reg, k):
                setattr(reg, k, v)
        if nota_ocr:
            reg.notas = nota_ocr
        reg.sospecha_fa = int(bool(PATRON_FA.search(reg.interpretacion_equipo)))

        destino = o["salida"] / "ecg" / f"{seudonimo}.{o['formato']}"
        if o.get("solo_tabla"):
            doc.close()
            reg.archivo_salida = destino.name
            return reg, {"seudonimo": seudonimo, "ok": 1,
                         "detalle": "solo tabla: imagen no regenerada"}

        img = redactar(pagina, seudonimo, reg.edad, reg.sexo, o["dpi"])
        guardar(img, destino, o["formato"], o["calidad"])
        doc.close()

        reg.archivo_salida = destino.name
        ok, detalle = verificar(destino, o["formato"])
        if not ok:
            reg.notas = (reg.notas + " | " if reg.notas else "") + \
                        f"VERIFICACION: {detalle}"
        return reg, {"seudonimo": seudonimo, "ok": int(ok), "detalle": detalle}
    except Exception as e:
        reg.notas = f"ERROR: {type(e).__name__}: {e}"
        return reg, {"seudonimo": seudonimo, "ok": 0, "detalle": reg.notas}


# --------------------------------------------------------------------------
# Principal
# --------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Anonimiza los ECG en PDF de la CCJN para uso en investigacion.")
    p.add_argument("--entrada", type=Path, required=True)
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--llave", type=Path, required=True,
                   help="Carpeta donde quedan la sal y la tabla de correspondencia. "
                        "NO se distribuye con el conjunto de datos.")
    p.add_argument("--dpi", type=int, default=250,
                   help="Resolucion de salida. 250 deja 2750x2125 px, "
                        "muy por encima de los 200 ppp a los que el "
                        "digitalizador rasteriza.")
    p.add_argument("--formato", default="pdf", choices=["pdf", "png"])
    p.add_argument("--calidad", type=int, default=88, help="Calidad JPEG del PDF")
    p.add_argument("--limite", type=int, default=0, help="Procesa solo N archivos")
    p.add_argument("--procesos", type=int, default=1,
                   help="Procesos en paralelo. Cada uno carga una pagina a "
                        "resolucion completa, asi que conviene dejar memoria libre.")
    p.add_argument("--solo-tabla", action="store_true", dest="solo_tabla",
                   help="Rehace la tabla de cohorte releyendo los PDF de origen, "
                        "sin volver a generar las imagenes anonimizadas.")
    p.add_argument("--reanudar", action="store_true",
                   help="Salta los registros cuya salida ya existe. Permite "
                        "cortar y continuar sin rehacer el trabajo hecho.")
    a = p.parse_args()

    if not HAY_OCR:
        print("[aviso] pytesseract no disponible: se anonimiza igual, pero la "
              "tabla de cohorte saldra sin edad, sexo ni interpretacion.")

    archivos = sorted(a.entrada.glob("*.pdf"))
    if a.limite:
        archivos = archivos[:a.limite]
    if not archivos:
        sys.exit(f"No hay PDF en {a.entrada}")

    sal = cargar_o_crear_sal(a.llave / "sal.txt")

    # Orden estable de pacientes: por hash, no por documento ni por fecha, para
    # que el numero de seudonimo no filtre el orden alfabetico ni el cronologico.
    documentos = sorted({f.name.split("_")[0] for f in archivos})
    orden = sorted(documentos, key=lambda d: seudonimo_estable(d, sal))
    numero_paciente = {d: f"CCJN-{i:04d}" for i, d in enumerate(orden, 1)}

    contador: dict[str, int] = {}
    tareas: list[tuple[Path, str]] = []
    for ruta in archivos:
        documento = ruta.name.split("_")[0]
        paciente = numero_paciente[documento]
        contador[paciente] = contador.get(paciente, 0) + 1
        tareas.append((ruta, f"{paciente}_{contador[paciente]:02d}"))

    # La tabla se escribe fila a fila, no al final. Una corrida de media hora
    # que se interrumpe no puede perder lo ya procesado, y es lo que permite
    # que --reanudar sepa exactamente por donde iba.
    cohorte = a.salida / "cohorte_ccjn.csv"
    hechos: set[str] = set()
    if a.reanudar and cohorte.exists():
        with cohorte.open(encoding="utf-8") as fh:
            hechos = {r["seudonimo"] for r in csv.DictReader(fh)}

    if a.reanudar and hechos:
        antes = len(tareas)
        tareas = [(r, sd) for r, sd in tareas if sd not in hechos]
        print(f"[reanudar] {antes - len(tareas)} ya estaban hechos, "
              f"quedan {len(tareas)}")
        if not tareas:
            print("Nada pendiente.")
            return

    opciones = {"dpi": a.dpi, "formato": a.formato, "calidad": a.calidad,
                "salida": a.salida, "solo_tabla": a.solo_tabla}

    a.salida.mkdir(parents=True, exist_ok=True)
    campos_csv = list(asdict(Registro()).keys())
    nuevo_csv = not cohorte.exists()
    fh_csv = cohorte.open("a", newline="", encoding="utf-8")
    escritor = csv.DictWriter(fh_csv, fieldnames=campos_csv)
    if nuevo_csv:
        escritor.writeheader()

    ruta_ver = a.salida / "verificacion_phi.csv"
    nuevo_ver = not ruta_ver.exists()
    fh_ver = ruta_ver.open("a", newline="", encoding="utf-8")
    escritor_ver = csv.DictWriter(fh_ver, fieldnames=["seudonimo", "ok", "detalle"])
    if nuevo_ver:
        escritor_ver.writeheader()

    def anotar(reg: Registro, ver: dict) -> None:
        escritor.writerow(asdict(reg)); fh_csv.flush()
        escritor_ver.writerow(ver); fh_ver.flush()

    filas: list[Registro] = []
    verificaciones: list[dict] = []

    if a.procesos > 1:
        from multiprocessing import Pool
        with Pool(a.procesos) as pool:
            for i, (reg, ver) in enumerate(
                    pool.imap(_trabajo, [(t, opciones) for t in tareas]), 1):
                filas.append(reg); verificaciones.append(ver); anotar(reg, ver)
                if i % 25 == 0 or i == len(tareas):
                    print(f"  [{i:4d}/{len(tareas)}]  {reg.seudonimo}")
    else:
        for i, tarea in enumerate(tareas, 1):
            reg, ver = _trabajo((tarea, opciones))
            filas.append(reg); verificaciones.append(ver); anotar(reg, ver)
            if i % 25 == 0 or i == len(tareas):
                print(f"  [{i:4d}/{len(tareas)}]  {reg.seudonimo}")

    fh_csv.close(); fh_ver.close()

    fallos = sum(1 for v in verificaciones if not v["ok"])

    # --- tabla de correspondencia, aparte ------------------------------------
    a.llave.mkdir(parents=True, exist_ok=True)
    llave = a.llave / "correspondencia.csv"
    with llave.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["documento", "paciente_seudonimo"])
        for d in orden:
            w.writerow([d, numero_paciente[d]])
    os.chmod(llave, 0o600)
    (a.llave / "LEEME.txt").write_text(
        "Esta carpeta permite reidentificar a los pacientes del estudio.\n"
        "NO debe salir de la Clinica Cardiovascular Jesus de Nazareth ni\n"
        "acompanar al conjunto de datos anonimizado en ningun envio, anexo\n"
        "o repositorio. Si se pierde la sal, la reidentificacion deja de ser\n"
        "posible, que es el comportamiento deseado una vez cerrado el estudio.\n",
        encoding="utf-8")

    # --- resumen --------------------------------------------------------------
    con_fa = sum(r.sospecha_fa for r in filas)
    print()
    print(f"Registros procesados : {len(filas)}")
    print(f"Pacientes            : {len(orden)}")
    print(f"Sospecha de arritmia auricular segun el equipo: {con_fa}")
    print(f"Verificacion de PHI  : {len(filas) - fallos} limpios, {fallos} con hallazgos")
    print()
    print(f"  ECG anonimizados : {a.salida / 'ecg'}")
    print(f"  Tabla de cohorte : {cohorte}")
    print(f"  Verificacion     : {a.salida / 'verificacion_phi.csv'}")
    print(f"  LLAVE (no sale)  : {a.llave}")
    if fallos:
        print()
        print("  Revisa verificacion_phi.csv antes de usar el conjunto.")


if __name__ == "__main__":
    main()
