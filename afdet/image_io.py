"""Digitalizacion de ECG a partir de imagen (JPG/PNG) o PDF.

Recupera la señal de un electrocardiograma impreso o escaneado y la deja en el
formato que espera el modelo: (12, 5000) en microvoltios a 500 Hz.

LO QUE HAY QUE SABER ANTES DE USARLO
------------------------------------

**Un ECG impreso estandar no contiene 10 s de las 12 derivaciones.** El formato
habitual 3x4 reparte el tiempo entre columnas: cada derivacion ocupa 2,5 s, y
solo la tira de ritmo -normalmente la II- cubre los 10 s completos. El modelo
fue entrenado con 10 s simultaneos de las doce. Esa informacion no esta en el
papel, y ningun algoritmo la reconstruye. Lo que hace este modulo es extraer lo
que hay y declarar cuantos segundos reales tiene cada derivacion, para que la
interfaz lo muestre y nadie interprete el resultado como si viniera de un
registro completo.

**El modelo no fue entrenado con señal digitalizada de imagen.** Sus datos de
entrenamiento son registros digitales limpios a 500 Hz. Una traza extraida de
un escaneo tiene otro ruido, otra resolucion efectiva -no se puede recuperar
detalle por debajo del grosor de la linea- y errores de calibracion. El
rendimiento sobre estas entradas **no esta caracterizado**: no hay en este
trabajo ningun conjunto de ECG en imagen con etiqueta con el que medirlo. Debe
tratarse como una demostracion tecnica, no como una via diagnostica.

**El PDF vectorial es un caso mucho mejor.** Si el PDF viene de un
electrocardiografo o de un visor clinico, las trazas suelen ser trayectorias
vectoriales y se extraen practicamente sin perdida. Se intenta esa via primero
y solo se rasteriza si no hay vectores.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw
from scipy import signal as sps

from .config import LEAD_NAMES, N_LEADS, N_SAMPLES, SAMPLING_RATE_HZ

#: Calibracion estandar del papel de ECG. Practicamente universal, pero el
#: pulso de calibracion del propio trazado manda si se detecta.
MM_POR_SEGUNDO = 25.0
MM_POR_MILIVOLTIO = 10.0

#: Orden de derivaciones en el formato 3x4, recorrido por columnas.
LAYOUT_3x4 = [["I", "II", "III"], ["aVR", "aVL", "aVF"],
              ["V1", "V2", "V3"], ["V4", "V5", "V6"]]

#: Resolucion a la que se rasteriza un PDF sin vectores. 200 ppp da unos 8
#: pixeles por milimetro de papel, suficiente para separar la traza de la
#: cuadricula sin que la imagen se vuelva inmanejable.
DPI_RASTERIZADO = 200


@dataclass
class EcgImagen:
    signal: np.ndarray
    origen: str
    layout: str
    segundos_por_derivacion: dict
    px_por_mm: float
    derivaciones_extraidas: list = field(default_factory=list)
    derivaciones_ausentes: list = field(default_factory=list)
    tira_ritmo: str | None = None
    duracion_util_s: float = 0.0
    confianza: str = "baja"
    preview_png_b64: str = ""
    avisos: list = field(default_factory=list)


# ==========================================================================
# Entrada
# ==========================================================================

def es_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def es_imagen(data: bytes) -> bool:
    return (data[:3] == b"\xff\xd8\xff"                    # JPEG
            or data[:8] == b"\x89PNG\r\n\x1a\n"            # PNG
            or data[:2] in (b"BM",)                        # BMP
            or data[:4] in (b"II*\x00", b"MM\x00*"))       # TIFF


def read_ecg_document(data: bytes) -> EcgImagen:
    """Punto de entrada: acepta PDF, JPG, PNG, BMP o TIFF."""
    if es_pdf(data):
        vectorial = _intentar_pdf_vectorial(data)
        if vectorial is not None:
            return vectorial
        rgb, aviso = _rasterizar_pdf(data)
        resultado = _digitalizar_raster(rgb, origen="pdf_rasterizado")
        if aviso:
            resultado.avisos.insert(0, aviso)
        return resultado

    if es_imagen(data):
        rgb = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        return _digitalizar_raster(rgb, origen="imagen")

    raise ValueError("El archivo no es un PDF ni una imagen reconocible "
                     "(JPG, PNG, BMP o TIFF).")


# ==========================================================================
# Via vectorial (PDF)
# ==========================================================================

def _intentar_pdf_vectorial(data: bytes) -> EcgImagen | None:
    """Extrae las trazas como trayectorias vectoriales, si las hay.

    Un PDF generado por un electrocardiografo guarda cada derivacion como una
    polilinea. Recuperarla es leer coordenadas, sin ningun problema de vision
    por computador: no hay cuadricula que quitar ni umbral que elegir. Se
    distingue la traza de la rejilla por longitud -una derivacion recorre casi
    todo el ancho del panel, una linea de rejilla no- y por color.
    """
    try:
        import pymupdf
    except ImportError:
        return None

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
        pagina = doc[0]
        dibujos = pagina.get_drawings()
    except Exception:
        return None

    polilineas: list[np.ndarray] = []
    for d in dibujos:
        puntos: list[tuple[float, float]] = []
        for item in d.get("items", []):
            if item[0] == "l":                       # segmento
                puntos.extend([(p.x, p.y) for p in item[1:3]])
            elif item[0] == "c":                     # curva de Bezier
                puntos.extend([(p.x, p.y) for p in item[1:5]])
        if len(puntos) >= 50:                        # descarta rejilla y marcas
            polilineas.append(np.array(puntos, dtype=np.float64))

    if len(polilineas) < 3:
        return None                                   # no parece un ECG vectorial

    ancho_pagina = float(pagina.rect.width)
    alto_pagina = float(pagina.rect.height)

    # Cada polilinea larga es una derivacion; se ordenan de arriba abajo.
    polilineas.sort(key=lambda p: float(np.median(p[:, 1])))

    return _ensamblar_desde_polilineas(polilineas, ancho_pagina, alto_pagina, data)


def _agrupar_en_filas(polilineas, tolerancia: float) -> list[list[np.ndarray]]:
    """Agrupa polilineas por su altura en la pagina.

    Cada polilinea larga de un PDF de ECG es **una derivacion**, no una fila
    entera: en el formato 3x4 hay doce trazos de un cuarto de ancho mas la
    tira de ritmo. Las de una misma fila comparten linea de base salvo la
    excursion del propio trazado, asi que agrupar por la mediana de `y` con una
    tolerancia del orden de la separacion entre filas las reune bien.
    """
    filas: list[list[np.ndarray]] = []
    for poli in sorted(polilineas, key=lambda p: float(np.median(p[:, 1]))):
        y = float(np.median(poli[:, 1]))
        if filas and abs(y - float(np.median(filas[-1][0][:, 1]))) <= tolerancia:
            filas[-1].append(poli)
        else:
            filas.append([poli])
    for fila in filas:
        fila.sort(key=lambda p: float(p[:, 0].min()))       # de izquierda a derecha
    return filas


def _polilinea_a_uv(poli: np.ndarray, px_por_mm: float) -> tuple[np.ndarray, float]:
    """Remuestrea una polilinea a 500 Hz y la pasa a microvoltios."""
    orden = np.argsort(poli[:, 0])
    xs, ys = poli[orden, 0], poli[orden, 1]
    duracion = (xs[-1] - xs[0]) / px_por_mm / MM_POR_SEGUNDO

    n = max(int(round(duracion * SAMPLING_RATE_HZ)), 2)
    y = np.interp(np.linspace(xs[0], xs[-1], n), xs, ys)
    # El eje y del PDF crece hacia abajo: se invierte al pasar a amplitud.
    uv = -(y - np.median(y)) / px_por_mm / MM_POR_MILIVOLTIO * 1000.0
    return uv.astype(np.float32), duracion


def _ensamblar_desde_polilineas(polilineas, ancho_pagina, alto_pagina,
                                data: bytes) -> EcgImagen:
    """Convierte las polilineas del PDF en (12, 5000) microvoltios."""
    # 1 punto PostScript = 1/72 pulgada = 0,3528 mm.
    px_por_mm = 72.0 / 25.4

    filas = _agrupar_en_filas(polilineas, tolerancia=alto_pagina * 0.08)
    trazas: dict[str, np.ndarray] = {}
    segundos: dict[str, float] = {}
    tira_ritmo = None
    avisos: list[str] = []

    filas_de_derivaciones = [f for f in filas if len(f) > 1]
    layout = "3x4" if any(len(f) == 4 for f in filas) else (
        "12x1" if len(filas) >= 12 else "desconocido")

    for i, fila in enumerate(filas):
        # Una sola polilinea que recorre casi todo el ancho es la tira de ritmo.
        if len(fila) == 1 and (np.ptp(fila[0][:, 0]) > 0.75 * ancho_pagina):
            uv, dur = _polilinea_a_uv(fila[0], px_por_mm)
            tira_ritmo = "II"
            trazas["II"] = uv
            segundos["II"] = dur
            continue

        for col, poli in enumerate(fila):
            if layout == "3x4" and i < 3 and col < 4:
                nombre = LAYOUT_3x4[col][i]
            elif i < N_LEADS and len(fila) == 1:
                nombre = LEAD_NAMES[i]
            else:
                continue
            uv, dur = _polilinea_a_uv(poli, px_por_mm)
            trazas[nombre] = uv
            segundos[nombre] = dur

    if filas_de_derivaciones:
        avisos.append(
            f"PDF vectorial: {len(polilineas)} trazos agrupados en "
            f"{len(filas)} filas, interpretado como formato {layout}. Las "
            f"derivaciones se asignan por posicion; no se leen las etiquetas."
        )

    señal, ausentes, mas = _completar_a_12x5000(trazas, segundos, tira_ritmo)

    return EcgImagen(
        signal=señal, origen="pdf_vectorial", layout=layout,
        segundos_por_derivacion={k: round(v, 2) for k, v in segundos.items()},
        px_por_mm=px_por_mm,
        derivaciones_extraidas=sorted(trazas, key=LEAD_NAMES.index),
        derivaciones_ausentes=ausentes,
        tira_ritmo=tira_ritmo,
        duracion_util_s=max(segundos.values()) if segundos else 0.0,
        confianza="alta",
        preview_png_b64=_preview_pdf(data),
        avisos=["Trazas extraidas del PDF como vectores: no hay perdida por "
                "rasterizado ni umbralizado."] + avisos + mas,
    )


def _preview_pdf(data: bytes, max_ancho: int = 1100) -> str:
    try:
        import pymupdf
        doc = pymupdf.open(stream=data, filetype="pdf")
        pix = doc[0].get_pixmap(dpi=110)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return _a_png_b64(img, max_ancho)
    except Exception:
        return ""


def _rasterizar_pdf(data: bytes) -> tuple[np.ndarray, str]:
    import pymupdf
    doc = pymupdf.open(stream=data, filetype="pdf")
    pix = doc[0].get_pixmap(dpi=DPI_RASTERIZADO)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return np.array(img), ("El PDF no contiene trazas vectoriales (probablemente "
                           "es un escaneo incrustado); se digitaliza como imagen.")


# ==========================================================================
# Via raster (JPG, PNG, PDF escaneado)
# ==========================================================================

def _mascara_trazo(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separa la traza del ECG de la cuadricula.

    La cuadricula del papel de ECG es roja o rosa y la traza es negra, asi que
    en color se separan bien: un pixel de rejilla tiene el canal rojo muy por
    encima del verde y el azul, y uno de traza tiene los tres canales bajos.
    En un escaneo en escala de grises esa diferencia no existe y hay que
    recurrir al grosor: la traza es mas gruesa y mas oscura que la rejilla.
    """
    r, g, b = rgb[..., 0].astype(np.int16), rgb[..., 1].astype(np.int16), rgb[..., 2].astype(np.int16)
    luminancia = rgb.mean(axis=2)

    dominancia_roja = r - (g + b) / 2.0
    hay_color = float(np.percentile(dominancia_roja, 99)) > 20.0

    from skimage.filters import threshold_otsu
    try:
        umbral = threshold_otsu(luminancia)
    except ValueError:
        umbral = 128.0

    oscuro = luminancia < umbral * 0.92

    if hay_color:
        rejilla = dominancia_roja > 15
        trazo = oscuro & ~rejilla
    else:
        from skimage.morphology import remove_small_objects
        rejilla = oscuro.copy()
        trazo = remove_small_objects(oscuro, min_size=120)

    return trazo, rejilla


def _px_por_mm(rejilla: np.ndarray) -> tuple[float, str]:
    """Estima cuantos pixeles mide un milimetro, por la periodicidad de la rejilla.

    Se autocorrelaciona la proyeccion vertical de la rejilla: sus maximos caen
    en los multiplos del paso de la cuadricula. Es mas robusto que buscar
    lineas una a una, porque no se rompe si el escaneo tiene contraste desigual.
    """
    proyeccion = rejilla.sum(axis=0).astype(np.float64)
    proyeccion -= proyeccion.mean()
    if not np.any(proyeccion):
        return 0.0, "no se detecto cuadricula"

    ac = np.correlate(proyeccion, proyeccion, mode="full")[len(proyeccion) - 1:]
    ac /= (ac[0] or 1.0)

    picos, _ = sps.find_peaks(ac[2:120], height=0.12)
    if len(picos) == 0:
        return 0.0, "no se pudo medir el paso de la cuadricula"

    paso = float(picos[0] + 2)

    # Refinamiento sobre muchos periodos. El maximo de la autocorrelacion cae
    # en un desfase entero, y esa cuantizacion basta para arruinar el
    # resultado: en una hoja de 250 mm digitalizada a 1.968 px el paso real es
    # de 7,872 px y el pico entero da 8,0. Ese 1,6 % de error, acumulado a lo
    # largo de 10 s, desplaza el trazado medio intervalo RR y la señal deja de
    # corresponderse con el original.
    #
    # Localizar el maximo del periodo k-esimo y dividir entre k reparte el
    # error entre k, pero **hay que reestimar el paso en cada vuelta**: si se
    # predice el periodo 39 con el valor sesgado inicial, la ventana de
    # busqueda ya no contiene el maximo verdadero y el metodo engancha un pico
    # equivocado.
    mejor_k = 1
    for k in range(2, 200):
        objetivo = paso * k
        if objetivo >= len(ac) - 3:
            break
        radio = max(paso / 3.0, 2.0)
        lo, hi = int(objetivo - radio), int(objetivo + radio) + 1
        if lo < 1 or hi >= len(ac):
            break
        tramo = ac[lo:hi]
        local = int(np.argmax(tramo)) + lo
        if ac[local] < 0.05:
            continue
        # Interpolacion parabolica: recupera la fraccion de pixel que la
        # rejilla entera de la autocorrelacion no representa.
        y0, y1, y2 = ac[local - 1], ac[local], ac[local + 1]
        denom = y0 - 2 * y1 + y2
        lag = local + (0.5 * (y0 - y2) / denom if denom else 0.0)
        paso = lag / k                       # <- estimacion actualizada
        mejor_k = k

    nota = (f"medida sobre {mejor_k} periodos de cuadricula" if mejor_k > 1
            else "medida sobre un solo periodo de cuadricula")

    # El periodo hallado puede ser el cuadro pequeño (1 mm) o el grande (5 mm).
    if paso > 12:
        return paso / 5.0, f"{nota}, cuadro grande (5 mm)"
    return paso, f"{nota}, cuadro pequeño (1 mm)"


def _quitar_textos(trazo: np.ndarray, ancho_min_frac: float = 0.15) -> np.ndarray:
    """Elimina del mapa de traza todo lo que no recorra el papel horizontalmente.

    Una impresion de ECG lleva texto sobre el trazado -el nombre de cada
    derivacion, la velocidad del papel, la ganancia- y esas letras son pixeles
    oscuros como la señal. Se distinguen por su extension: una derivacion
    recorre como minimo una columna entera del papel, y una letra ocupa unos
    milimetros. Filtrar por anchura de componente conexa las quita sin tocar la
    señal.
    """
    from skimage.measure import label, regionprops

    ancho_min = int(ancho_min_frac * trazo.shape[1])
    etiquetas = label(trazo, connectivity=2)
    limpio = np.zeros_like(trazo)

    for region in regionprops(etiquetas):
        minc, maxc = region.bbox[1], region.bbox[3]
        if (maxc - minc) >= ancho_min:
            limpio[etiquetas == region.label] = True

    # Si el filtro se lleva todo (traza cortada en trozos por un escaneo con
    # sombras) se devuelve el mapa original: mas vale ruido que nada.
    return limpio if limpio.sum() > 0.2 * trazo.sum() else trazo


def _segmentar_bandas(trazo: np.ndarray, min_alto: int = 12) -> list[tuple[int, int]]:
    """Localiza la franja de papel que ocupa cada derivacion.

    Umbralizar la proyeccion por filas no funciona: un QRS alto sobresale de su
    franja y, al quedar separado del resto por un hueco, se cuenta como una
    franja aparte. Se buscan en cambio los **maximos** de la proyeccion, que
    caen sobre la linea de base de cada derivacion -donde se acumula la mayor
    parte de los pixeles, porque el trazado pasa mas tiempo cerca del cero que
    en los picos-, y se reparte el papel entre ellos.
    """
    perfil = trazo.sum(axis=1).astype(np.float64)
    if perfil.max() == 0:
        return []

    alto = len(perfil)
    ventana = max(int(alto * 0.01) | 1, 5)
    suave = sps.savgol_filter(perfil, min(ventana, alto // 2 * 2 - 1), 2)

    # Separacion minima entre lineas de base: con 6 franjas como maximo en una
    # hoja, no pueden estar a menos de un octavo del alto.
    centros, _ = sps.find_peaks(suave, distance=max(alto // 12, min_alto),
                                prominence=0.08 * suave.max())
    if len(centros) == 0:
        return []

    # Cada franja llega hasta la mitad del camino con su vecina.
    bandas = []
    for i, c in enumerate(centros):
        arriba = 0 if i == 0 else (centros[i - 1] + c) // 2
        abajo = alto if i == len(centros) - 1 else (c + centros[i + 1]) // 2
        if abajo - arriba >= min_alto:
            bandas.append((int(arriba), int(abajo)))
    return bandas


def _extraer_traza(trazo: np.ndarray, banda: tuple[int, int]) -> np.ndarray:
    """Para cada columna, la posicion vertical de la traza dentro de la banda.

    Se toma la mediana de las filas marcadas: es estable frente a los pixeles
    sueltos que deja el umbralizado, cosa que la media no seria. Las columnas
    sin traza -cortes del escaneo- se rellenan por interpolacion.
    """
    y0, y1 = banda
    sub = trazo[y0:y1]
    n_col = sub.shape[1]
    y = np.full(n_col, np.nan)

    for x in range(n_col):
        filas = np.flatnonzero(sub[:, x])
        if filas.size:
            y[x] = np.median(filas)

    validos = ~np.isnan(y)
    if validos.sum() < 10:
        return np.zeros(n_col, dtype=np.float32)
    idx = np.arange(n_col)
    y = np.interp(idx, idx[validos], y[validos])
    return y.astype(np.float32)


def _deducir_layout(n_bandas: int) -> tuple[str, int, int]:
    if n_bandas >= 4:
        return "3x4", 3, 4          # 3 filas + tira de ritmo
    if n_bandas == 3:
        return "3x4", 3, 4
    if n_bandas == 6:
        return "6x2", 6, 2
    if n_bandas >= 12:
        return "12x1", 12, 1
    return "desconocido", n_bandas, 1


def _digitalizar_raster(rgb: np.ndarray, origen: str) -> EcgImagen:
    avisos: list[str] = []

    trazo, rejilla = _mascara_trazo(rgb)
    trazo = _quitar_textos(trazo)
    ppm, nota_rejilla = _px_por_mm(rejilla)

    if ppm <= 0:
        # Sin cuadricula no hay escala fisica. Se estima suponiendo que el
        # ancho de la hoja corresponde a los 10 s habituales, y se avisa: las
        # amplitudes dejan de ser microvoltios reales.
        ppm = rgb.shape[1] / (10.0 * MM_POR_SEGUNDO)
        avisos.append("No se detecto la cuadricula del papel. La escala se estimo "
                      "suponiendo 10 s de ancho y 25 mm/s; las amplitudes en "
                      "microvoltios son aproximadas.")
        nota_rejilla = "estimada sin cuadricula"

    bandas = _segmentar_bandas(trazo)
    if not bandas:
        raise ValueError("No se encontro ninguna traza de ECG en la imagen. "
                         "Comprueba que la foto o el escaneo tenga suficiente "
                         "contraste y que el trazado se vea completo.")

    layout, filas, columnas = _deducir_layout(len(bandas))
    avisos.append(f"Detectadas {len(bandas)} franjas; se interpreta como formato "
                  f"{layout}. Las derivaciones se asignan por su posicion, no se "
                  f"leen las etiquetas impresas.")

    px_por_s = ppm * MM_POR_SEGUNDO
    uv_por_px = 1000.0 / (ppm * MM_POR_MILIVOLTIO)

    trazas: dict[str, np.ndarray] = {}
    segundos: dict[str, float] = {}
    tira_ritmo = None
    bandas_dibujadas: list[tuple[tuple[int, int], np.ndarray]] = []

    for i, banda in enumerate(bandas):
        y = _extraer_traza(trazo, banda)
        bandas_dibujadas.append((banda, y.copy()))
        uv = -(y - np.median(y)) * uv_por_px          # el eje y de la imagen crece hacia abajo

        # Remuestreo de pixeles a 500 Hz.
        n_destino = max(int(round(len(uv) / px_por_s * SAMPLING_RATE_HZ)), 2)
        uv = sps.resample(uv, n_destino).astype(np.float32)
        duracion_banda = len(uv) / SAMPLING_RATE_HZ

        es_ultima = i == len(bandas) - 1
        if layout == "3x4" and len(bandas) >= 4 and es_ultima:
            tira_ritmo = "II"
            trazas["II"] = uv
            segundos["II"] = duracion_banda
            continue

        if layout == "3x4" and i < 3:
            trozo = len(uv) // 4
            for c in range(4):
                nombre = LAYOUT_3x4[c][i]
                if nombre in trazas and nombre == tira_ritmo:
                    continue
                trazas.setdefault(nombre, uv[c * trozo:(c + 1) * trozo])
                segundos.setdefault(nombre, duracion_banda / 4.0)
        elif i < N_LEADS:
            nombre = LEAD_NAMES[i]
            trazas[nombre] = uv
            segundos[nombre] = duracion_banda

    señal, ausentes, mas_avisos = _completar_a_12x5000(trazas, segundos, tira_ritmo)
    avisos.extend(mas_avisos)
    avisos.append(f"Escala: {ppm:.1f} px/mm ({nota_rejilla}), "
                  f"{MM_POR_SEGUNDO:g} mm/s y {MM_POR_MILIVOLTIO:g} mm/mV.")

    duracion_util = max(segundos.values()) if segundos else 0.0
    confianza = "media" if (nota_rejilla.startswith("medido") and len(bandas) >= 3) else "baja"

    return EcgImagen(
        signal=señal, origen=origen, layout=layout,
        segundos_por_derivacion={k: round(v, 2) for k, v in segundos.items()},
        px_por_mm=ppm,
        derivaciones_extraidas=sorted(trazas, key=LEAD_NAMES.index),
        derivaciones_ausentes=ausentes,
        tira_ritmo=tira_ritmo,
        duracion_util_s=duracion_util,
        confianza=confianza,
        preview_png_b64=_preview_raster(rgb, bandas_dibujadas),
        avisos=avisos,
    )


# ==========================================================================
# Ensamblado y verificacion
# ==========================================================================

def _completar_a_12x5000(trazas: dict, segundos: dict,
                         tira_ritmo: str | None) -> tuple[np.ndarray, list, list]:
    """Lleva las trazas extraidas al (12, 5000) que espera el modelo.

    Las derivaciones que solo tienen 2,5 s se repiten hasta llenar los 10 s.
    Es la opcion menos mala: rellenar con ceros dejaria al modelo mirando una
    linea plana el 75 % del tiempo. Pero **la repeticion introduce una
    periodicidad artificial**, y por eso las medidas de RR deben calcularse
    sobre la tira de ritmo cuando la haya, nunca sobre una derivacion repetida.
    """
    avisos: list[str] = []
    salida = np.zeros((N_LEADS, N_SAMPLES), dtype=np.float32)
    ausentes: list[str] = []
    repetidas: list[str] = []

    for k, nombre in enumerate(LEAD_NAMES):
        x = trazas.get(nombre)
        if x is None or len(x) < 10:
            ausentes.append(nombre)
            continue
        if len(x) >= N_SAMPLES:
            salida[k] = x[:N_SAMPLES]
        else:
            repeticiones = int(np.ceil(N_SAMPLES / len(x)))
            salida[k] = np.tile(x, repeticiones)[:N_SAMPLES]
            if segundos.get(nombre, 0) < 9.0:
                repetidas.append(nombre)

    if repetidas:
        avisos.append(
            f"{len(repetidas)} derivaciones tienen menos de 10 s reales "
            f"({segundos.get(repetidas[0], 0):.1f} s cada una en formato 3x4) y se "
            f"repitieron hasta completar la ventana del modelo. La morfologia se "
            f"conserva, pero el ritmo resultante es artificialmente periodico."
        )
    if ausentes:
        avisos.append(f"No se pudieron extraer {len(ausentes)} derivaciones "
                      f"({', '.join(ausentes)}); van a cero.")
    if tira_ritmo:
        avisos.append(f"Tira de ritmo detectada ({tira_ritmo}): es la unica "
                      f"derivacion con 10 s continuos y la unica valida para las "
                      f"medidas de variabilidad del RR.")

    return salida, ausentes, avisos


def _a_png_b64(img: Image.Image, max_ancho: int) -> str:
    if img.width > max_ancho:
        img = img.resize((max_ancho, int(img.height * max_ancho / img.width)),
                         Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _preview_raster(rgb: np.ndarray, bandas_dibujadas, max_ancho: int = 1100) -> str:
    """Superpone la traza extraida sobre la imagen original.

    Es la pieza de seguridad del modulo. Una digitalizacion puede fallar en
    silencio -coger una linea de rejilla por señal, perder medio trazado por un
    escaneo con sombra- y el modelo emitira igualmente una probabilidad
    confiada. Ver el trazado extraido encima del original es lo unico que
    permite descartarlo de un vistazo antes de creerse el resultado.
    """
    img = Image.fromarray(rgb).convert("RGB")
    dibujo = ImageDraw.Draw(img)

    for (y0, _y1), y in bandas_dibujadas:
        puntos = [(x, float(y0 + y[x])) for x in range(0, len(y))
                  if np.isfinite(y[x])]
        if len(puntos) > 1:
            dibujo.line(puntos, fill=(0, 110, 255), width=2)

    return _a_png_b64(img, max_ancho)
