# -*- coding: utf-8 -*-
"""Digitalizacion de la tira de ritmo en las impresiones del Mindray de la CCJN.

POR QUE UN LECTOR APARTE Y NO afdet/image_io.py
-----------------------------------------------
`image_io.py` es un digitalizador general: no sabe de que equipo viene la hoja,
asi que tiene que deducir la escala midiendo el periodo de la cuadricula y
deducir el formato contando bandas. Eso funciona sobre las impresiones que
genera `tools/ecg_a_imagen.py`, con las que se valido, y falla sobre estas: la
cuadricula del Mindray es de un gris muy tenue y la estimacion de px/mm sale
inestable. Medido sobre los primeros registros, daba duraciones de 26 s y 54 s
donde hay 10, y amplitudes de +-100.000 uV donde hay +-1.500.

Aqui no hace falta deducir nada. Las 528 hojas salen del mismo equipo con la
misma plantilla, y **estan a escala real**: el periodo de cuadricula medido es
11,80 px/mm frente a los 11,811 que impone la geometria de la pagina a 300 ppp
(300/25,4). Con la escala conocida y las calibraciones impresas al pie
-25 mm/s y 10 mm/mV- la conversion de pixeles a segundos y microvoltios es
aritmetica, no estimacion.

QUE SE EXTRAE
-------------
Solo la **tira de ritmo**, que es la cuarta fila y es derivacion II. Es lo unico
de la hoja con diez segundos continuos reales: las otras tres filas reparten el
tiempo entre cuatro columnas de 2,5 s cada una. Es tambien exactamente lo que
necesita el modelo de derivacion unica, que es el que corresponde a una entrada
de papel.

Las filas aparecen siempre a 209, 317, 423 y 534 pt del borde superior, pero no
se fijan: se localizan por el perfil de tinta y las constantes solo sirven de
comprobacion. Si una hoja se desvia mas de 12 pt de lo esperado se marca y no
se procesa en silencio.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pymupdf
from PIL import Image

#: Calibracion impresa al pie de cada hoja.
MM_POR_SEGUNDO = 25.0
MM_POR_MILIVOLTIO = 10.0

#: Posicion esperada de las cuatro filas, en puntos desde el borde superior.
#: Sirve de control, no de dato: la fila se busca y esto dice si lo encontrado
#: es plausible.
FILAS_ESPERADAS_PT = (209.0, 317.0, 423.0, 534.0)
TOLERANCIA_PT = 12.0

#: Media altura de la banda que se recorta alrededor de la linea base. 18 mm
#: cubre de sobra un QRS alto sin invadir la fila vecina, que esta a 38 mm.
MEDIA_BANDA_MM = 18.0

#: El pulso de calibracion ocupa el arranque de cada fila. En vez de detectarlo,
#: la ventana de 10 s se toma **desde el final**, que es donde la señal termina.
SEGUNDOS = 10.0
MUESTRAS = 5000                      # 10 s a 500 Hz, lo que espera el modelo

#: Umbral de tinta. La traza es negra; la cuadricula, gris claro.
UMBRAL_TINTA = 110


@dataclass
class TiraRitmo:
    senal_uv: np.ndarray             # (5000,) en microvoltios
    fila_pt: float
    desviacion_pt: float
    segundos_detectados: float
    columnas_vacias: int
    aviso: str = ""

    @property
    def fiable(self) -> bool:
        return (not self.aviso
                and self.desviacion_pt <= TOLERANCIA_PT
                and self.columnas_vacias < 0.05 * MUESTRAS)


def _rasterizar(datos: bytes, dpi: int) -> np.ndarray:
    doc = pymupdf.open(stream=datos, filetype="pdf")
    pix = doc[0].get_pixmap(dpi=dpi)
    img = np.array(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))
    doc.close()
    return img.astype(np.float32).mean(axis=2)


def _localizar_filas(traza: np.ndarray, dpi: int) -> list[int]:
    """Cuatro maximos del perfil de tinta, separados al menos 25 mm."""
    px_mm = dpi / 25.4
    y0 = int(140 / 72 * dpi)                     # por debajo de la cabecera
    perfil = traza[y0:].sum(axis=1).astype(float)
    ancho = max(int(2 * px_mm), 1)
    perfil = np.convolve(perfil, np.ones(ancho) / ancho, mode="same")

    picos: list[int] = []
    for i in np.argsort(-perfil):
        if all(abs(i - p) > 25 * px_mm for p in picos):
            picos.append(int(i))
        if len(picos) == 4:
            break
    return sorted(y0 + p for p in picos)


def leer_tira_ritmo(datos: bytes, dpi: int = 300) -> TiraRitmo:
    """Devuelve la derivacion II de la tira de ritmo, en microvoltios."""
    px_mm = dpi / 25.4
    gris = _rasterizar(datos, dpi)
    traza = gris < UMBRAL_TINTA

    filas = _localizar_filas(traza, dpi)
    if len(filas) < 4:
        return TiraRitmo(np.zeros(MUESTRAS, np.float32), 0.0, 999.0, 0.0,
                         MUESTRAS, f"solo {len(filas)} filas localizadas")

    y_fila = filas[-1]                            # la tira de ritmo es la ultima
    fila_pt = y_fila / dpi * 72
    desviacion = abs(fila_pt - FILAS_ESPERADAS_PT[-1])

    media = int(MEDIA_BANDA_MM * px_mm)
    banda = traza[max(0, y_fila - media): y_fila + media]
    columnas = np.where(banda.any(axis=0))[0]
    if columnas.size < 100:
        return TiraRitmo(np.zeros(MUESTRAS, np.float32), fila_pt, desviacion,
                         0.0, MUESTRAS, "sin tinta en la tira de ritmo")

    x_fin = int(columnas.max())
    segundos_detectados = (x_fin - columnas.min()) / px_mm / MM_POR_SEGUNDO
    ancho_10s = int(SEGUNDOS * MM_POR_SEGUNDO * px_mm)
    x_ini = max(int(columnas.min()), x_fin - ancho_10s)

    # Seguimiento de la traza por continuidad.
    #
    # El centroide de la tinta de cada columna no sirve: en un QRS la columna
    # tiene tinta en el pico y en la linea base a la vez, y el promedio se queda
    # a medio camino, de modo que la amplitud del R se pierde. Peor todavia, la
    # etiqueta "II" impresa al arranque de la tira es tinta negra a varios
    # milimetros de la traza y arrastra el centroide fuera de la señal.
    #
    # Se recorre columna a columna agrupando la tinta en segmentos contiguos y
    # quedandose con el segmento que continua al de la columna anterior. Dentro
    # de ese segmento se toma el extremo mas alejado de la linea base, que es lo
    # que conserva la altura del pico.
    recorte = banda[:, x_ini:x_fin + 1]
    n_col = recorte.shape[1]
    alto = recorte.shape[0]

    # Linea base de partida: la posicion mas frecuente de la tinta. En un ECG la
    # señal pasa la mayor parte del tiempo cerca del isoelectrico.
    ys_todos = np.where(recorte.any(axis=1))[0]
    base_inicial = float(np.median(ys_todos)) if ys_todos.size else alto / 2.0

    #: Salto maximo admisible entre columnas contiguas. 6 mm por columna es mas
    #: que la pendiente de cualquier QRS real a esta resolucion y corta el salto
    #: a un grupo de tinta ajeno.
    salto_max = 6.0 * px_mm

    centro = np.full(n_col, np.nan, dtype=np.float32)
    previo = base_inicial
    for j in range(n_col):
        ys = np.where(recorte[:, j])[0]
        if ys.size == 0:
            continue
        # Segmentos contiguos de la columna.
        cortes = np.where(np.diff(ys) > 1)[0] + 1
        segmentos = np.split(ys, cortes)
        # El segmento que continua la traza es el mas cercano al valor previo.
        seg = min(segmentos, key=lambda g: abs((g[0] + g[-1]) / 2.0 - previo))
        if abs((seg[0] + seg[-1]) / 2.0 - previo) > salto_max:
            continue                      # discontinuidad: se deja como hueco
        # Dentro del segmento, el extremo mas alejado de la linea base conserva
        # la amplitud del pico en vez de promediarla.
        arriba, abajo = float(seg[0]), float(seg[-1])
        elegido = arriba if abs(arriba - base_inicial) >= abs(abajo - base_inicial) else abajo
        centro[j] = elegido
        previo = (seg[0] + seg[-1]) / 2.0

    con_tinta = ~np.isnan(centro)
    vacias = int((~con_tinta).sum())
    if con_tinta.any():
        idx = np.arange(n_col)
        centro = np.interp(idx, idx[con_tinta], centro[con_tinta])
    else:
        centro = np.full(n_col, base_inicial, dtype=np.float32)

    # Pixeles -> microvoltios. La linea base es la mediana de la propia traza:
    # el centro geometrico de la banda se desplaza si la señal esta descentrada.
    base = float(np.median(centro))
    uv_por_px = (1.0 / px_mm) * (1000.0 / MM_POR_MILIVOLTIO)
    senal = (base - centro) * uv_por_px           # hacia arriba es positivo

    # Remuestreo a 500 Hz exactos.
    destino = np.linspace(0, senal.size - 1, MUESTRAS)
    senal = np.interp(destino, np.arange(senal.size), senal).astype(np.float32)

    return TiraRitmo(senal, fila_pt, desviacion, segundos_detectados, vacias)


def a_doce_derivaciones(senal_ii: np.ndarray) -> np.ndarray:
    """Coloca la tira en el canal de II y deja el resto en cero.

    El modelo de derivacion unica selecciona internamente el canal que le
    corresponde, asi que esta es la forma de entregarle la señal sin tocar su
    interfaz ni fingir derivaciones que el papel no tiene.
    """
    from afdet.config import LEAD_NAMES, N_LEADS, N_SAMPLES
    x = np.zeros((N_LEADS, N_SAMPLES), dtype=np.float32)
    x[LEAD_NAMES.index("II")] = senal_ii
    return x
