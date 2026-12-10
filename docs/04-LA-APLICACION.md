# 04 · La aplicación

Qué es, cómo levantarla, qué significa cada panel y dónde se equivoca.

La aplicación es el resultado principal de este trabajo. No es una demo del
modelo: es la herramienta, y el modelo es una de sus seis piezas.

---

## Levantarla

```bash
python -m webapp.app --port 5001
```

Abra `http://127.0.0.1:5001`.

Con los dos modelos declarados de forma explícita, que es como se midieron
los resultados:

```bash
python -m webapp.app --port 5001 \
    --run-dir modelos/entregable \
    --run-dir-imagen modelos/derivacion_ii
```

| Opción | Para qué |
|---|---|
| `--run-dir` | la corrida de 12 derivaciones, para entrada digital |
| `--run-dir-imagen` | la corrida de derivación II, para entrada en papel |
| `--sin-modelo-imagen` | arranca sin soporte de imagen |
| `--port`, `--host` | dónde escucha; por omisión `127.0.0.1:5000` |
| `--device` | `cpu` (por omisión) o `cuda` |
| `--debug` | recarga automática al editar; no lo use para medir tiempos |

Comprobar que está viva sin abrir el navegador:

```bash
curl -s http://127.0.0.1:5001/api/salud
```

```json
{"estado":"ok","modelo":"se_resnet1d","tarea":"afib_vs_rest",
 "clases":["No AFIB","AFIB"],"umbral":0.38746777176856995}
```

---

## Qué entra

Cuatro vías, y el sistema decide cuál usar mirando el archivo, no su
extensión.

| Vía | Entrada | Cómo se obtiene la señal |
|---|---|---|
| **CSV** | 12 columnas × 5.000 filas, o `.txt` | se lee directo |
| **DICOM** | IOD de forma de onda | se lee la secuencia de onda y sus unidades |
| **PDF vectorial** | hoja de un equipo o de un visor clínico | se extraen los trazos como vectores, sin rasterizar |
| **Imagen** | PNG, JPG, o PDF escaneado | umbralizado de Otsu, limpieza morfológica, seguimiento de traza |

La diferencia entre las dos últimas importa mucho y la aplicación se la dice:
en la vía vectorial la escala es **exacta** (72/25,4 = 2,835 px/mm, porque
PDF define el punto tipográfico) y no hay pérdida por umbralizado. En la vía
rasterizada hay que detectar la cuadrícula, estimar la escala y decidir qué
píxel pertenece a la traza, y cada uno de esos pasos añade error.

---

## Qué sale: los cinco paneles

Las capturas de referencia de cada panel están en
[`docs/evidencias/`](evidencias/).

### 1 · El veredicto

![veredicto](evidencias/03-veredicto-afib.png)

Cuatro números, no uno:

| | |
|---|---|
| **clase** | el lado del umbral en el que cayó |
| **probabilidad** | la salida de la red tras la sigmoide |
| **umbral** | el que viaja dentro del punto de control, no uno elegido aquí |
| **margen** | distancia al umbral — un margen de 0,002 y uno de 0,61 no son la misma decisión |

El margen está ahí a propósito. Una probabilidad de 0,39 con umbral 0,3875 es
técnicamente un positivo y en la práctica es un encogimiento de hombros. La
herramienta no esconde la diferencia detrás de una etiqueta.

### 2 · El trazado con los complejos marcados

![trazado](evidencias/07-trazado-con-complejos.png)

Las líneas verticales son los picos R que el detector encontró. **Este panel
es el primero que hay que mirar cuando un resultado no cuadra**: si las
marcas no caen sobre los complejos, los trece descriptores están calculados
sobre una serie de intervalos que no existe, y la probabilidad no significa
nada por correcta que sea la red.

### 3 · Los trece descriptores

![descriptores](evidencias/08-panel-de-descriptores.png)

Los mismos trece que entran en la rama densa del modelo, con su valor y su
unidad. No es un extra informativo: es **el criterio clínico que separa las
dos clases**, y es lo que permite discutir un resultado en lugar de
aceptarlo.

Para fibrilación, ritmo sinusal y aleteo respectivamente, los cuatro que más
hablan:

| | fibrilación | sinusal | aleteo |
|---|---|---|---|
| SDNN (ms) | 170,2 | 14,77 | 74,17 |
| RMSSD (ms) | 263,7 | 15,94 | 89,52 |
| pNN50 | 0,90 | 0,00 | 0,5625 |
| cociente de Poincaré | 1,22 | 0,6367 | 0,7533 |

Y el que casi no habla: la frecuencia cardíaca media (78,3 / 61,4 / 107,7
lpm), que es lo primero que mira un equipo convencional.

> **La entropía muestral sale 0 siempre.** Con 10 a 18 intervalos en una
> ventana de diez segundos, el conteo de coincidencias de plantillas cae a
> cero y la función devuelve cero por su propia guarda. Es un descriptor para
> series largas. En esta ventana **son doce de los trece los que trabajan**, y
> está declarado así en lugar de presentar un cero constante como si midiera
> algo.

### 4 · La fiabilidad

La aplicación emite su propio juicio sobre si los descriptores son
comparables con los valores con los que el modelo se entrenó, y lo rebaja
cuando no lo son. Ejemplo real, con un DICOM a 250 Hz:

> **Fiabilidad reducida.** El registro se adquirió a 250 Hz y el modelo se
> entrenó a 500 Hz: los intervalos RR quedan cuantizados a 4,0 ms en vez de
> 2,0 ms. RMSSD, pNN50 y los índices de Poincaré no son comparables con los
> valores de referencia.

### 5 · La digitalización, cuando la entrada es papel

![digitalización](evidencias/09-digitalizacion-desde-pdf.png)

Vía empleada, formato detectado, escala, confianza, tira de ritmo, y —el dato
que más importa— **los segundos reales de cada derivación**:

```
 10.0 s  ->   1 derivación: II
  2.5 s  ->  11 derivaciones: I, aVR, V1, V4, aVL, V2, V5, III, aVF, V3, V6
```

En un formato 3×4 solo la tira de ritmo tiene los diez segundos. Las otras
once tienen 2,5 s y se repiten hasta llenar la ventana de 5.000 muestras,
lo que introduce una periodicidad artificial. **Por eso toda entrada en papel
se enruta al modelo de derivación II**, y la aplicación dice por qué:

> Entrada digitalizada de imagen: se usa el modelo de la tira de ritmo, que
> es lo único que el papel aporta con tiempo continuo real.

---

## Tiempos medidos

En CPU, Apple M2, incluyendo lectura del archivo y respuesta JSON:

| Entrada | Tiempo |
|---|---|
| CSV de 12 derivaciones | 2,0 s (incluye el render del navegador) |
| PDF vectorial, por la API | **0,21 s de mediana** (mín. 0,16; máx. 0,66) |
| DICOM | 2,4 s |
| Imagen rasterizada | 3,8 s |

Las cifras de la segunda fila salen de pasar los veinte PDF de demostración
por `/api/predecir`: `python experimentos/09_lote_de_demostracion.py`.

---

## La API

Una sola ruta hace el trabajo.

```bash
curl -s -F "archivo=@datos/demos/ecg_04.pdf" \
     http://127.0.0.1:5001/api/predecir | python -m json.tool
```

La respuesta trae:

| Campo | Qué es |
|---|---|
| `archivo`, `formato` | lo que llegó |
| `prediccion` | `clase`, `probabilidad`, `umbral`, `margen`, `clases` |
| `hrv`, `hrv_orden` | los trece descriptores y su orden canónico |
| `hrv_fiabilidad` | nivel, si es fiable, y el motivo cuando no lo es |
| `imagen` | vía, formato, escala, confianza, segundos por derivación |
| `dicom` | metadatos relevantes cuando la entrada es DICOM |
| `modelo` | nombre, derivaciones, corrida, y **el motivo del enrutamiento** |
| `trazado` | señal para dibujar, frecuencia de muestreo y posición de los picos R |
| `aviso` | los avisos que el sistema quiere que usted lea |

Que la API devuelva el motivo del enrutamiento y los avisos, y no solo la
probabilidad, es deliberado: cualquier cosa que consuma esta API recibe
también las condiciones en las que ese número es válido.

---

## Dónde se equivoca

Esto no es una sección de descargo. Es el resultado.

### 1 · El aleteo auricular

**El modelo marca positivo el 41 % de los aleteos.** El 83 % de sus falsos
positivos son arritmias auriculares. Sobre ritmo sinusal la tasa de falso
positivo es inferior al 1 %.

Pruébelo: arrastre `datos/demos/ecg_16.pdf` (aleteo, p = 0,8225, **falso
positivo**) y luego `ecg_05.pdf` (aleteo, p = 0,0000, correcto). Compare los
dos paneles de descriptores.

La explicación no es «el modelo se confundió». Es que el modelo decide sobre
la **irregularidad del intervalo entre latidos**, y un aleteo con conducción
auriculoventricular variable produce exactamente esa irregularidad. El error
es una consecuencia directa de aquello en lo que el sistema se apoya, no un
accidente del entrenamiento. Un sistema que acertara en estos casos tendría
que mirar la actividad auricular, que es precisamente lo que una ventana de
diez segundos de una sola tira de ritmo no da.

### 2 · La entrada en imagen no está caracterizada

El sistema digitaliza PDF e imágenes y da una probabilidad. **No existe en
este trabajo un conjunto de ECG en imagen con etiqueta de referencia** con el
que medir el desempeño de esa vía. Lo que sí está medido es el error de
digitalización —imprimiendo una señal conocida y volviéndola a leer, con
`experimentos/05_digitalizar_una_hoja.py --generar-desde-csv`— y el efecto de
ese error sobre la probabilidad: desplazamiento mediano de 0,2303 y 37 de 120
cambios de lado del umbral.

### 3 · El umbral viaja con el modelo, no con la población

Se fijó por el índice de Youden sobre el conjunto de **validación** de una
cohorte hospitalaria china. Aplicarlo a otra población requiere recalibrar.
Sobre la cohorte colombiana, el mismo umbral de 0,7653 pasó de sensibilidad
0,966 a **0,375**.

### 4 · No es un dispositivo médico

Sin registro sanitario, sin evaluación prospectiva, sin validación clínica.
No debe intervenir en ninguna decisión asistencial.

---

## La versión que corre sin instalar nada

`app_autonoma/` es la herramienta en una sola página: los dos modelos
exportados a ONNX y ejecutados **en el navegador** con onnxruntime-web sobre
WebAssembly. 45 MB (46.723.695 bytes en 20 archivos), sin servidor, sin
Python, sin conexión. Se abre con doble clic en `ABRIR APP.command` (macOS) o
`abrir_app.bat` (Windows), o abriendo `index.html` directamente.

Todo el cálculo ocurre en el navegador: **ninguna señal sale del computador.**

Es la versión para enseñar la herramienta en una máquina que no es la suya —en
una sustentación, por ejemplo— y trae nueve registros de ejemplo
incorporados, uno por cada ritmo del conjunto de prueba.

**Lo que esta versión NO recibe: PDF ni fotos de ECG impresos.** Solo CSV y
TXT: la matriz de 5.000 × 12 (con cabecera o sin ella, y también
transpuesta) o una sola columna con la derivación II, en cuyo caso cambia
sola al modelo de derivación II. La digitalización del papel vive en
`afdet/image_io.py` y no es portable al navegador; para eso está la versión
con servidor.

La equivalencia numérica con la versión de servidor se verificó en tres
niveles: diferencia máxima de **2,4 × 10⁻⁴** en el logit, picos R idénticos y
descriptores con diferencia relativa menor de 10⁻⁶, y **1,7 × 10⁻⁷** de punta
a punta sobre los nueve registros. No es «parecido»: es el mismo cálculo en
otra aritmética.

| Pieza | Tamaño |
|---|---|
| `modelos/modelo_doce.onnx` (12 derivaciones, 3.482.562 parámetros) | 13,7 MB |
| `modelos/modelo_der2.onnx` (derivación II, 3.472.002 parámetros) | 13,6 MB |
| `ort/ort-wasm-simd-threaded.wasm` (motor de inferencia) | 11,8 MB |
| `index.html` (la aplicación entera, en un archivo) | 2,9 MB |
| `ejemplos/` (nueve registros, uno por ritmo) | 4,4 MB |
