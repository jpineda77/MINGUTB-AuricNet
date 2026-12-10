# 07 · Los datos

Qué es cada conjunto, de dónde sale, cómo obtenerlo y qué se puede y no se
puede concluir con él.

Las condiciones de uso del material clínico están en
[docs/08 · Ética y privacidad](08-ETICA-Y-PRIVACIDAD.md). Léalo antes de usar
`datos/ccjn/` o `datos/lectura_ciega/`.

---

## Resumen

| Conjunto | Qué es | n | En el repositorio |
|---|---|---|---|
| **Chapman–Shaoxing** | base pública con ritmo anotado por cardiólogo | 10.646 | **no**, se descarga |
| **Ejemplos** | un registro por ritmo, del conjunto de prueba | 9 | sí, `datos/ejemplos/` |
| **Demostración** | ECG impresos en PDF, con clave de verdad | 20 | sí, `datos/demos/` |
| **Cohorte CCJN** | ECG de una clínica colombiana, anonimizados | 528 | tablas sí; hojas en una *Release* |
| **Lectura ciega** | lectura por especialista, a ciegas | 124 | sí, `datos/lectura_ciega/` |
| **Corridas** | métricas y configuración de cada entrenamiento | 43 | sí, `resultados/corridas/` |

---

## 1 · Chapman–Shaoxing

La base con la que se entrenó y se midió el modelo.

| | |
|---|---|
| Registros | 10.646, uno por paciente |
| Derivaciones | 12 |
| Frecuencia | 500 Hz |
| Duración | 10 s (5.000 muestras) |
| Anotación | ritmo revisado por cardiólogo, en `Diagnostics.xlsx` |
| Procedencia | Chapman University y Shaoxing People's Hospital, China |
| Publicada en | *Scientific Data* 7:48 (2020) |

**No se redistribuye aquí.** Tres razones: no es nuestra y tiene su propia
fuente estable con su propia licencia; pesa 2,4 GB, lo que en un historial de
Git es irreversible; y no hace falta para nada de lo que este repositorio
ofrece probar, salvo reentrenar desde cero.

```bash
python datos/chapman_shaoxing/descargar.py
```

El script le da la fuente (la colección de figshare,
DOI `10.6084/m9.figshare.c.4560497.v2`), los nombres exactos que deben tener
las carpetas, y —cuando ya esté en disco— la verifica: cuenta los 10.646
registros, comprueba que cada uno tenga 5.000 filas y 12 columnas, y compara
firmas SHA-256 contra `checksums.txt`.

Hay una segunda versión en PhysioNet
(`A large scale 12-lead electrocardiogram database for arrhythmia study`,
DOI `10.13026/wgex-er52`, CC BY 4.0). **No es la misma base**: los autores la
pasaron a formato WFDB y la ampliaron a 45.152 registros añadiendo el Ningbo
First Hospital. Los resultados de este trabajo se calcularon sobre los 10.646
registros en CSV de figshare, y `afdet/data.py` no lee WFDB sin adaptación.

### Las dos tareas

El código define varias; el documento usa dos.

| Tarea | Positivo | Negativo | n |
|---|---|---|---|
| `afib_vs_rest` (principal) | AFIB | todo lo demás | 1.780 vs 8.866 |
| `af_vs_afib` (auxiliar) | AFIB | AF (aleteo) | 1.780 vs 445 |

La principal es la que corresponde literalmente al título del trabajo. La
auxiliar existe porque el aleteo es el modo de fallo, y plantearla como tarea
aparte permite medir cuánto de ese fallo es separable en principio.

### Las particiones

```
train  7.452    val  1.597    test  1.597
```

Estratificadas por clase, deterministas dada la semilla, y **en tres vías, no
dos**. Lo segundo importa: el script del que partió este trabajo pasaba el
conjunto de prueba como `validation_data` y además lo usaba para la parada
temprana, es decir, elegía el modelo mirando el mismo conjunto con el que
después reportaba. Aquí el conjunto de prueba se abre una sola vez, al final.

En esta base cada archivo corresponde a un paciente distinto, así que
estratificar por clase basta y no hace falta agrupar por sujeto.

### Qué se redistribuye de ella, y qué no

`modelos/*/predictions_test.csv` trae, junto a la predicción, las columnas de
metadatos de `Diagnostics.xlsx` para los 1.597 registros de prueba
(`VentricularRate`, `QRSDuration`, `PatientAge`, `Gender`…). Son datos que sus
autores publican abiertamente, y están aquí porque sin ellos no se puede
recalcular ni auditar nada. **Si los usa, cite la base**; la cita exacta está
en [`LICENSE-DATOS.md`](../LICENSE-DATOS.md) y en
[`CITATION.cff`](../CITATION.cff).

---

## 2 · Los nueve registros de ejemplo

`datos/ejemplos/`, 4,4 MB. Uno por ritmo, tomados del conjunto de prueba, en
el formato de la base: CSV de 5.000 × 12.

| Clave del experimento | Archivo | Ritmo |
|---|---|---|
| `afib` | `AFIB - Fibrilación auricular.csv` | fibrilación auricular |
| `sinusal` | `SR - Ritmo sinusal.csv` | ritmo sinusal |
| `aleteo` | `AF - Flutter auricular.csv` | aleteo auricular |
| `bradicardia` | `SB - Bradicardia sinusal.csv` | bradicardia sinusal |
| `taquicardia` | `ST - Taquicardia sinusal.csv` | taquicardia sinusal |
| `arritmia_sinusal` | `SA - Arritmia sinusal.csv` | arritmia sinusal |
| `taq_auricular` | `AT - Taquicardia auricular.csv` | taquicardia auricular |
| `taq_supraventricular` | `SVT - Taquicardia supraventricular.csv` | taquicardia supraventricular |
| `reentrada_nodal` | `AVNRT - Taquicardia por reentrada nodal.csv` | reentrada nodal |

Más dos archivos para probar las otras vías de entrada:

| Archivo | Para qué |
|---|---|
| `AFIB - solo derivacion II.csv` | una sola columna: lo que entrega un Holter o una tira de ritmo ya digitalizada |
| `ejemplo.dcm` | DICOM de forma de onda, **sintético**, 12 canales a 250 Hz y 8 s |

`ejemplo.dcm` no procede de ningún paciente: se generó a partir de un registro
de la base pública con `tools/csv_a_dicom.py`, y está a 250 Hz y 8 s a
propósito, para que se vea cómo el sistema remuestrea, rellena y **rebaja su
juicio de fiabilidad**:

```bash
python experimentos/06_clasificar_un_registro.py --archivo datos/ejemplos/ejemplo.dcm
```

```
    frecuencia original  250 Hz (8.0 s, 12 canales en el archivo)
    Remuestreado de 250 Hz a 500 Hz.
    El registro dura solo 8.0 s; se rellena hasta 10 s. El modelo fue
    entrenado con 10 s y el resultado es menos fiable.
    Probabilidad = s(z)           0.990334
```

Para generar otros —y probar qué pasa con menos canales, otra frecuencia u
otra duración:

```bash
python tools/csv_a_dicom.py "datos/ejemplos/AFIB - Fibrilación auricular.csv" \
       /tmp/prueba.dcm --fs 250 --fuente raw
python tools/csv_a_dicom.py "datos/ejemplos/SR - Ritmo sinusal.csv" \
       /tmp/dos_derivaciones.dcm --leads I II --fuente raw
```

`--fuente raw` es necesario porque estos CSV traen la fila de cabecera con los
nombres de las derivaciones; sin esa opción el lector espera el formato sin
cabecera de `ECGDataDenoised`.

Nueve registros no son una muestra de nada. Están para que los experimentos
funcionen sin descargar 2,4 GB y para ver el comportamiento del sistema sobre
ritmos con frecuencias muy distintas:
`python experimentos/06_clasificar_un_registro.py --todos`.

---

## 3 · Los veinte ECG de demostración

`datos/demos/`, 20 PDF más `clave.csv`. Cada PDF es un registro del conjunto
de prueba **impreso a papel** en formato 3×4, es decir, el mismo tipo de
entrada que la herramienta recibe en la práctica.

Composición, deliberadamente desequilibrada:

| | n |
|---|---|
| Fibrilación auricular | 10 |
| Aleteo auricular | 4 |
| Ritmo sinusal, bradicardia, taquicardia sinusal | 3 |
| Taquicardia supraventricular, taquicardia auricular, arritmia sinusal | 3 |

Y por el papel que juegan:

| Nota en la clave | n |
|---|---|
| caso representativo | 10 |
| aleteo: **falso positivo** | 3 |
| falso negativo: el modelo la pierde | 2 |
| limítrofe: acierta por poco | 2 |
| los tres restantes, un ritmo cada uno | 3 |

`clave.csv` trae, por registro: el ritmo real, la clase, el registro de origen
en la base, la predicción desde el PDF, la probabilidad, el umbral, si acierta
y la nota.

**Es un conjunto de verificación, no de evaluación.** Está armado con los
casos difíciles a propósito. Los 15 aciertos de 20 son el retrato de dónde el
sistema se rompe; el desempeño está medido sobre los 1.597 registros de prueba
y es AUROC 0,9967.

Su función real es otra: las veinte probabilidades de `clave.csv` se
calcularon en una máquina y un sistema operativo distintos de los suyos. Que
coincidan a cuatro decimales cuando usted ejecuta
`experimentos/09_lote_de_demostracion.py` es la prueba de reproducibilidad más
fuerte que el repositorio puede darle sin que usted reentrene nada.

---

## 4 · La cohorte CCJN

528 electrocardiogramas de la Clínica Cardiovascular Jesús de Nazareth
(Cartagena, Colombia), de 218 pacientes, adquiridos entre junio y septiembre
de 2026 y recogidos en un estudio retrospectivo sin riesgo.

**Esta es la validación externa**: el modelo se entrenó en una cohorte
hospitalaria china y aquí ve, por primera vez, otra población, otro equipo,
otro filtro de adquisición y el papel como único soporte.

### Qué hay en el repositorio

`datos/ccjn/tablas/`, nueve CSV:

| Archivo | Filas | Qué es |
|---|---|---|
| `cohorte_ccjn.csv` | 528 | una fila por registro: medidas del equipo, su interpretación, la etiqueta de sospecha |
| `predicciones_ccjn.csv` | 528 | probabilidad, logit, descriptores de RR, diagnóstico de la extracción |
| `recalibracion_umbral.csv` | 4 | sensibilidad y especificidad en cuatro escenarios de umbral |
| `revision_cardiologo.csv` | 124 | el formulario de la lectura ciega, **con la columna de respuesta vacía** |
| `diagnostico_caida.csv` | 4 | un factor por fila, cómo se midió, y el veredicto |
| `diagnostico_irregularidad.csv` | 6 | SDNN, pNN50 e índice de irregularidad por grupo |
| `verificacion_phi.csv` | 528 | verificación de ausencia de identificadores, registro por registro |
| `verificacion_phi_imagenes.csv` | 528 | lo mismo sobre las imágenes |
| `control_de_divulgacion.json` | — | qué agrupó y qué suprimió el control de divulgación |

Las **528 hojas en PDF** (719 MB) se publican como adjunto de una *Release*,
no dentro del repositorio: un adjunto se puede borrar de verdad; un archivo en
el historial de Git sobrevive en cada clon y en cada bifurcación.

### Composición

| | |
|---|---|
| Registros | 528 |
| Pacientes | 218 |
| Periodo | junio a septiembre de 2026 |
| Ritmo del equipo: sinusal | 246 |
| Ritmo del equipo: AFIB | 84 |
| Taquicardia sinusal / bradicardia / arritmia sinusal | 46 / 16 / 15 |
| Indeterminado | 4 |
| Etiqueta de sospecha de FA (del equipo) | 93 de 528 |
| Extracción fiable | 500 de 528 (28 con error de digitalización) |

### El primer resultado, y por qué no es el último

Sobre la **cohorte analítica** —398 registros, los que tienen extracción
fiable, probabilidad y ritmo del equipo— con el umbral original de 0,7653:

| | |
|---|---|
| AUROC | 0,801 |
| Sensibilidad | **0,375** |
| Especificidad | 0,9874 |
| VPP | 0,8824 |
| VP / FN / FP / VN | 30 / 50 / 4 / 314 |

Reprodúzcalo:

```bash
python experimentos/07_barrer_el_umbral.py \
    --predicciones datos/ccjn/tablas/predicciones_ccjn.csv
```

El mismo umbral que da sensibilidad 0,966 sobre la base pública da 0,375
aquí. `diagnostico_caida.csv` descompone la caída por factores —filtro de
adquisición distinto, error de digitalización, cambio de espectro de
pacientes, una sola derivación— y `tools/ablacion_dominio.py` los reproduce
sobre la base pública, que es donde cada uno se puede aislar.

**Pero esa sensibilidad de 0,375 se midió contra la interpretación del propio
electrocardiógrafo**, y eso es lo que la lectura ciega puso a prueba.

---

## 5 · La lectura ciega

`datos/lectura_ciega/`. 124 de los 528 registros, leídos por una médica
internista **a ciegas**: sin ver la interpretación del equipo ni la
probabilidad del modelo. Si hubiera visto cualquiera de las dos, su lectura
habría dejado de servir como patrón de referencia.

### Cómo se eligieron los 124

Muestreo estratificado con pesos, para cubrir las celdas que importan sin
leer las 528:

| Estrato | n | Por qué |
|---|---|---|
| `desacuerdo_equipo_si` | 50 | el equipo dice FA y el modelo no |
| `control_coinciden` | 40 | los dos coinciden: control |
| `sin_ritmo_equipo` | 30 | el equipo no reporta ritmo |
| `desacuerdo_modelo_si` | 4 | el modelo dice FA y el equipo no |

84 pacientes distintos. 494 de los 528 registros quedan representados por los
pesos de muestreo; 28 no se pudieron digitalizar y quedan fuera. Una celda
—«sin ritmo del equipo, equipo positivo, modelo negativo»— quedó sin lectura y
se declara como tal.

### Qué dijo la lectura

| | |
|---|---|
| Registros leídos | 124 |
| Evaluables | 120 |
| Pacientes | 84 |
| Calidad buena / aceptable / insuficiente | 109 / 12 / 3 |
| Confianza alta / baja | 122 / 2 |
| **Fibrilación auricular confirmada** | **2** |
| Ritmo sinusal | 71 |
| Bradicardia sinusal / taquicardia sinusal | 15 / 9 |
| Ritmo de la unión / de marcapasos / auricular ectópico | 5 / 3 / 1 |
| Otro | 16 |
| No evaluable | 3 |

### El hallazgo

**El equipo marcó 55 de los 124 registros leídos. La especialista confirmó
fibrilación auricular en 2.**

| | VPP crudo | VPP ponderado a la cohorte | IC 95 % |
|---|---|---|---|
| El electrocardiógrafo | 0,0364 (2 de 55) | 0,0751 | 0,0177 – 0,2842 |
| El modelo | 0,0500 (1 de 20) | 0,1160 | 0,0238 – 0,4621 |

Y la concordancia, medida con el kappa de Cohen:

| | kappa |
|---|---|
| equipo contra especialista | **0,039** |
| modelo contra especialista | **0,0625** |
| modelo contra equipo (sobre la cohorte) | 0,398 |

Un kappa de 0,04 es concordancia nula. **El patrón de referencia contra el que
se midió la sensibilidad de 0,375 era incorrecto en la mayoría de los casos
que declaraba positivos.** Esa sensibilidad no mide la capacidad del modelo
para detectar fibrilación auricular: mide su capacidad para reproducir las
etiquetas de un electrocardiógrafo cuyo VPP en esta cohorte es del 4 al 8 %.

La prevalencia real estimada, con los pesos del muestreo, es **0,033**
(IC 95 %: 0,009 – 0,090), unos 16 de los 494 registros representados.

### Lo que deliberadamente no se reporta

El archivo `metricas_validacion_externa.json` trae una lista llamada
`no_se_reporta`, y ahí está la honestidad del capítulo:

- la sensibilidad del modelo;
- la sensibilidad del equipo;
- el VPN del equipo;
- el kappa modelo/equipo sobre la muestra.

**Con dos positivos confirmados no se puede estimar una sensibilidad.**
Cualquier cifra que se publicara tendría un intervalo de confianza que iría de
casi cero a casi uno, y presentarla como resultado sería un número con
apariencia de dato. No está en el documento, no está en el repositorio, y
`no_se_reporta` lo dice por su nombre.

El mismo archivo trae `registros_a_aclarar`: siete lecturas con
inconsistencias internas —marcadas «no evaluable» pero con calidad «buena»,
o respuesta «no» a fibrilación con ritmo anotado «no evaluable»— listadas con
su motivo en lugar de resueltas a conveniencia.

### Qué hay en la carpeta

| Archivo | Qué es |
|---|---|
| `INSTRUCTIVO DE LECTURA.pdf` | lo que se le entregó a la especialista |
| `FORMATO DE LECTURA - 124 ECG CCJN.xlsx` | el formulario en blanco |
| `resultados/LECTURA CARDIOLOGA - transcripcion.csv` | las 124 respuestas |
| `resultados/CRUCE 124 - lectura, modelo y equipo.csv` | las tres opiniones una al lado de la otra, con el estrato y el peso |
| `resultados/SEGUNDA TANDA - 34 registros.csv` | la segunda ronda |
| `resultados/metricas_validacion_externa.json` | el diseño, los pesos, las métricas, los kappas y la lista de lo que no se reporta |

Las **124 hojas en blanco** (158 MB) van en la *Release*, igual que las de la
cohorte. **No llevan la interpretación del equipo impresa**: si la llevaran,
la lectura habría perdido su valor como referencia, y quien repita el ejercicio
con esas hojas obtiene una lectura comparable.

---

## 6 · Las corridas de entrenamiento

`resultados/corridas/`, 43 carpetas, de las cuales 38 con métricas de prueba. De cada una:
`metrics_test.json`, `report_test.txt`, `training.json` (con el `config`
completo, que es lo que hace la corrida reproducible) y `splits.json`.

**Sin los pesos**: son 13,4 MB por corrida, 396 MB en total. Los dos puntos de
control que sí se publican son los dos desplegados, en `modelos/`.

Para reproducir cualquiera:

```bash
python -c "
import json
print(json.dumps(json.load(open('resultados/corridas/<nombre>/training.json'))['config'], indent=2))
"
```

y pasarle esa configuración a `python -m afdet.train`.

---

## Lo que no existe

Para que nadie lo busque: **no hay en este trabajo un conjunto de
electrocardiogramas en imagen con etiqueta de referencia.** Por eso el
desempeño sobre entrada de imagen no está caracterizado. Lo que sí está medido
es el error de digitalización, imprimiendo una señal conocida y volviéndola a
leer, y su efecto sobre la probabilidad. Construir ese conjunto es el trabajo
siguiente más útil que este repositorio sugiere.
