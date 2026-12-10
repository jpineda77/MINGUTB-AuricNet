# 06 · Reproducir el documento

De cada cifra del documento al archivo o al comando que la produce.

Si quiere verificar un número concreto, búsquelo aquí. Si no está, abra un
*issue*: la ausencia de una cifra en esta tabla es un defecto de este
documento, no un secreto.

---

## Lo que está medido y lo que está incluido

El repositorio no le pide creer ninguna tabla. Para cada resultado publicado
hay tres niveles de verificación, y los tres están aquí:

1. **La métrica agregada**, en un JSON (`metrics_test.json`).
2. **Las predicciones individuales**, en un CSV con una fila por registro
   (`predictions_test.csv`), con las que usted puede recalcular cualquier
   métrica desde cero.
3. **Un experimento que la recalcula** delante de usted
   (`experimentos/07_barrer_el_umbral.py`).

---

## Las dos corridas desplegadas

| | `modelos/entregable/` | `modelos/derivacion_ii/` |
|---|---|---|
| nombre de la corrida | `afib_vs_rest__se_resnet1d_hrv__entregable` | `afib_vs_rest__se_resnet1d_hrv_II__seed5` |
| derivaciones | las 12 | solo II |
| semilla | 1 | 5 |
| parámetros | 3.482.562 | 3.472.002 |
| mejor época | 34 (de 46 corridas, parada temprana en 46) | 35 |
| AUPRC de validación | 0,98473 | — |
| **umbral** | **0,38747** | **0,76532** |
| para qué se usa | entrada digital (CSV, DICOM) | entrada en papel y validación externa |

Ambas con `balance = pos_weight`, `threshold_rule = youden`, `use_hrv = True`,
tope de 60 épocas y las mismas particiones: 7.452 / 1.597 / 1.597.

---

## Desempeño sobre el conjunto de prueba

**Fuente:** `modelos/entregable/metrics_test.json`
**Recalculable con:** `python experimentos/07_barrer_el_umbral.py`

| Métrica | Valor | IC 95 % |
|---|---|---|
| AUROC | 0,99669 | 0,99476 – 0,99835 |
| AUPRC | 0,98082 | 0,96841 – 0,99126 |
| Sensibilidad | 0,99251 | 0,98127 – 1,0 |
| Especificidad | 0,97594 | 0,96765 – 0,98421 |
| VPP | 0,89226 | 0,85900 – 0,92553 |
| VPN | 0,99846 | 0,99615 – 1,0 |
| F1 | 0,93972 | 0,92041 – 0,95841 |
| MCC | 0,92877 | 0,90638 – 0,95053 |
| Exactitud balanceada | 0,98422 | 0,97710 – 0,99023 |
| Brier | 0,01747 | — |

Matriz de confusión, con umbral 0,38747, sobre n = 1.597 (prevalencia
0,16719, es decir 267 positivos):

| | predicho negativo | predicho positivo |
|---|---|---|
| **real negativo** | VN = 1.298 | FP = 32 |
| **real positivo** | FN = 2 | VP = 265 |

Para la corrida de derivación II, con umbral 0,76532: AUROC 0,99599, AUPRC
0,97630, sensibilidad 0,97378, especificidad 0,97895, VPP 0,90278, MCC
0,92467, Brier 0,02019, con VP = 260, VN = 1.302, FP = 28, FN = 7.

**Comprobarlo usted mismo:**

```bash
python -c "
import json, pandas as pd
m = json.load(open('modelos/entregable/metrics_test.json'))
d = pd.read_csv('modelos/entregable/predictions_test.csv')
tau = m['threshold']
tp = int(((d.y_true==1) & (d.y_prob>=tau)).sum())
fn = int(((d.y_true==1) & (d.y_prob< tau)).sum())
fp = int(((d.y_true==0) & (d.y_prob>=tau)).sum())
tn = int(((d.y_true==0) & (d.y_prob< tau)).sum())
print('recalculado:', tp, tn, fp, fn)
print('publicado:  ', m['tp'], m['tn'], m['fp'], m['fn'])
print('sensibilidad', tp/(tp+fn), 'vs', m['sensitivity'])
"
```

---

## El modelo: arquitectura y recuentos

**Fuente:** los pesos mismos, instrumentados.
**Verificable con:** `python scripts/verificar_entorno.py`

| Cifra del documento | Valor | Dónde |
|---|---|---|
| Parámetros, 12 derivaciones | 3.482.562 | `verificar_entorno.py` lo cuenta |
| Parámetros, derivación II | 3.472.002 | ídem con `modelos/derivacion_ii` |
| Parámetros, SE-ResNet1D sin rama de RR | 3.411.105 | Anexo A |
| Parámetros, BaselineCNN | 348.865 | Anexo A |
| Parámetros, BaselineCNN + RR | 387.554 | Anexo A |
| Campo receptivo, SE-ResNet1D | 1.291 muestras = 2.582 ms | Anexo A, tabla de campo receptivo |
| Campo receptivo, BaselineCNN | 62 muestras = 124 ms | ídem |
| Módulos con estado | 74 | tabla capa por capa del Anexo A |

La tabla capa por capa del Anexo A —74 filas— **no se escribió a mano**: se
generó instrumentando una pasada hacia delante real con ganchos de PyTorch.
Los detalles están en [docs/09 · La arquitectura](09-ARQUITECTURA.md).

Los 6.511 valores restantes del punto de control son estado, no parámetros:
las estadísticas de BatchNorm y los dos vectores de 13 posiciones
(`hrv_mean`, `hrv_std`) con los que se estandarizan los descriptores de RR.
Contándolo todo salen 3.489.073, y de ahí que convenga decir qué se cuenta.

---

## El balanceo de clases

**Fuente:** `resultados/ablacion_balanceo.json`
**Ver sin entrenar:** `python experimentos/08_comparar_balanceo.py --solo-tabla`
**Reproducir:** `python scripts/ablacion_balanceo.py --preparar` y luego `--epocas 8`

| estrategia | factor | AUROC | sens | espec | FP | VPP | MCC | umbral |
|---|---|---|---|---|---|---|---|---|
| sin balanceo | 1,00 | 0,9907 | 0,9551 | 0,9707 | 39 | 0,8673 | 0,8913 | 0,603 |
| `pos_weight` | 4,98 | 0,9921 | 0,9625 | 0,9737 | 35 | 0,8801 | 0,9038 | 0,939 |
| sobremuestreo | 4,98 | 0,9918 | 0,9775 | 0,9662 | 45 | 0,8529 | 0,8947 | 0,413 |
| ambos a la vez | 24,81 | 0,9912 | 0,9963 | 0,9549 | 60 | 0,8160 | 0,8805 | 0,384 |

El `pos_weight` de la tarea principal es **4,98** y el de la tarea auxiliar
**0,25**, calculados como `n_neg / n_pos` **solo sobre el conjunto de
entrenamiento**.

**Condiciones de la ablación, declaradas:** una derivación, 250 Hz, 8 épocas,
semilla 1, particiones reales del proyecto. Reducida para que sea ejecutable
en horas. Con una sola semilla no se puede separar un efecto pequeño del
ruido, y por eso el documento la presenta como ablación controlada.

---

## El detector de QRS

**Verificable con:** `python experimentos/03_detector_paso_a_paso.py`

| Cifra | Valor |
|---|---|
| Banda del pasa-banda del detector | 5–15 Hz, Butterworth de orden 3 |
| Ventana de integración | 120 ms |
| Factor de umbral | 0,35 × percentil 98 de la señal integrada |
| Distancia refractaria | 250 ms (equivale a 240 lpm como tope) |
| Ventana de refinamiento | ±50 ms |
| Desplazamiento medio al refinar | 21,0 ms (en el registro de ejemplo) |

**Validación del detector**, re-ejecutada de forma independiente sobre una
muestra aleatoria de **502 registros** (semilla 7) de los 3.610 que tienen
referencia de QRS: 255 ritmo sinusal, 246 fibrilación, 1 taquicardia sinusal.

Contra el recuento de QRS del trabajo previo:

| | este detector | umbral absoluto |
|---|---|---|
| error absoluto medio | 2,83 latidos | 11,80 |
| mediana | 0 | 13,0 |
| dentro de ±1 latido | 68,7 % | 6,8 % |

Contra la frecuencia ventricular que reporta el propio equipo, que es una
referencia independiente:

| | este detector | recuento previo |
|---|---|---|
| error absoluto medio | 3,02 lpm | 17,08 lpm |
| mediana | 2,0 | 3,0 |
| dentro de ±5 lpm | 93,8 % | 62,9 % |
| dentro de ±10 lpm | 98,6 % | 70,9 % |
| sesgo | −1,30 | +15,57 |
| correlación de Pearson | 0,905 | 0,535 |

**En 97 de 502 registros (19,3 %)** el recuento previo está más cerca del
**doble** de la frecuencia del equipo que de la frecuencia misma. En
exactamente esos registros, este detector queda a 2,0 lpm del equipo. La
conclusión no es que el detector nuevo gane por poco: es que **la referencia
heredada contaba cada latido dos veces**.

> La cifra de «1,3 latidos de error» que circulaba en un documento interno
> **no se reproduce** sobre una muestra aleatoria. El valor correcto es 2,83.
> Está corregido en el documento y anotado como tal.

---

## Los trece descriptores

**Verificable con:** `python experimentos/04_descriptores_hrv.py`

| # | descriptor | afib | sinusal | aleteo |
|---|---|---|---|---|
| 1 | n_latidos | 12 | 10 | 18 |
| 2 | frecuencia_cardiaca (lpm) | 78,27 | 61,36 | 107,7 |
| 3 | rr_medio (ms) | 766,5 | 977,8 | 556,9 |
| 4 | sdnn (ms) | 170,2 | 14,77 | 74,17 |
| 5 | rmssd (ms) | 263,7 | 15,94 | 89,52 |
| 6 | pnn50 | 0,90 | 0,00 | 0,5625 |
| 7 | cv_rr | 0,222 | 0,01511 | 0,1332 |
| 8 | entropia_shannon_rr | 0,7289 | 0,7324 | 0,8603 |
| 9 | entropia_muestral | 0 | 0 | 0 |
| 10 | poincare_sd1 | 186,1 | 11,22 | 63,11 |
| 11 | poincare_sd2 | 152,6 | 17,62 | 83,78 |
| 12 | poincare_ratio | 1,22 | 0,6367 | 0,7533 |
| 13 | indice_irregularidad | 0,304 | 0,008182 | 0,1185 |

El descriptor 9 vale cero en los tres: con 10 a 18 intervalos en una ventana
de diez segundos, el conteo de coincidencias de plantillas cae a cero y la
función devuelve cero por su propia guarda. **Son doce de los trece los que
trabajan**, y el documento lo declara como limitación.

---

## La digitalización del papel

**Verificable con:** `python experimentos/05_digitalizar_una_hoja.py`

| Cifra | Valor |
|---|---|
| Escala en la vía vectorial | 2,835 px/mm (= 72/25,4, exacta por definición de PDF) |
| Formato detectado en las hojas de demostración | 3×4 |
| Derivaciones con 10 s reales en 3×4 | **1** (la tira de ritmo) |
| Derivaciones con 2,5 s | 11 |
| Desplazamiento mediano de la probabilidad por digitalización | 0,2303 |
| Registros que cambian de lado del umbral | 37 de 120 |

Las dos últimas se obtienen con el viaje de ida y vuelta —imprimir una señal
conocida y volverla a leer—, que es la única forma de medirlo:
`python experimentos/05_digitalizar_una_hoja.py --generar-desde-csv`.

---

## El lote de demostración

**Fuente:** `datos/demos/clave.csv`
**Verificable con:** `python experimentos/09_lote_de_demostracion.py`

| Cifra | Valor |
|---|---|
| Registros | 20 PDF |
| Coincidencia con la clave | 20 de 20, a cuatro decimales |
| Aciertos de clasificación | 15 de 20 |
| Vía detectada | `pdf_vectorial` en los 20 |
| Modelo usado | derivación II en los 20 |
| Tiempo por registro | mediana 0,21 s; mín. 0,16; máx. 0,66 |

Los cinco errores: tres aleteos marcados positivos (`ecg_16` p = 0,8225,
`ecg_17` p = 0,8803, `ecg_18` p = 0,9360), una fibrilación de baja amplitud
(`ecg_11` p = 0,0019) y una con respuesta ventricular regularizada
(`ecg_12` p = 0,0957).

---

## La validación externa

**Fuente:** `datos/ccjn/tablas/`
**Verificable con:**
`python experimentos/07_barrer_el_umbral.py --predicciones datos/ccjn/tablas/predicciones_ccjn.csv`

| Cifra | Valor | Archivo |
|---|---|---|
| Registros de la cohorte | 528 | `cohorte_ccjn.csv` |
| Pacientes | 218 | ídem |
| Cohorte analítica | 398 de 528 | el experimento 7 aplica los criterios |
| Prevalencia de sospecha de FA | 0,201 (80 de 398) | ídem |
| AUROC en la cohorte | 0,801 | `recalibracion_umbral.csv` |
| Sensibilidad con el umbral original (0,7653) | **0,375** | ídem |
| Especificidad | 0,9874 | ídem |
| VPP | 0,8824 | ídem |
| VP / FN / FP / VN | 30 / 50 / 4 / 314 | ídem |
| Registros leídos a ciegas | 124 | `revision_cardiologo.csv` |
| Desplazamiento por digitalización | mediana 0,2303 | tabla del papel, cap. 9 |
| Registros que cambian de lado | 37 de 120 | ídem |

Los tres criterios de inclusión de la cohorte analítica —extracción fiable,
probabilidad presente y ritmo del equipo presente— los aplica el experimento
7 automáticamente, y su salida reproduce la primera fila de
`recalibracion_umbral.csv`.

El diagnóstico de por qué cae el desempeño está en
`datos/ccjn/tablas/diagnostico_caida.csv`, con un factor por fila, cómo se
midió y el veredicto; `tools/ablacion_dominio.py` lo reproduce sobre la base
pública, que es donde se puede aislar cada factor.

**La lectura ciega cambia la interpretación de todo lo anterior**, y está
contada completa en [docs/07 · Los datos](07-LOS-DATOS.md). En resumen: el
patrón de referencia contra el que se midió esa sensibilidad de 0,375 era la
interpretación del propio electrocardiógrafo, y la lectura por especialista
mostró que era incorrecta en la mayoría de los casos que declaraba positivos.

---

## Las corridas completas

El documento compara más de dos corridas: ablaciones de arquitectura, de rama
de RR, de semilla, de derivación. `scripts/armar_repositorio.command` copia
las **43 corridas** de `artifacts/` a `resultados/corridas/`, con
`metrics_test.json`, `report_test.txt`, `training.json` y `splits.json` de
cada una — **sin los pesos**, que son 13,4 MB por corrida y 396 MB en total.

Cada una se reproduce con el `config` que su propio `training.json` contiene:

```bash
python -c "
import json
print(json.dumps(json.load(open('resultados/corridas/<nombre>/training.json'))['config'], indent=2))
"
```

Los dos puntos de control que sí se publican son los dos desplegados, en
`modelos/`.

---

## Lo que no está en el repositorio, y por qué

| Qué | Por qué | Cómo obtenerlo |
|---|---|---|
| La base Chapman–Shaoxing | 2,4 GB, no es nuestra, tiene su propia fuente estable | `python datos/chapman_shaoxing/descargar.py` |
| Los pesos de las 45 corridas de ablación | 396 MB; las métricas y la configuración sí están | reentrenar con el `config` de cada `training.json` |
| La caché de señal preprocesada | varios GB, se reconstruye sola | se construye en la primera corrida |
| La llave de seudonimización de la cohorte | **no sale de la institución, nunca** | no se puede obtener, y está bien así |
| El conjunto de ECG en imagen con etiqueta | **no existe**; es el hueco que queda | ver [docs/05](05-EXPERIMENTAR.md), ideas |
