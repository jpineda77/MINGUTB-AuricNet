# 05 · Experimentar

Los nueve experimentos, qué parámetro mover en cada uno, y qué debería pasar
cuando lo mueve.

[docs/03](03-GUIA-DE-PRUEBAS.md) es para verificar. Esto es para jugar.

---

## Cómo están hechos

Todos comparten `experimentos/_comun.py` y todos siguen la misma forma:

- se ejecutan solos, sin argumentos, y funcionan;
- imprimen **qué están haciendo** y **qué debería estar viendo**;
- guardan sus figuras en `salidas/`;
- al terminar le dicen cuál es el siguiente y qué vale la pena probar.

Ninguno necesita la base Chapman–Shaoxing. El 8 la necesita solo si quiere
volver a entrenar las cuatro ramas en lugar de ver el resultado guardado.

```bash
python experimentos/01_ver_un_ecg.py --help     # todos tienen --help
```

---

## 1 · Ver un ECG

```bash
python experimentos/01_ver_un_ecg.py
```

Imprime el rango de cada derivación en microvoltios y dibuja las doce más
una ampliación de la derivación II.

**Qué mover.** Cambie de ritmo y compare los rangos. Hay nueve registros de
ejemplo, uno por ritmo: `afib`, `sinusal`, `aleteo`, `bradicardia`,
`taquicardia`, `arritmia_sinusal`, `taq_auricular`,
`taq_supraventricular`, `reentrada_nodal`.

```bash
python experimentos/01_ver_un_ecg.py --ritmo sinusal
python experimentos/01_ver_un_ecg.py --ritmo aleteo
python experimentos/01_ver_un_ecg.py --ritmo taq_supraventricular --derivacion V1
```

**Qué debería notar.** Las amplitudes varían por un factor de varios entre
registros. Es exactamente por eso que el umbral del detector de QRS no puede
ser un número absoluto, y el experimento 3 le deja comprobarlo.

---

## 2 · Los filtros

```bash
python experimentos/02_probar_filtros.py
```

Aplica el pasa-banda, el notch, el remuestreo y la normalización, y muestra
el reparto de energía por banda antes y después.

**Qué mover.**

| | |
|---|---|
| `--alto 20` | reproduce el filtro del electrocardiógrafo de la cohorte clínica |
| `--bajo 1.0` | recorta la deriva más fuerte, y de paso empieza a comerse las ondas f de la fibrilación |
| `--orden 8` | más selectivo, más propenso a oscilar |

**El experimento que vale la pena.** Corra con `--alto 20` y mire cuánta
energía de la banda 15–40 Hz desaparece. Ese filtro es uno de los factores
que el capítulo de validación externa analiza como causa de la caída de
desempeño en la cohorte colombiana: el modelo se entrenó con señal filtrada a
0,5–40 Hz y la cohorte venía filtrada a 0,5–20 Hz.

**Lo que no se puede mover.** El filtrado es de fase cero (`filtfilt`,
dos pasadas) y el experimento mide lo que cuesta no hacerlo:

```
      filtfilt (dos pasadas, fase cero)      0.0 ms
      lfilter  (una pasada)               5266.0 ms
```

Un desplazamiento que depende de la frecuencia desalinea unas derivaciones
frente a otras, y el modelo aprende relaciones temporales entre derivaciones.

---

## 3 · El detector de QRS, paso a paso

```bash
python experimentos/03_detector_paso_a_paso.py
```

Las siete etapas de Pan–Tompkins, cada una con sus números: selección de
derivación, pasa-banda 5–15 Hz, derivada, cuadrado, integración en ventana de
120 ms, umbralización y refinamiento del pico.

**Qué mover.**

| | Qué pasa |
|---|---|
| `--factor-umbral 0.15` | detecta ondas T como si fueran complejos |
| `--factor-umbral 0.6` | se pierde los complejos de baja amplitud |
| `--refractario 0.1` | permite hasta 600 lpm y empieza a contar doble |
| `--refractario 0.4` | se pierde latidos en taquicardia |
| `--ventana 0.05` | la integración ya no suaviza; aparecen picos espurios |
| `--ventana 0.25` | los complejos cercanos se funden en un solo lóbulo |
| `--umbral-absoluto 1500` | **reproduce el error del trabajo previo** |

**El experimento que vale la pena.** Pruebe `--umbral-absoluto 1500` sobre
los tres ritmos:

```bash
for r in afib sinusal aleteo; do
  python experimentos/03_detector_paso_a_paso.py --ritmo $r --umbral-absoluto 1500 | tail -8
done
```

Funciona razonablemente en los registros cuya amplitud se parece a la que el
autor del trabajo previo tenía delante, y falla en el resto. Las cifras de
cuánto falla, medidas sobre 502 registros con referencia independiente, están
en [docs/03, prueba D1](03-GUIA-DE-PRUEBAS.md#d1--el-detector-con-un-umbral-absoluto).

---

## 4 · Los trece descriptores

```bash
python experimentos/04_descriptores_hrv.py
```

Calcula los trece sobre tres ritmos y los pone uno al lado del otro, con
diagramas de Poincaré.

**Qué mover.**

```bash
python experimentos/04_descriptores_hrv.py --degradar 250
python experimentos/04_descriptores_hrv.py --degradar 125
python experimentos/04_descriptores_hrv.py --archivo mi_registro.csv
```

**El experimento que vale la pena.** Degrade a 250 Hz y mire dos cosas: cómo
cambian RMSSD y pNN50 —que son diferencias entre intervalos, y por tanto
heredan la cuantización— y cómo **la herramienta rebaja su propio juicio de
fiabilidad** y explica por qué. No es un mensaje cosmético: la aplicación
aplica ese mismo juicio, y por eso un DICOM a 250 Hz sale con la fiabilidad
marcada.

**Lo que va a encontrar y no es un error.** `entropia_muestral` vale 0 en los
tres ritmos. Con 10 a 18 intervalos en diez segundos el conteo de
coincidencias de plantillas cae a cero. Es un descriptor para series largas:
en esta ventana trabajan doce de los trece. Pruebe a concatenar varios
registros si quiere verlo despertar.

---

## 5 · Digitalizar una hoja

```bash
python experimentos/05_digitalizar_una_hoja.py
```

Toma un PDF impreso, dice por qué vía lo leyó, qué formato detectó, qué
escala, y **cuántos segundos reales tiene cada derivación**.

**Qué mover.**

```bash
python experimentos/05_digitalizar_una_hoja.py --archivo datos/demos/ecg_16.pdf
python experimentos/05_digitalizar_una_hoja.py --generar-desde-csv
```

**El experimento que vale la pena: el viaje de ida y vuelta.**
`--generar-desde-csv` toma una señal digital conocida, la imprime a PDF, la
vuelve a digitalizar y compara con el original. Es la **única** forma de medir
el error de digitalización, porque medirlo requiere conocer la señal
verdadera, y de un ECG en papel real no se conoce.

Es también el método con el que el documento midió el efecto del error de
digitalización sobre la probabilidad: desplazamiento mediano de 0,2303 y 37
de 120 registros que cambian de lado del umbral.

**Qué mirar en la previsualización.** `salidas/05_previsualizacion_*.png`
superpone la señal leída sobre el trazado impreso. Si la línea se aparta del
trazado, salta a una línea de la cuadrícula o se corta, está viendo el modo
exacto en que la digitalización falla, y ninguna probabilidad calculada sobre
eso significa nada.

---

## 6 · Clasificar un registro

```bash
python experimentos/06_clasificar_un_registro.py
```

Desarma la respuesta: logit, probabilidad, umbral, margen, y los trece
descriptores con su estandarización.

**Qué mover.**

```bash
python experimentos/06_clasificar_un_registro.py --ritmo aleteo
python experimentos/06_clasificar_un_registro.py --todos
python experimentos/06_clasificar_un_registro.py --archivo datos/demos/ecg_16.pdf
python experimentos/06_clasificar_un_registro.py --modelo modelos/derivacion_ii
```

`--archivo` acepta también un PDF: entra por la vía de digitalización y se
enruta al modelo de derivación II, igual que en la aplicación.

`--todos` pasa los nueve registros de ejemplo, uno por ritmo, y pone las
probabilidades una al lado de otra:

```
    registro               clase        probabilidad     logit   margen
    afib                   AFIB             0.999664      8.00   0.6122
    sinusal                No AFIB          0.000000    -43.69   0.3875
    aleteo                 AFIB             0.796674      1.37   0.4092
    bradicardia            No AFIB          0.000000    -38.66   0.3875
    taquicardia            No AFIB          0.000004    -12.33   0.3875
    arritmia_sinusal       No AFIB          0.000000    -30.40   0.3875
    taq_auricular          No AFIB          0.000000    -24.41   0.3875
    taq_supraventricular   No AFIB          0.000000    -17.71   0.3875
    reentrada_nodal        No AFIB          0.000002    -12.98   0.3875
```

**Lea la columna del logit, no la de la probabilidad.** Después de la
sigmoide, ocho ritmos distintos se aplastan todos en «0,000000» y no se
distinguen; el logit muestra que el modelo está mucho más seguro en el ritmo
sinusal (−43,7) que en la taquicardia por reentrada nodal (−13,0). Esa es
información real que la probabilidad esconde.

Y fíjese en qué ritmos están cerca del cero por abajo: taquicardia sinusal,
reentrada nodal, taquicardia supraventricular. Son ritmos rápidos y
regulares. **El único que cruza al otro lado es el aleteo**, que es el único
irregular de la lista. El modelo no se confunde con ritmos rápidos: se
confunde con ritmos irregulares, que es exactamente lo que mide.

**El experimento que vale la pena.** Fíjese en los buffers `hrv_mean` y
`hrv_std` que imprime. Son dos vectores de 13 posiciones calculados **solo
sobre el conjunto de entrenamiento** y guardados dentro del punto de control.
Son el único parámetro del flujo que se ajustó con datos, y por tanto **el
único punto por el que podría filtrarse información entre particiones**. Que
viajen dentro del checkpoint, y no se recalculen en cada inferencia, es lo
que hace que un ECG nuevo se procese exactamente como se procesaron los de
prueba.

---

## 7 · El umbral

```bash
python experimentos/07_barrer_el_umbral.py
```

Recalcula sensibilidad, especificidad, VPP y F1 en doce umbrales desde las
predicciones crudas, aplica los tres criterios de selección que implementa el
proyecto, y pone la factura de cada movimiento en registros.

**Qué mover.**

```bash
python experimentos/07_barrer_el_umbral.py --objetivo-sensibilidad 0.80
python experimentos/07_barrer_el_umbral.py --objetivo-sensibilidad 0.99
python experimentos/07_barrer_el_umbral.py \
    --predicciones modelos/derivacion_ii/predictions_test.csv
python experimentos/07_barrer_el_umbral.py \
    --predicciones datos/ccjn/tablas/predicciones_ccjn.csv
```

**El experimento que vale la pena.** Las dos últimas, una detrás de otra.
Sobre el conjunto de prueba de la base pública el umbral 0,7653 da
sensibilidad 0,966. Sobre la cohorte clínica colombiana, el mismo umbral da
**0,375**. El experimento une solo las predicciones con `cohorte_ccjn.csv`,
aplica los tres criterios de inclusión de la cohorte analítica y reproduce la
primera fila de `recalibracion_umbral.csv`.

Esa diferencia es el hallazgo central del capítulo de validación externa, y
está a un comando de distancia.

---

## 8 · Las cuatro estrategias de balanceo

```bash
python experimentos/08_comparar_balanceo.py --solo-tabla
```

Muestra la ablación ya calculada: cuatro formas de tratar el desbalance de
clases, con todo lo demás idéntico.

**Para repetirla usted mismo** (necesita la base descargada):

```bash
python datos/chapman_shaoxing/descargar.py --verificar
python scripts/ablacion_balanceo.py --preparar      # construye la caché
python scripts/ablacion_balanceo.py --epocas 8      # ~2 h en un Apple M2
```

El script escribe `resultados/ablacion_balanceo.json` después de **cada**
rama, para que una ablación de dos horas no se pierda entera si la cuarta
falla.

**Qué mover.** `--epocas 16` o `--epocas 24`. Lo interesante es si la
conclusión sobrevive: en 8 épocas las cuatro ramas dan AUROC entre 0,9907 y
0,9921, es decir, indistinguibles. Si con más épocas siguen indistinguibles,
el resultado es que el balanceo no afecta la capacidad discriminativa de esta
red sobre esta tarea, y lo que cambia es dónde queda el umbral.

**La limitación, declarada.** La ablación corrió con **una semilla**,
configuración reducida (una derivación, 250 Hz) y 8 épocas. Con una semilla
no se puede separar un efecto pequeño del ruido. Por eso el documento la
presenta como ablación controlada y no como resultado de primera línea.
Reproducirla con la configuración completa y cinco semillas son unas ocho
horas.

---

## 9 · El lote de demostración

```bash
python experimentos/09_lote_de_demostracion.py
```

Los veinte PDF de `datos/demos/` por el sistema completo, contra
`datos/demos/clave.csv`.

**Qué mover.**

```bash
python experimentos/09_lote_de_demostracion.py --via servidor --puerto 5001
```

La vía `directo` llama al código de Python; la vía `servidor` hace POST a
`/api/predecir` de una aplicación que usted debe tener levantada. **Las dos
deben dar exactamente las mismas veinte probabilidades.** Si no, hay una
diferencia entre lo que la biblioteca calcula y lo que la aplicación expone,
y eso es un defecto que vale un *issue*.

**Qué debería ver.** 20 de 20 coincidencias con la clave a cuatro decimales,
15 de 20 aciertos de clasificación, mediana de 0,21 s por registro.

**Los cinco errores están puestos a propósito.** El lote está armado con los
casos difíciles: cuatro aleteos (tres marcados positivos), una fibrilación de
baja amplitud y una con respuesta ventricular regularizada. 15 de 20 **no es
el desempeño del sistema** —eso está medido sobre 1.597 registros y es AUROC
0,9967— sino el retrato de dónde el sistema se rompe.

---

## Ideas para ir más allá

Cosas que este repositorio permite hacer y que no están hechas. Si hace
alguna, abra un *issue*: es material para un trabajo posterior.

1. **Caracterizar la vía de imagen.** Hace falta un conjunto de ECG en
   imagen con etiqueta de referencia. No existe en este trabajo, y es el hueco
   más grande que queda.
2. **Recalibrar sobre otra población.** `tools/recalibrar_umbral.py` hace el
   trabajo; lo que falta son los datos de otra cohorte.
3. **Repetir la ablación de balanceo con cinco semillas.** Unas ocho horas y
   convierte una ablación ilustrativa en un resultado.
4. **Añadir una rama que mire la actividad auricular.** Es la vía razonable
   para atacar el 41 % de falsos positivos en aleteo, porque la
   irregularidad del RR sola no puede distinguirlos.
5. **Medir el efecto del filtro del equipo.** `tools/ablacion_dominio.py`
   aísla los factores de la caída en la cohorte externa; se puede extender a
   otros anchos de banda.
6. **Probar el detector contra una base con anotación latido a latido.**
   `datos/chapman_shaoxing` no la tiene; MIT-BIH sí.
