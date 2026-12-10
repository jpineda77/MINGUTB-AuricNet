# 03 · Guía de pruebas

Paso a paso, prueba por prueba, con **lo que debe salir** en cada una.

Esta guía está ordenada por lo que más importa verificar, no por el orden en
que se construyó el sistema. Si es jurado y tiene veinte minutos, haga las
pruebas del bloque A. Si tiene una hora, haga A y B. El bloque D es para
quien quiera intentar romperlo.

Cada prueba trae: el comando, el criterio de aceptación, y la salida real
obtenida al escribir esta guía. Si su salida difiere en algo que no sea el
tiempo de ejecución, eso es un hallazgo y vale un *issue*.

---

## Antes de empezar

```bash
bash scripts/prueba_de_humo.sh
```

Trece pasos, uno a tres minutos, y le dice de una vez si todo lo que sigue va
a funcionar en su máquina. Si pasa, siga leyendo. Si no,
[docs/10](10-SOLUCION-DE-PROBLEMAS.md).

---

# Bloque A · Lo esencial (20 minutos)

## A1 · El modelo que se publica es el modelo que se describe

```bash
python scripts/verificar_entorno.py
```

**Criterio.** El punto de control debe contener **3.482.562 parámetros
entrenables**, la cifra que el documento reporta para el modelo de 12
derivaciones.

**Lo que sale.**

```
  OK      parametros entrenables: 3.482.562
          coincide con el documento (3.482.562)
          mas 6511 valores de estado (BatchNorm y estandarizacion de RR)
  OK      mejor epoca: 34
```

**Por qué importa.** Es la comprobación más básica y la que más gente omite:
que el archivo de pesos publicado corresponda a la arquitectura descrita. Los
6.511 valores restantes son estado, no parámetros: las estadísticas de
BatchNorm y los dos vectores de 13 posiciones con los que se estandarizan los
descriptores de RR. Si los contara todos obtendría 3.489.073, que es por qué
conviene saber qué se cuenta.

## A2 · El sistema es determinista entre máquinas

```bash
python experimentos/09_lote_de_demostracion.py
```

**Criterio.** Las 20 probabilidades deben coincidir con
`datos/demos/clave.csv` **hasta la cuarta cifra decimal**.

**Lo que sale.**

```
  coinciden con la clave (4 decimales):  20 de 20
  aciertos de clasificacion:             15 de 20
  tiempo por registro: mediana 0,21 s (minimo 0,16, maximo 0,66)
  todos detectados como pdf_vectorial y enrutados al modelo de derivacion II
```

**Por qué importa.** La clave se generó en otra máquina (Apple M2, macOS) y
otra versión de PyTorch. Que coincida hasta la cuarta decimal en su máquina
significa que todo el flujo —extracción vectorial del PDF, digitalización,
detección de QRS, trece descriptores, inferencia— es reproducible y no
depende de la plataforma. Es la prueba de reproducibilidad más fuerte que el
repositorio puede ofrecerle sin que usted reentrene nada.

**Los 5 errores son parte del resultado.** El lote está armado con los casos
difíciles a propósito: cuatro aleteos auriculares (tres marcados positivos),
una fibrilación de baja amplitud (`ecg_11`, p = 0,0019) y una con respuesta
ventricular regularizada (`ecg_12`, p = 0,0957). No lea 15/20 como el
desempeño del sistema; el desempeño está en A4.

## A3 · El flujo completo, sobre señal real, de punta a punta

```bash
python experimentos/06_clasificar_un_registro.py
```

**Criterio.** Debe imprimir el logit, la probabilidad, el umbral y el margen,
y la probabilidad del registro de fibrilación debe ser > 0,99.

**Por qué importa.** Esta prueba desarma la respuesta: le muestra de dónde
sale cada número que la aplicación le presenta. No es una caja que escupe un
veredicto; es una cadena de pasos que usted puede inspeccionar uno por uno.

## A4 · Las cifras del documento están en el repositorio, no solo en el PDF

```bash
cat modelos/entregable/metrics_test.json
cat modelos/entregable/report_test.txt
```

**Criterio.** Deben aparecer AUROC 0,9967, AUPRC 0,9808, sensibilidad 0,9925,
especificidad 0,9759, VPP 0,8923, MCC 0,9288, Brier 0,0175, sobre n = 1.597
registros de los cuales 267 positivos, con umbral 0,3875.

**Por qué importa.** No se le pide creer una tabla del documento: las
predicciones individuales están en `modelos/entregable/predictions_test.csv`,
1.597 filas, y usted puede recalcular cualquier métrica desde ahí. La prueba
A5 hace exactamente eso.

## A5 · Las métricas se pueden recalcular desde las predicciones crudas

```bash
python experimentos/07_barrer_el_umbral.py
```

**Criterio.** En el umbral 0,3875 debe reproducir sensibilidad 0,9925 y
especificidad 0,9759 — las mismas cifras de `metrics_test.json`, recalculadas
desde cero.

**Lo que sale** (fila del umbral del entregable, de una tabla con doce
umbrales):

```
      0.3875   265    32     2   1298  0.9925  0.9759  0.8923  0.9397
```

**Por qué importa.** Cierra el círculo: la tabla del documento, el JSON de
métricas y un recálculo independiente sobre las predicciones crudas dan el
mismo número.

Y además enseña lo que el documento argumenta: **el umbral no es un detalle
de implementación, es la decisión clínica**. La misma red, sobre los mismos
1.597 registros, da sensibilidad 0,998 con umbral 0,10 y 0,798 con umbral
0,99. El experimento imprime la factura de cada movimiento:

```
      0.7653 -> 0.5000:  +5 casos detectados, +5 falsos positivos
      0.7653 -> 0.2000:  +8 casos detectados, +13 falsos positivos
```

## A6 · La aplicación hace lo que el documento dice que hace

```bash
python -m webapp.app --port 5001
```

Abra `http://127.0.0.1:5001` y pase estos cuatro archivos, en este orden:

| Archivo | Qué es | Qué debe pasar |
|---|---|---|
| `datos/ejemplos/AFIB - Fibrilación auricular.csv` | señal digital, 12 derivaciones | p ≈ 0,9997, veredicto AFIB, SDNN alto |
| `datos/ejemplos/SR - Ritmo sinusal.csv` | señal digital | p < 0,0001, veredicto negativo |
| `datos/demos/ecg_04.pdf` | hoja impresa, fibrilación | p ≈ 0,9995, vía `pdf_vectorial`, aviso de que 11 derivaciones tienen 2,5 s |
| `datos/demos/ecg_16.pdf` | hoja impresa, **aleteo** | p ≈ 0,8225, veredicto AFIB — **falso positivo** |

**Criterio.** Los cuatro deben procesarse sin error, en menos de cuatro
segundos cada uno, y el cuarto debe equivocarse.

**Por qué importa.** `ecg_16` es la prueba más honesta del repositorio.
Compárelo con `ecg_05`, que también es aleteo y sí sale negativo, y mire los
dos paneles de descriptores: en el primero el cociente de Poincaré se acerca
a 1 y el índice de irregularidad sube; en el segundo no. El modelo no «ve»
fibrilación: mide irregularidad del intervalo entre latidos, y un aleteo con
conducción variable la produce. [docs/04](04-LA-APLICACION.md) desarrolla
esto.

Las capturas de referencia de cada panel están en
[`docs/evidencias/`](evidencias/).

---

# Bloque B · Cómo se construyó (40 minutos)

Los cuatro componentes que el documento describe en detalle, cada uno
ejecutable por separado.

## B1 · Los filtros

```bash
python experimentos/02_probar_filtros.py
```

**Criterio.** La energía por debajo de 0,5 Hz debe caer, la media debe irse a
cero, y el desplazamiento del complejo con `filtfilt` debe ser **0,0 ms**.

**Lo que sale.**

```
    Reparto de energía por banda (porcentaje del total):
    deriva (<0,5 Hz)              0.5%      0.1%
    ruido (40-60)                 0.2%      0.0%

    Desplazamiento del máximo respecto de la señal cruda:
      filtfilt (dos pasadas, fase cero)      0.0 ms
      lfilter  (una pasada)               5266.0 ms
```

**Por qué importa.** El filtrado es de fase cero y esta prueba lo demuestra
en un número. Un filtro de una sola pasada desplaza el complejo, y el
desplazamiento depende de la frecuencia: desalinearía unas derivaciones
frente a otras, y el modelo aprende relaciones temporales **entre**
derivaciones. No es purismo de procesamiento de señales; es una condición
para que la entrada signifique lo que el modelo espera.

**Para experimentar:** `--alto 20` reproduce el filtro del
electrocardiógrafo de la cohorte clínica, que es uno de los factores
analizados en el capítulo de validación externa.

## B2 · Pan–Tompkins, etapa por etapa

```bash
python experimentos/03_detector_paso_a_paso.py
```

**Criterio.** Las siete etapas deben imprimirse en orden, y el recuento final
de picos debe coincidir con el de la implementación del proyecto.

**Lo que sale** (abreviado):

```
[0] Selección de la derivación     V5, p98 758.6  <- elegida
[1] Pasa-banda 5-15 Hz             3827 uV -> 1658 uV
[2] Derivada                       232.5 uV por muestra
[3] Elevación al cuadrado          razón máximo/mediana 3653
[4] Integración 120 ms             ventana 60 muestras, p98 4949
[5] Umbralización                  0.35 x p98 = 1732, refractario 250 ms -> 12 picos
[6] Refinamiento ±50 ms            desplazamiento medio 21.0 ms
[7] Resultado                      12 picos; RR medio 766.5 ms (78.3 lpm), SDNN 170.2 ms
```

**Dos cosas que vale la pena notar.**

La derivación elegida es **V5, no la II**. Se escoge la de mayor energía en la
banda del complejo. Fijar la II por convención arrastraría el error de un
electrodo suelto a los trece descriptores del registro.

El refinamiento mueve cada pico **21 ms** de media. Sin ese paso, todos los
intervalos RR arrastrarían un sesgo del orden del semiancho de la ventana de
integración, y los descriptores de variabilidad —que son diferencias entre
intervalos— lo heredarían.

**Para romperlo a propósito:**

```bash
python experimentos/03_detector_paso_a_paso.py --umbral-absoluto 1500
```

Reproduce el error del trabajo previo: un umbral fijo en unidades absolutas
en vez de relativo al percentil 98 de la señal integrada. Véase la prueba D1.

## B3 · Los trece descriptores

```bash
python experimentos/04_descriptores_hrv.py
```

**Criterio.** Debe imprimir los trece descriptores sobre tres ritmos, y entre
fibrilación y ritmo sinusal debe haber un orden de magnitud en SDNN, RMSSD y
pNN50.

**Lo que sale** (filas seleccionadas):

| # | descriptor | afib | sinusal | aleteo |
|---|---|---|---|---|
| 4 | sdnn | 170,2 | 14,77 | 74,17 |
| 5 | rmssd | 263,7 | 15,94 | 89,52 |
| 6 | pnn50 | 0,90 | 0,00 | 0,5625 |
| 9 | entropia_muestral | **0** | **0** | **0** |
| 12 | poincare_ratio | 1,22 | 0,6367 | 0,7533 |
| 13 | indice_irregularidad | 0,304 | 0,008182 | 0,1185 |

**La entropía muestral vale cero en los tres, y eso es un resultado, no un
error.** Con 10 a 18 intervalos RR en una ventana de diez segundos, el conteo
de coincidencias de plantillas cae a cero y la función devuelve cero por su
propia guarda. Es un descriptor diseñado para series largas. **En esta
ventana son doce de los trece los que hacen el trabajo**, y el documento lo
declara como limitación en lugar de presentar trece descriptores de los
cuales uno es un cero constante.

Fíjese también en lo contrario: la **frecuencia cardíaca media** apenas
distingue los tres ritmos (78,3 / 61,4 / 107,7 lpm), y es lo primero que mira
un equipo convencional.

**Para experimentar:** `--degradar 250` simula un registro adquirido a 250 Hz
y muestra cómo la herramienta rebaja por sí misma su juicio de fiabilidad a
«reducida», porque los intervalos quedan cuantizados a 4 ms en vez de 2 ms.

## B4 · La digitalización del papel

```bash
python experimentos/05_digitalizar_una_hoja.py
```

**Criterio.** Debe detectar vía `pdf_vectorial`, formato `3x4`, escala
2,83 px/mm, confianza `alta`, tira de ritmo `II`, y extraer 12 derivaciones.

**Lo que sale.**

```
    Vía empleada             pdf_vectorial
    Formato detectado        3x4
    Escala                   2.83 px/mm
    Confianza                alta
    Tira de ritmo            II
    Tiempo continuo real     10.0 s
    Derivaciones extraídas   12

    Segundos reales por derivación:
     10.0 s  ->   1 derivación(es): II
      2.5 s  ->  11 derivación(es): I, aVR, V1, V4, aVL, V2, V5, III, aVF, V3, V6
```

**Aquí está el límite del papel, y el sistema lo dice en voz alta.** En un
formato 3×4 solo la tira de ritmo tiene los diez segundos; las otras once
tienen 2,5 s y se repiten hasta llenar la ventana de 5.000 muestras que el
modelo espera. Esa repetición introduce una periodicidad artificial. **Por eso
toda entrada en papel se enruta al modelo de derivación II**, que es el único
que puede confiar en el tiempo que el papel realmente aporta.

La escala no se estima: en la vía vectorial es exacta, 72/25,4 = 2,835 px/mm,
porque PDF define el punto tipográfico. No hay cuadrícula que detectar ni
error de umbralizado.

**Para probar el camino inverso:**

```bash
python experimentos/05_digitalizar_una_hoja.py --generar-desde-csv
```

Toma una señal digital conocida, la imprime a PDF, la vuelve a digitalizar y
compara. Es la única forma de medir el error de digitalización, porque
requiere conocer la señal verdadera.

---

# Bloque C · Decisiones metodológicas (20 minutos)

## C1 · El balanceo de clases

```bash
python experimentos/08_comparar_balanceo.py --solo-tabla
```

**Criterio.** Debe mostrar las cuatro estrategias comparadas con sus
resultados.

**Lo que sale.**

| estrategia | factor efectivo | AUROC | sens | espec | FP | VPP | MCC | umbral |
|---|---|---|---|---|---|---|---|---|
| sin balanceo | 1,00 | 0,9907 | 0,9551 | 0,9707 | 39 | 0,8673 | 0,8913 | 0,603 |
| `pos_weight` (el elegido) | 4,98 | 0,9921 | 0,9625 | 0,9737 | 35 | **0,8801** | **0,9038** | 0,939 |
| sobremuestreo | 4,98 | 0,9918 | 0,9775 | 0,9662 | 45 | 0,8529 | 0,8947 | 0,413 |
| duplicación agresiva | 24,81 | 0,9912 | 0,9963 | 0,9549 | **60** | 0,8160 | 0,8805 | 0,384 |

**El resultado honesto: en AUROC las cuatro son indistinguibles** (0,9907 a
0,9921, en el ruido de una sola semilla). El balanceo no cambia la capacidad
discriminativa de la red; cambia **dónde queda el umbral y cuántas falsas
alarmas se pagan**. Sensibilidad y especificidad se mueven de forma monótona
con el factor efectivo, y los falsos positivos van de 35 a 60. Por eso se
eligió `pos_weight`: mejor VPP y mejor MCC, sin ganancia discriminativa que
justificara forzar más.

Con umbral fijo en 0,5, la estrategia elegida se comporta como la de
duplicación agresiva (sens 0,9963, espec 0,9556). Es decir: **buena parte de
lo que parece efecto del balanceo es en realidad efecto del umbral.**

> La ablación corrió con la configuración reducida —una derivación, 250 Hz, 8
> épocas, una semilla— para que sea reproducible en horas y no en días, y el
> documento lo declara así. Para repetirla usted mismo necesita la base
> descargada:
>
> ```bash
> python scripts/ablacion_balanceo.py --preparar      # construye la caché
> python scripts/ablacion_balanceo.py --epocas 8      # ~2 h en un Apple M2
> ```
>
> Reproducirla con la configuración completa y cinco semillas son unas ocho
> horas. No se hizo, y por eso el documento presenta este resultado como
> ablación controlada y no como resultado de primera línea.

## C2 · El umbral sobre la cohorte clínica

```bash
python experimentos/07_barrer_el_umbral.py \
    --predicciones datos/ccjn/tablas/predicciones_ccjn.csv
```

**Criterio.** Debe unir automáticamente las predicciones con
`cohorte_ccjn.csv`, aplicar los tres criterios de inclusión de la cohorte
analítica y reproducir la fila de `recalibracion_umbral.csv`.

**Lo que sale.**

```
    unido con cohorte_ccjn.csv -> 528 registros
    cohorte analitica: 398 de 528 (extraccion fiable, probabilidad y ritmo del equipo)
    registros   398
    positivos   80 (0.201 de prevalencia)
      0.7653    30     4    50    314  0.3750  0.9874  0.8824  0.5263
```

**Por qué importa.** El mismo umbral que da sensibilidad 0,966 sobre la base
pública da **0,375** sobre la cohorte colombiana. Esa caída es el hallazgo
central del capítulo de validación externa y el motivo por el que el
documento concluye lo que concluye.

Lo que la lectura ciega mostró después matiza esa cifra de una forma que vale
la pena leer completa en [docs/07](07-LOS-DATOS.md): el patrón de referencia
contra el que se midió —la interpretación del propio electrocardiógrafo— era
incorrecto en la mayoría de los casos que declaraba positivos.

## C3 · El material clínico está anonimizado y verificado

```bash
cat datos/ccjn/control_de_divulgacion.json
python scripts/control_de_divulgacion.py --simular
```

**Criterio.** El informe debe mostrar `k_final: 2` o superior y
`combinaciones_unicas_restantes: 0`. Las tablas de verificación de PHI deben
reportar 528 de 528 correctas.

```bash
python -c "
import pandas as pd
for f in ['verificacion_phi','verificacion_phi_imagenes']:
    d = pd.read_csv(f'datos/ccjn/tablas/{f}.csv')
    print(f, dict(d.ok.value_counts()))
"
```

**Por qué importa.** La anonimización en origen eliminó los identificadores
directos, pero eso no basta: quedaban cuasi-identificadores. Una edad exacta
de 3 años en una serie de 528 registros de una sola institución es una
combinación casi única. El control de divulgación agrupa las edades en rangos
y suprime el campo menos valioso allí donde la combinación seguía señalando a
una sola fila. [docs/08](08-ETICA-Y-PRIVACIDAD.md) documenta el proceso
entero y lo que no se publicó.

---

# Bloque D · Intente romperlo

Las pruebas de arriba comprueban que el sistema hace lo que dice. Estas
comprueban que **se rompe donde el documento dice que se rompe**, lo cual es
la mitad que casi nunca se publica.

## D1 · El detector con un umbral absoluto

```bash
python experimentos/03_detector_paso_a_paso.py --umbral-absoluto 1500
```

Reproduce el defecto del trabajo previo. Un umbral fijo en unidades absolutas
funciona en los registros cuya amplitud se parece a la que el autor tenía
delante, y falla en el resto.

**Cuantificado, sobre una muestra aleatoria de 502 registros** (semilla 7) con
referencia independiente:

| | detector de este trabajo | umbral absoluto |
|---|---|---|
| error absoluto medio vs. el recuento de referencia | **2,83** latidos | 11,80 |
| mediana | 0 | 13,0 |
| dentro de ±1 latido | **68,7 %** | 6,8 % |

Y contra la frecuencia ventricular que el propio equipo reporta, que es una
referencia independiente:

| | este detector | recuento previo |
|---|---|---|
| error absoluto medio | **3,02 lpm** | 17,08 lpm |
| dentro de ±5 lpm | **93,8 %** | 62,9 % |
| sesgo | −1,30 | +15,57 |
| correlación | **0,905** | 0,535 |

En **97 de 502 registros (19,3 %)** el recuento previo está más cerca del
**doble** de la frecuencia del equipo que de la frecuencia misma: contaba cada
latido dos veces. En exactamente esos registros, este detector cae a 2,0 lpm
del equipo. La conclusión no es que el detector nuevo sea mejor por poco:
es que **la referencia heredada contaba doble**.

## D2 · Degradar la frecuencia de muestreo

```bash
python experimentos/04_descriptores_hrv.py --degradar 250
```

El sistema debe **rebajar su propio juicio de fiabilidad** a «reducida» y
decir por qué:

```
    afib a 250 Hz, 10 s  ->  nivel «reducida»
        El registro se adquirio a 250 Hz y el modelo se entreno a 500 Hz:
        los intervalos RR quedan cuantizados a 4.0 ms en vez de 2.0 ms.
        RMSSD, pNN50 y los indices de Poincare no son comparables con los
        valores de referencia.
```

Esto no es un mensaje decorativo: la herramienta lo aplica en la aplicación,
y por eso un DICOM a 250 Hz se procesa pero con la fiabilidad marcada en
amarillo.

## D3 · Pedir más sensibilidad y mirar la factura

```bash
python experimentos/07_barrer_el_umbral.py --objetivo-sensibilidad 0.99
```

Cada punto de sensibilidad que se exige cuesta falsas alarmas, y el
experimento imprime el cambio exacto en registros, no en porcentajes. Pruebe
con 0,80, 0,95 y 0,99 y compare dónde cae el umbral y cuántos falsos
positivos aparecen. No hay umbral «correcto»: hay uno para cribado y otro
para confirmación.

## D4 · Entradas degradadas: aceptar, pero decir qué se perdió

Hay un punto medio entre una entrada válida y basura, y es donde se decide si
un sistema es honesto. Pruébelo con DICOM, que es el formato donde más fácil
llega una entrada incompleta:

```bash
# 250 Hz y 8 s en lugar de 500 Hz y 10 s
python experimentos/06_clasificar_un_registro.py --archivo datos/ejemplos/ejemplo.dcm

# solo dos derivaciones, I y II
python tools/csv_a_dicom.py "datos/ejemplos/SR - Ritmo sinusal.csv" \
       /tmp/dos.dcm --leads I II --fuente raw
python experimentos/06_clasificar_un_registro.py --archivo /tmp/dos.dcm
```

**Criterio.** Debe procesar las dos y declarar exactamente qué hizo para
poder hacerlo.

**Lo que sale en el segundo caso:**

```
    frecuencia original  500 Hz (10.0 s, 2 canales en el archivo)
    reconstruidas        III, aVR, aVL, aVF
    Derivaciones reconstruidas a partir de I y II: III, aVR, aVL, aVF.
    Faltan 6 derivaciones y no se pueden derivar (V1, V2, V3, V4, V5, V6);
    se rellenan con ceros. La clasificacion es menos fiable.
```

Cuatro derivaciones se reconstruyen porque son combinaciones lineales exactas
de I y II; las seis precordiales no se pueden derivar de nada y se rellenan con
ceros, **y el sistema lo dice** en lugar de entregar una probabilidad sobre una
entrada medio inventada.

## D5 · Pasarle basura a la aplicación

Con la aplicación levantada, intente subir:

| Entrada | Qué debe pasar |
|---|---|
| un PDF que no sea un ECG | error claro, no una predicción |
| un CSV con 3 columnas | error que diga cuántas derivaciones esperaba |
| un CSV de 2 segundos | error o aviso explícito de ventana insuficiente |
| un archivo de 100 MB | rechazo por tamaño con mensaje legible |
| un DICOM que no sea de forma de onda | error que mencione el IOD |

**Criterio.** Ninguna entrada inválida debe producir una probabilidad. Un
sistema que devuelve «0,73» ante un PDF de una factura es peor que uno que
falla.

## D6 · Los nueve fallos documentados

El documento cataloga nueve fallos del desarrollo con su causa y su
corrección, desde el umbral absoluto del detector hasta el panel de
digitalización que imprimía `[object Object]` en lugar de los segundos por
derivación. El catálogo completo de las 38 pruebas —criterio de aceptación,
resultado y, cuando falló, qué se cambió— está en el Anexo D del documento.
Si quiere verificar una en particular y no sabe por dónde empezar, abra un
*issue*.

---

## Resumen: qué queda verificado

| Afirmación del documento | Prueba | Verificable en |
|---|---|---|
| El modelo tiene 3.482.562 parámetros | A1 | 10 s |
| El sistema es determinista y reproducible entre máquinas | A2 | 30 s |
| AUROC 0,9967 sobre 1.597 registros de prueba | A4, A5 | 1 min |
| El flujo corre de punta a punta sobre señal real | A3, A6 | 5 min |
| El filtrado es de fase cero | B1 | 20 s |
| Pan–Tompkins tiene siete etapas y refina ±50 ms | B2 | 20 s |
| Doce de los trece descriptores hacen el trabajo | B3 | 20 s |
| Solo la tira de ritmo tiene 10 s reales en formato 3×4 | B4 | 20 s |
| El balanceo no cambia AUROC, cambia el umbral | C1 | 10 s |
| La sensibilidad cae a 0,375 en la cohorte externa | C2 | 20 s |
| El material clínico está anonimizado y con control de divulgación | C3 | 20 s |
| El detector previo contaba doble | D1 | 20 s |
| El sistema reconoce y declara sus propios límites | D2, D4, D5 | 5 min |
