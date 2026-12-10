# 09 · La arquitectura

El modelo, capa por capa, con los números generados a partir de los pesos y no
escritos a mano.

---

## Regenerar todo lo que sigue

```bash
python scripts/tabla_arquitectura.py
```

Instrumenta el modelo con ganchos de PyTorch, hace una pasada hacia delante
real con una entrada `(1, 12, 5000)` y un vector de 13 descriptores, y anota de
cada módulo con parámetros: forma de entrada, forma de salida,
hiperparámetros y número de parámetros entrenables. La tabla de 74 filas del
Anexo A del documento **la escribió este script**.

La diferencia importa: una tabla escrita a mano documenta lo que el autor cree
que construyó; esta documenta lo que construyó.

La salida completa está en
[`docs/evidencias/tabla_arquitectura.txt`](evidencias/tabla_arquitectura.txt).

---

## La forma general

Dos ramas que se funden en una cabeza.

```
ECG (12 × 5000)                 13 descriptores de RR
      │                                   │
  SE-ResNet1D                      rama densa
  stem + 4 etapas                  13 → 32 → 32
      │                                   │
  avg_pool ⊕ max_pool                     │
      │                                   │
     512 ────────────── concatenar ─────── 32
                         │
                    544 → 128 → 1
                         │
                      logit
```

La rama densa existe porque la decisión clínica de fibrilación auricular se
apoya en la variabilidad del intervalo RR, y darle esa información al modelo
de forma explícita —en lugar de esperar que la red la derive sola de la señal—
es lo que permite después **mostrarle al usuario el criterio** sobre el que se
decidió. Es una decisión de interpretabilidad tanto como de desempeño.

---

## El flujo de tensores, medido

| Módulo | Entrada | Salida |
|---|---|---|
| `stem.0` Conv1d(12→64, k15, s2, p7) | 1×12×5000 | 1×64×2500 |
| `stem.1` BatchNorm1d | 1×64×2500 | 1×64×2500 |
| `stem.3` MaxPool1d(k3, s2) | 1×64×2500 | 1×64×1250 |
| etapa 1, dos bloques de 64 canales | 1×64×1250 | 1×64×1250 |
| etapa 2, dos bloques de 128 canales (s2 al entrar) | 1×64×1250 | 1×128×625 |
| etapa 3, dos bloques de 192 canales (s2 al entrar) | 1×128×625 | 1×192×313 |
| etapa 4, dos bloques de 256 canales (s2 al entrar) | 1×192×313 | 1×256×157 |
| `avg_pool` AdaptiveAvgPool1d | 1×256×157 | 1×256×1 |
| `max_pool` AdaptiveMaxPool1d | 1×256×157 | 1×256×1 |
| `hrv_branch` 13→32, BN, ReLU, dropout, 32→32 | 1×13 | 1×32 |
| `head.0` Linear(544→128) | 1×544 | 1×128 |
| `head.3` Linear(128→1) | 1×128 | 1×1 |

Las dos agrupaciones adaptativas se **concatenan**, no se promedian: 256 + 256
= 512. El promedio dice cuánto hay en promedio, el máximo dice si hubo algún
evento fuerte en alguna parte, y en una señal donde lo importante puede ser un
latido de 157 posiciones, las dos cosas no son la misma.

---

## Los parámetros, por dónde están

Modelo de 12 derivaciones, **3.482.562 parámetros entrenables**:

| Bloque | Parámetros | % |
|---|---|---|
| `stem` | 11.648 | 0,3 % |
| etapa 1 (64 canales) | 117.392 | 3,4 % |
| etapa 2 (128 canales) | 419.360 | 12,0 % |
| etapa 3 (192 canales) | 991.536 | 28,5 % |
| etapa 4 (256 canales) | 1.805.376 | **51,8 %** |
| cabeza del *backbone* (**no se usa**) | 65.793 | 1,9 % |
| rama densa de RR | 1.568 | 0,0 % |
| cabeza de fusión | 69.889 | 2,0 % |

**Dos cosas que vale la pena leer en esta tabla.**

La mitad del modelo está en la última etapa, donde la señal ya está reducida a
157 posiciones. Es el reparto habitual de una ResNet y explica por qué la
entrada de 5.000 muestras no domina el coste.

Y los **65.793 parámetros de la cabeza del *backbone* no participan en la
pasada hacia delante de `MultimodalNet`**: el *backbone* trae su propia cabeza
de clasificación, que queda sin usar cuando se envuelve en la red multimodal.
Existen en el punto de control, se entrenan a cero gradiente y no afectan el
resultado. Los parámetros efectivos son **3.416.769**. El documento reporta
3.482.562 porque es lo que el punto de control contiene y lo que cualquier
recuento independiente va a dar, y declara esta distinción en lugar de
quedarse con la cifra que le convenga.

### Las otras configuraciones

| Modelo | Parámetros |
|---|---|
| MultimodalNet + SE-ResNet1D, 12 derivaciones | 3.482.562 |
| MultimodalNet + SE-ResNet1D, derivación II | 3.472.002 |
| SE-ResNet1D solo, 12 derivaciones | 3.411.105 |
| SE-ResNet1D solo, derivación II | 3.400.545 |
| BaselineCNN | 348.865 |
| BaselineCNN + rama de RR | 387.554 |

Entre el modelo de 12 derivaciones y el de derivación II hay 10.560 parámetros
de diferencia, y están todos en la primera convolución: 11.520 frente a 960.
Todo lo demás es idéntico.

`BaselineCNN` es la reconstrucción de la red del trabajo previo, incluida para
que la comparación sea con algo y no contra el vacío.

---

## El campo receptivo

Cuánto de la señal ve una unidad de la última capa. Se calcula con

```
r_ℓ = r_{ℓ-1} + (k_ℓ − 1) · j_{ℓ-1}        j_ℓ = j_{ℓ-1} · s_ℓ
```

siguiendo la ruta principal de la rama convolucional:

| Capa | k | s | RF (muestras) | salto | RF (ms) |
|---|---|---|---|---|---|
| `stem.conv` | 15 | 2 | 15 | 2 | 30,0 |
| `stem.maxpool` | 3 | 2 | 19 | 4 | 38,0 |
| etapa1.bloque1.conv1 | 7 | 1 | 43 | 4 | 86,0 |
| etapa1.bloque2.conv2 | 7 | 1 | 115 | 4 | 230,0 |
| etapa2.bloque2.conv2 | 7 | 1 | 283 | 8 | 566,0 |
| etapa3.bloque2.conv2 | 7 | 1 | 619 | 16 | 1.238,0 |
| etapa4.bloque1.conv1 | 7 | 2 | 715 | 32 | 1.430,0 |
| **etapa4.bloque2.conv2** | 7 | 1 | **1.291** | 32 | **2.582,0** |

**2.582 ms es el número que justifica la arquitectura.** A 60 lpm un ciclo
cardíaco dura 1.000 ms: una unidad de la última capa ve entre dos y tres
latidos completos y puede, en principio, aprender la relación entre
intervalos consecutivos, que es el rasgo que define la fibrilación auricular.

Compare con la red del trabajo previo:

| | campo receptivo |
|---|---|
| SE-ResNet1D | 1.291 muestras = **2.582 ms** |
| BaselineCNN | 62 muestras = **124 ms** |

124 ms es menos que un complejo QRS y mucho menos que un intervalo RR.
**Esa red no podía ver la irregularidad del ritmo ni en principio**: lo que
sea que aprendiera, no era eso. Es la razón arquitectónica —no empírica— por
la que se cambió de red, y el motivo por el que esta tabla está en el
documento.

---

## Los bloques

### Bloque residual con atención por canal

Cada bloque, en su ruta principal: Conv1d(k7) → BN → ReLU → Dropout →
Conv1d(k7) → BN → **SE** → suma del atajo → ReLU.

El atajo es la identidad cuando la forma no cambia, y una Conv1d(k1) con BN
cuando cambian los canales o la longitud (al entrar a las etapas 2, 3 y 4).

### Squeeze-and-Excitation

Dos capas lineales por bloque, con razón de reducción 8:

| Etapa | canales | SE |
|---|---|---|
| 1 | 64 | 64 → 8 → 64 |
| 2 | 128 | 128 → 16 → 128 |
| 3 | 192 | 192 → 24 → 192 |
| 4 | 256 | 256 → 32 → 256 |

Agrupa cada canal a un escalar, aprende un peso por canal y reescala. En una
señal de 12 derivaciones esto equivale a aprender a qué derivaciones y a qué
filtros aprendidos atender, que es una operación con sentido físico aquí y no
solo un bloque de moda.

### La rama densa de RR

`13 → 32 → BatchNorm → ReLU → Dropout → 32 → 32`. 1.568 parámetros, el 0,04 %
del modelo.

Los trece descriptores entran **estandarizados**, con media y desviación
calculadas **solo sobre el conjunto de entrenamiento** y guardadas dentro del
punto de control como *buffers* (`hrv_mean`, `hrv_std`, dos vectores de 13).

**Es el único parámetro del flujo ajustado con datos, y por tanto el único
punto por el que podría filtrarse información entre particiones.** Que viajen
dentro del punto de control, y no se recalculen en cada inferencia, es lo que
hace que un ECG nuevo se procese exactamente igual que los de prueba. Se ven
ejecutando `python experimentos/06_clasificar_un_registro.py`.

---

## El entrenamiento

| | |
|---|---|
| Optimizador | AdamW, lr 1e-3, weight decay 1e-4 |
| Programación | OneCycleLR, `pct_start` 0,2 |
| Lote | 32 |
| Recorte de gradiente | 5,0 |
| Pérdida | entropía cruzada binaria con `pos_weight` |
| `pos_weight` | 4,98 (tarea principal), 0,25 (auxiliar) — `n_neg/n_pos` **solo en entrenamiento** |
| Épocas | tope 60 |
| Parada temprana | AUPRC de validación, paciencia 12 |
| Selección del umbral | índice de Youden, **sobre validación** |
| Corrida del entregable | mejor época 34, parada en 46, AUPRC de validación 0,98473 |

Dos decisiones que no son convencionales y tienen motivo:

**La monitorización es AUPRC, no AUROC.** Con prevalencia del 16,7 %, el AUROC
se mueve poco entre modelos y el AUPRC distingue mejor; y es la métrica que
corresponde cuando lo que importa es el valor predictivo positivo.

**El umbral se elige sobre validación, nunca sobre prueba.** Elegir el umbral
sobre el conjunto con el que después se reporta convierte la evaluación en un
ajuste. `experimentos/07_barrer_el_umbral.py` muestra los tres criterios
—Youden, F1 máximo, sensibilidad objetivo— y los tres se calculan siempre
sobre validación.

### El aumento de datos

Siete transformaciones, cada una con su probabilidad, en
`afdet/augment.py`:

| Transformación | p | Qué simula |
|---|---|---|
| `add_gaussian_noise` (0,02 × desviación del registro) | 0,5 | ruido de adquisición |
| `time_shift` (hasta ±500 muestras) | 0,5 | el registro no empieza en un latido concreto |
| `amplitude_scale` (0,85 – 1,15) | 0,5 | ganancia distinta del equipo |
| `per_lead_scale` (σ = 0,08) | 0,3 | contacto desigual entre electrodos |
| `baseline_wander` | 0,3 | respiración y movimiento |
| `lead_dropout` (hasta 2 derivaciones) | 0,2 | electrodo suelto |
| `powerline_noise` | 0,2 | interferencia de red |

Cada una está ahí porque corresponde a algo que de verdad le pasa a un
electrocardiograma, no porque figure en una lista de aumentos habituales.

`lead_dropout` no se aplica en la configuración de derivación II, por una
razón obvia: con un solo canal, suprimirlo deja la entrada vacía.

---

## El punto de control

`modelos/entregable/best.pt` contiene cuatro claves:

| Clave | Qué es |
|---|---|
| `model_state` | pesos, estado de BatchNorm y los dos vectores de estandarización de RR |
| `config` | la configuración completa de la corrida — es lo que la hace reproducible |
| `epoch` | la mejor época: 34 |
| `val_auprc` | 0,98473 |

El recuento de tensores de `model_state` es 3.489.073 valores, de los cuales
**3.482.562 son parámetros** y 6.511 son estado: las estadísticas de
BatchNorm (`running_mean`, `running_var`, `num_batches_tracked`) y los dos
vectores `hrv_mean`/`hrv_std`. `scripts/verificar_entorno.py` hace esa
separación y la comprueba contra la cifra del documento.

El umbral **no** vive en `best.pt`: vive en `config` y en
`metrics_test.json`, y la aplicación lo lee de ahí al arrancar. Por eso
`/api/salud` lo devuelve: `"umbral": 0.38746777176856995`.

---

## Qué más hay en `afdet/`

| Archivo | Qué hace |
|---|---|
| `config.py` | toda la configuración; el resto del código no tiene rutas ni hiperparámetros literales |
| `data.py` | carga de la base, caché, particiones, reparación de registros |
| `preprocess.py` | filtros, remuestreo, normalización |
| `features.py` | Pan–Tompkins y los trece descriptores |
| `models.py` | SE-ResNet1D, MultimodalNet, BaselineCNN |
| `augment.py` | las siete transformaciones |
| `train.py` | el bucle de entrenamiento |
| `evaluate.py`, `metrics.py` | métricas, intervalos de confianza, informes |
| `predict.py` | inferencia sobre un registro, con descriptores y fiabilidad |
| `image_io.py` | digitalización de PDF e imagen |
| `dicom_io.py` | lectura del IOD de forma de onda |
| `paper_eval.py` | el experimento de ida y vuelta por papel |
| `sweep.py`, `compare.py` | barridos y comparación de corridas |
| `utils.py` | semillas, registro, utilidades |

Un experimento queda descrito por completo con `config.py` más la semilla, y
esa es la propiedad que hace que `training.json` baste para reproducir
cualquiera de las 43 corridas.
