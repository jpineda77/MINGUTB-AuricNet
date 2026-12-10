# 02 · Instalación

Qué necesita, cómo instalarlo, cómo comprobar que quedó bien, y qué hacer si
no.

---

## Lo mínimo

| | |
|---|---|
| **Python** | 3.9 o superior. Todo el trabajo se hizo en **3.11** |
| **Disco** | 200 MB para el repositorio; 2,4 GB más si descarga la base pública |
| **Memoria** | 4 GB bastan para inferencia; 8 GB para reentrenar |
| **GPU** | No hace falta. Todo corre en CPU, y así se midieron los tiempos |
| **Sistema** | Desarrollado en macOS (Apple M2). Probado también en Linux x86-64 |

No necesita GPU para nada de lo que este repositorio ofrece probar. Un
registro se clasifica en 0,21 s de mediana en CPU.

---

## Instalación

```bash
git clone https://github.com/<usuario>/JPINEDAMAESTRIA.git
cd JPINEDAMAESTRIA

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Sin Git LFS

El repositorio **no** usa Git LFS, a propósito: el archivo más grande son los
puntos de control, de 14,0 MB, muy por debajo del límite de 100 MB por archivo
de GitHub. Un `git clone` normal lo trae todo completo.

```bash
ls -lh modelos/entregable/best.pt modelos/derivacion_ii/best.pt
#  -> 14 MB cada uno
```

La razón de no usarlo, aunque se pudiera: en una cuenta gratuita LFS trae una
cuota de 1 GB de transferencia al mes, que con estos objetos son unos quince
clones antes de que GitHub empiece a rechazarlos. Para un repositorio cuyo
propósito es que lo clonen, esa cuota es un riesgo y no una mejora.

---

## Qué instala cada dependencia, y qué deja de funcionar sin ella

Esto importa porque no todas son imprescindibles. Si una falla al instalar,
puede seguir adelante sabiendo exactamente qué pierde.

| Paquete | Para qué | Sin él |
|---|---|---|
| `numpy`, `scipy` | aritmética de señales, filtros, detección de picos | nada funciona |
| `torch` | el modelo | nada funciona |
| `pandas` | tablas y metadatos | nada funciona |
| `scikit-learn` | AUROC, AUPRC, matriz de confusión | fallan los experimentos 7 y 8 |
| `matplotlib` | las figuras | los experimentos corren pero no dibujan |
| `flask` | servidor de la aplicación | no puede levantar la aplicación |
| `pymupdf` | extracción vectorial de trazos desde PDF | la aplicación arranca pero rechaza PDF; falla el experimento 5 |
| `scikit-image` | umbralizado de Otsu para imagen rasterizada | la aplicación rechaza PNG y JPG |
| `pillow` | manejo de imágenes | ídem |
| `pydicom` | lectura de ECG en DICOM | la aplicación rechaza DICOM |
| `openpyxl` | leer `Diagnostics.xlsx` | no puede reentrenar desde la base pública |

### Por qué Flask y no FastAPI

No fue una preferencia. FastAPI exige `pydantic >= 2`, y el entorno de
trabajo —una instalación de Anaconda con Spyder, donde se hizo todo el
desarrollo— tenía `pydantic 1.10`. Instalar FastAPI habría actualizado
`pydantic` en el entorno base, con riesgo de romper Spyder a mitad del
trabajo de grado. Flask no tiene esa dependencia. El comentario está en
`requirements.txt`, en el código, desde el día en que se decidió.

---

## Comprobar que quedó bien

### Comprobación rápida

```bash
python scripts/verificar_entorno.py
```

Debe terminar en `Puede ejecutar los nueve experimentos.` y
`Puede levantar la aplicacion.`

### Comprobación completa

```bash
bash scripts/prueba_de_humo.sh
```

Ejecuta los nueve experimentos, el control de divulgación, la tabla de
arquitectura y la aplicación, de
punta a punta, y falla ruidosamente en el primer paso que no funcione. Tarda
entre uno y tres minutos.

Lo que debe ver al final:

```
Todo paso: 13 de 13 pasos.
Las figuras quedaron en salidas/.
```

Si algo falla, la salida le dice en qué paso y le muestra las últimas veinte
líneas del error.

---

## La base de datos pública

**No la necesita** para los nueve experimentos, para la aplicación, ni para
los veinte ECG de demostración. Solo hace falta para reentrenar el modelo
desde cero o para reproducir la selección de particiones.

```bash
python datos/chapman_shaoxing/descargar.py
```

El script le dice de dónde bajarla, con qué nombres debe quedar la carpeta y,
cuando ya esté en disco, la verifica: cuenta los 10.646 registros, comprueba
que cada uno tenga 5.000 muestras y 12 columnas, y compara las firmas
SHA-256 contra `checksums.txt`.

Si la guarda en otro disco, no edite el código: apunte con una variable de
entorno.

```bash
export AFDET_DATOS=/Volumes/Externo/ECGData
```

Detalles en [docs/07 · Los datos](07-LOS-DATOS.md).

---

## Entrenar desde cero

Solo tiene sentido si descargó la base. La primera corrida construye la caché
de señal preprocesada, que tarda unos minutos y ocupa varios gigabytes.

```bash
python -m afdet.train \
    --task afib_vs_rest \
    --model se_resnet1d \
    --use-hrv \
    --seed 1 \
    --run-name mi_corrida
```

La corrida queda en `artifacts/mi_corrida/`, con el mismo contenido que
`modelos/entregable/`: `best.pt`, `training.json`, `splits.json`,
`metrics_test.json`, `predictions_test.csv` y `report_test.txt`.

En un Apple M2, en CPU, la configuración del entregable tarda unas tres horas
y media hasta la parada temprana. Con `--epochs 8` tiene una versión corta
para comprobar que el entrenamiento arranca.

> Las particiones son **por paciente** y se fijan con la semilla. Dos
> corridas con la misma semilla ven exactamente los mismos registros en
> entrenamiento, validación y prueba. Dos corridas con semillas distintas no,
> y sus cifras no son comparables entre sí.

---

## Subir el repositorio (solo para el autor)

El material clínico pesa casi un gigabyte y vive en la máquina del
investigador, no en la nube. `scripts/armar_repositorio.command` lo trae, le
aplica el control de divulgación, verifica que ninguna llave de
seudonimización se haya colado y lo empaqueta.

```bash
# recomendado: deja el material pesado en .zip aparte, para una Release
bash scripts/armar_repositorio.command release

# alternativa: lo mete en datos/, y entonces sí haría falta Git LFS
bash scripts/armar_repositorio.command repositorio
```

**Prefiera `release`.** Un adjunto de Release se puede borrar y deja de estar
disponible. Un archivo que entra al historial de Git sobrevive en cada clon y
en cada bifurcación que alguien haya hecho, y no se puede retirar. Con
material clínico, esa diferencia no es un detalle de ingeniería.

Antes del primer `git push`, la lista de comprobación de
[docs/08 · Ética y privacidad](08-ETICA-Y-PRIVACIDAD.md), punto por punto. El
procedimiento completo de publicación, con las órdenes exactas, está en
[`SUBIR-A-GITHUB.md`](../SUBIR-A-GITHUB.md).
