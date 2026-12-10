# 10 · Solución de problemas

Síntoma, causa, arreglo. Ordenado por lo que más se rompe.

Antes de nada:

```bash
python scripts/verificar_entorno.py
```

Casi todo lo que llega como «no funciona» lo resuelve esa salida en diez
segundos. **Y si abre un *issue*, péguela**: sin ella nadie puede ayudarle.

---

## Instalación

### `modelos/entregable/best.pt` no pesa 14 MB

**Causa.** El clon quedó incompleto. Este repositorio **no** usa Git LFS, así
que un `git clone` normal debe traer los dos puntos de control enteros, de
14,0 MB cada uno.

```bash
ls -lh modelos/entregable/best.pt modelos/derivacion_ii/best.pt
git fsck            # ¿hay objetos dañados?
```

Si el archivo pesa unos cientos de bytes y empieza con
`version https://git-lfs.github.com/spec/v1`, entonces alguien reintrodujo LFS
en el repositorio: `git lfs install && git lfs pull` lo arregla. Si no es el
caso, vuelva a clonar: `git clone --depth 1 <url>` y compruebe de nuevo.

### `ModuleNotFoundError: No module named 'afdet'`

**Causa.** Está ejecutando desde otro directorio, o con el intérprete
equivocado.

```bash
cd /ruta/a/JPINEDAMAESTRIA
source .venv/bin/activate
python -c "import afdet; print(afdet.__file__)"
```

Los experimentos añaden la raíz del repositorio a `sys.path` por su cuenta, así
que `python experimentos/01_ver_un_ecg.py` funciona desde la raíz. Lo que no
funciona es `python -I`: el modo aislado bloquea las importaciones locales a
propósito.

### `pip install -r requirements.txt` falla al instalar `torch`

**Causa.** Habitualmente, una versión de Python demasiado nueva para la que
todavía no hay rueda binaria.

```bash
python --version        # probado en 3.11; en 3.13 pueden faltar ruedas
pip install --upgrade pip
pip install torch       # desde PyPI, sin índice alternativo
```

Si sigue fallando, instale desde las instrucciones oficiales de
<https://pytorch.org/get-started/locally/> para su sistema, y después el resto:
`pip install -r requirements.txt`.

### `pip` dice «externally-managed-environment»

**Causa.** Está instalando en el Python del sistema.

Cree el entorno virtual, que es lo correcto:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Si de verdad necesita el Python del sistema, `pip install --break-system-packages`
funciona, pero no es recomendable.

---

## La aplicación

### Arranca pero rechaza todo PDF

**Causa.** Falta `pymupdf`.

```bash
python -c "import fitz; print('ok')"
pip install pymupdf
```

### Rechaza PNG y JPG pero acepta PDF

**Causa.** Falta `scikit-image` o `pillow`. La vía vectorial de PDF no los
necesita; la rasterizada sí.

```bash
pip install scikit-image pillow
```

### Rechaza DICOM

**Causa.** Falta `pydicom`, o el archivo no es un DICOM de forma de onda.

```bash
pip install pydicom
```

Un DICOM de imagen (una radiografía, por ejemplo) no sirve: el lector espera
el IOD de forma de onda, que es el que contiene la secuencia de la señal. El
mensaje de error lo menciona.

### `Address already in use`

**Causa.** Ya hay algo en ese puerto, posiblemente una instancia anterior que
no se cerró.

```bash
python -m webapp.app --port 5055
# o, para encontrar qué lo ocupa:
lsof -i :5001
```

### La página carga pero no responde al arrastrar un archivo

**Causa.** Error de JavaScript en el navegador.

Abra la consola del navegador (F12) y mire. Si ve un error, péguelo en un
*issue*: ya ocurrió una vez —el panel de digitalización imprimía
`[object Object]` en lugar de los segundos por derivación— y se corrigió.

### El archivo se rechaza por tamaño

**Causa.** El límite de subida es de 12 MB. Cubre un CSV de 12 × 5.000 en
texto (unos 1,5 MB) y un registro DICOM normal con margen.

Un PDF de más de 12 MB casi siempre es un escaneo a resolución innecesaria.
Redúzcalo, o use la vía de línea de órdenes:

```bash
python experimentos/06_clasificar_un_registro.py --archivo su_archivo.pdf
```

---

## Los experimentos

### `No encuentro datos/ejemplos/...`

**Causa.** El clon quedó incompleto.

```bash
ls datos/ejemplos/        # deben ser 10 archivos CSV y un .dcm
```

Si falta alguno, vuelva a clonar. El repositorio no usa Git LFS, así que no
hay un segundo paso de descarga que se le haya podido olvidar.

### El experimento 8 dice que no encuentra `resultados/ablacion_balanceo.json`

**Causa.** El archivo no llegó en el clon.

```bash
ls -l resultados/ablacion_balanceo.json    # unos 9 kB
```

Para recalcularlo hacen falta la base descargada y unas dos horas:
`python scripts/ablacion_balanceo.py --preparar` y luego `--epocas 8`.

### El experimento 7 falla con la cohorte clínica

**Causa.** `predicciones_ccjn.csv` no trae columna de etiqueta: hay que unirlo
con `cohorte_ccjn.csv`. El experimento lo hace **solo**, por `seudonimo`, y
aplica los tres criterios de inclusión. Si falla, es que falta uno de los dos
archivos.

```bash
ls datos/ccjn/tablas/cohorte_ccjn.csv datos/ccjn/tablas/predicciones_ccjn.csv
```

### Las figuras no se generan

**Causa.** Falta `matplotlib`, o no hay un *backend* disponible (típico en un
servidor sin entorno gráfico).

```bash
pip install matplotlib
export MPLBACKEND=Agg       # fuerza el backend sin ventana
```

Los experimentos siguen imprimiendo todos sus números sin figuras.

### El experimento corre pero sus cifras no coinciden con esta documentación

**Esto sí es un hallazgo.** Compruebe antes tres cosas:

```bash
python scripts/verificar_entorno.py | grep -A2 "parametros entrenables"
python experimentos/09_lote_de_demostracion.py | tail -5
git log -1 --oneline
```

Si los parámetros son 3.482.562 y el lote da 20 de 20, está ejecutando el
mismo sistema, y una cifra distinta merece un *issue* con la salida completa.

---

## Entrenamiento

### `FileNotFoundError: .../Diagnostics.xlsx`

**Causa.** No ha descargado la base, o está en otro sitio.

```bash
python datos/chapman_shaoxing/descargar.py --verificar
export AFDET_DATOS=/ruta/a/su/copia      # si vive fuera del repositorio
```

La variable debe apuntar a la carpeta que **contiene** `Diagnostics.xlsx` y
`ECGDataDenoised/`.

### El entrenamiento se queda sin memoria

```bash
python -m afdet.train --task afib_vs_rest --model se_resnet1d --use-hrv --batch-size 16
```

La caché se abre con `mmap`, así que la señal no se carga entera en memoria;
lo que crece con el lote es la activación.

### `No space left on device` al construir la caché

**Causa.** La caché de señal preprocesada son varios gigabytes.

```bash
du -sh cache/
rm -rf cache/            # se reconstruye sola en la siguiente corrida
```

### La primera época tarda muchísimo y las siguientes no

Eso es correcto: la primera corrida construye la caché leyendo 10.646 CSV. A
partir de ahí se lee el `.npy` y cada época tarda lo que debe.

### Reentrené y no me salen las mismas cifras

**Causa probable.** Semilla distinta. Las particiones dependen de la semilla, y
dos corridas con semillas distintas ven registros distintos en entrenamiento,
validación y prueba; sus cifras no son comparables.

```bash
python -c "
import json
print(json.load(open('modelos/entregable/training.json'))['config'])
"
```

Use exactamente esa configuración. Y aun así espere pequeñas diferencias: el
orden de reducción en coma flotante no es idéntico entre versiones de PyTorch
ni entre arquitecturas de CPU.

Lo que **sí** debe reproducirse exactamente es la inferencia con los pesos
publicados: eso es lo que comprueba el experimento 9, y da 20 de 20.

---

## Material clínico

### `python scripts/control_de_divulgacion.py` dice que quedan combinaciones únicas

**Causa.** Añadió filas o columnas a `cohorte_ccjn.csv` y el control tiene que
volver a correr.

```bash
python scripts/control_de_divulgacion.py            # aplica y corrige
cat datos/ccjn/control_de_divulgacion.json
```

Debe terminar con `k_final: 2` o más y
`combinaciones_unicas_restantes: 0`. Si no, **no publique**: revise a mano y
vea [docs/08](08-ETICA-Y-PRIVACIDAD.md).

### `armar_repositorio.command` se detiene diciendo que hay material que no puede publicarse

**Eso es el script funcionando.** Encontró una llave de seudonimización o una
tabla de correspondencia dentro del repositorio. Bórrela y vuelva a ejecutar.
**No publique nada hasta entonces.**

### `armar_repositorio.command` no encuentra la carpeta de origen

```bash
ORIGEN=/ruta/a/MAESTRIA bash scripts/armar_repositorio.command release
```

### El control de divulgación avisa de que falta `pymupdf` y no trata las hojas

Las tablas sí quedaron tratadas; las hojas no.

```bash
pip install pymupdf
python scripts/control_de_divulgacion.py --hojas datos/ccjn/hojas
```

**No publique las hojas sin ese paso**: imprimen «Edad: N» en el sello, y cinco
de los 528 registros son de menores de edad.

---

## Git y publicación

### GitHub rechaza el `push` por tamaño de archivo

**Causa.** Entró un archivo de más de 100 MB. Con el contenido previsto esto
no debería ocurrir: el mayor es de 14,0 MB. Si pasa, es que se colaron las
hojas clínicas, la caché o la base pública.

```bash
find . -type f -size +50M -not -path './.git/*' -exec ls -lh {} \;
```

Las tres están en `.gitignore`; compruebe que no las añadió con `git add -f`.
Si ya lo confirmó, el archivo está en el historial y hay que reescribirlo con
`git filter-repo`. **Es más fácil no llegar ahí**: mire `git status` antes de
confirmar.

### El repositorio se volvió enorme

**Causa.** Probablemente metió las hojas clínicas en el historial.

```bash
du -sh .git
git count-objects -vH
```

Use el modo `release`, que es el que está por omisión, precisamente para no
llegar aquí:

```bash
bash scripts/armar_repositorio.command release
```

---

## Si nada de esto sirve

Abra un *issue* con:

1. La salida completa de `python scripts/verificar_entorno.py`.
2. El comando exacto que ejecutó.
3. El error completo, no solo la última línea.
4. `git log -1 --oneline` y su sistema operativo.

Con esas cuatro cosas casi cualquier problema se diagnostica a la primera. Sin
ellas, no.
