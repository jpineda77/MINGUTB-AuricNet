# 08 · Ética y privacidad

Qué material clínico se publica, cómo se anonimizó, cómo se verificó, qué no
se publica y bajo qué condiciones puede usarlo.

**Si va a usar `datos/ccjn/` o `datos/lectura_ciega/`, lea este documento
completo.** No es un trámite: son datos de salud de 218 personas reales que
no eligieron estar aquí.

---

## Condiciones de uso

Al usar el material clínico de este repositorio usted acepta:

1. **No intentar reidentificar a ningún paciente**, ni directamente ni
   cruzando estas tablas con otras fuentes.
2. **No redistribuir** el material clínico fuera de las condiciones de la
   licencia [CC BY 4.0](../LICENSE-DATOS.md), y conservar estas condiciones
   junto a cualquier copia.
3. **No usarlo con fines asistenciales.** No es un dispositivo médico.
4. **Reportar, no difundir**, cualquier dato identificable que haya
   sobrevivido al proceso: abra un *issue* describiendo dónde lo vio, sin
   reproducir el dato.
5. **Citar la fuente** si publica resultados derivados.

---

## Marco del estudio

| | |
|---|---|
| Diseño | retrospectivo, sin riesgo |
| Institución | Clínica Cardiovascular Jesús de Nazareth, Cartagena, Colombia |
| Material | 528 electrocardiogramas en PDF, 218 pacientes, junio–septiembre de 2026 |
| Aval | comité de ética institucional |
| Autorización | institucional, para el uso investigativo de los registros |
| Consentimiento | no se solicitó individualmente, por tratarse de un estudio retrospectivo sin riesgo sobre registros ya existentes |

Un estudio retrospectivo sin riesgo con aval de comité no equivale
automáticamente a autorización para publicar los datos en abierto. **Quien
reutilice este material debe verificar que su propio uso está cubierto por su
propio marco ético**, y el autor recomienda a quien replique el ejercicio en
otra institución confirmar con su comité el alcance de la publicación antes
de abrir el material.

---

## De qué había que proteger a los pacientes

Los PDF que entrega el electrocardiógrafo Mindray son datos de salud
**plenamente identificables por dos vías a la vez**:

1. **El nombre del archivo era el documento de identidad del paciente.**
2. **La cabecera de la hoja traía quemados** el documento, el nombre completo,
   la edad, el sexo y la fecha y hora exacta de la toma.

---

## Cómo se anonimizó

El procedimiento está en [`tools/anonimizar_ccjn.py`](../tools/anonimizar_ccjn.py),
682 líneas, publicado en este repositorio para que pueda auditarse. Cuatro
decisiones merecen explicación.

### 1 · Seudónimos con HMAC y sal, no con un contador

```python
seudonimo = hmac.new(sal, documento.encode(), hashlib.sha256).hexdigest()[:16]
```

La sal son 32 bytes aleatorios generados con `secrets`. Un contador (`001`,
`002`, …) o un hash sin sal permitirían reconstruir la correspondencia a quien
tuviera la lista de documentos. Con sal, **no se puede recalcular el seudónimo
de un documento sin tener la sal**, y la sal vive junto a la tabla de
correspondencia, nunca junto a los datos.

El seudónimo publicado tiene la forma `CCJN-0024_01`: un identificador de
paciente y el orden del registro, que es lo que hace falta para agrupar
registros del mismo paciente sin decir de quién son.

### 2 · La página se rehace, no se tapa

Esto es lo más importante de todo el procedimiento.

> Dibujar un rectángulo blanco sobre un PDF **no elimina nada**: la imagen
> JPEG original sigue incrustada en el archivo y se extrae con dos líneas de
> pymupdf.

La página se **rasteriza de nuevo**, la redacción se quema sobre los píxeles,
y se escribe un archivo nuevo sin rastro del original y sin metadatos. El
resultado es una imagen en la que el dato no está oculto: **no está**.

### 3 · La redacción es fija; el OCR solo lee

Los dos rectángulos que se borran están fijados en coordenadas de página,
verificados sobre la plantilla del equipo. El OCR se usa únicamente para
**leer** la edad, el sexo, las mediciones y la interpretación. Si el OCR
falla, el registro pierde esos campos pero la anonimización se aplica igual.

Al revés —que la redacción dependiera de que el OCR encontrara el nombre—
sería inaceptable, porque un OCR que falla produciría una hoja identificable.

### 4 · Qué se conserva, y por qué

Se conservan el trazado completo, la calibración del pie (25 mm/s, 10 mm/mV,
los filtros), las mediciones del equipo (frecuencia ventricular, PR, QRS,
QT/QTc, ejes) y la interpretación automática. **Todo eso es información
clínica del registro, no del paciente**, y es justamente lo que hace esta
cohorte utilizable: la interpretación del equipo sirve de preetiqueta para que
el especialista confirme en lugar de anotar desde cero.

| Dato | Qué se hizo |
|---|---|
| Documento de identidad | eliminado del nombre de archivo y de la hoja |
| Nombre completo | eliminado de la hoja |
| Fecha y hora exacta | eliminada; en la tabla sobrevive **solo mes y año** |
| Orden de los registros de un paciente | conservado en un índice |
| Edad | extraída a la tabla; **90 años o más se agrupan como «90+»** |
| Sexo | extraído a la tabla |
| Trazado, calibración, mediciones, interpretación | conservados |

La fecha y hora exacta se eliminó porque es un cuasi-identificador: cruzada
con el registro de admisiones señala a una persona concreta.

---

## Verificación de la anonimización

> Una anonimización que no se comprueba es una declaración de intenciones.

El script **relee cada archivo ya anonimizado** y busca rastros: rechaza
cualquier secuencia de seis o más dígitos y cualquier texto alfabético
inesperado en la franja donde vivía el nombre. El resultado queda en dos
tablas, una fila por registro:

```bash
python -c "
import pandas as pd
for f in ['verificacion_phi','verificacion_phi_imagenes']:
    d = pd.read_csv(f'datos/ccjn/tablas/{f}.csv')
    print(f, dict(d.ok.value_counts()))
"
```

```
verificacion_phi {1: 528}
verificacion_phi_imagenes {1: 528}
```

**528 de 528 en ambas.**

### La verificación independiente

Esa verificación la hizo el mismo script que anonimizó, lo que es un conflicto
de interés metodológico. Se repitió de forma **independiente**, con otro
código y otros criterios, sobre las 528 hojas:

| Comprobación | Resultado |
|---|---|
| Hojas con capa de texto | **0 de 528** (ningún carácter extraíble) |
| Hojas con objetos de dibujo | 0 de 528 |
| Imágenes incrustadas por hoja | exactamente 1 |
| Páginas por hoja | exactamente 1 |
| Patrones de documento de identidad | 0 |
| Fechas completas | 0 |
| Pares de palabras en mayúsculas (posibles nombres) | 0 |
| Errores de lectura | 0 |

Una hoja sin capa de texto no se puede consultar con búsqueda de texto, lo
que elimina la vía de extracción más obvia. `scripts/armar_repositorio.command`
repite esta verificación antes de empaquetar y **se detiene** si encuentra algo.

---

## El control de divulgación

La anonimización eliminó los identificadores directos. **Eso no bastaba.**

Quedaban cuasi-identificadores: la edad exacta, el sexo y el mes del registro.
Una edad de 3 años en una serie de 528 registros de una sola institución, en
un mes concreto, es una combinación casi única; y la hoja imprimía
«Edad: 3» en el sello.

**Cinco de los 528 registros corresponden a menores de edad** (3, 6, 6, 7 y 7
años). El tope superior ya estaba agrupado en «90+» desde el origen, pero el
extremo inferior no.

[`scripts/control_de_divulgacion.py`](../scripts/control_de_divulgacion.py)
cierra ese hueco, en tres pasos:

### 1 · Agrupar la edad

Las edades exactas dejan de publicarse. En su lugar, siete rangos:
`<18`, `18-29`, `30-44`, `45-59`, `60-74`, `75-89`, `90+`.

Se agruparon **52 edades**; las ocho de «90+» ya venían agrupadas. El límite
inferior en 18 no es estético: agrupa a los menores en una sola clase para que
ninguno quede señalado por su edad.

### 2 · Medir y corregir la k-anonimidad

El script cuenta cuántas filas comparte cada combinación de
(edad, sexo, mes) y, donde una combinación seguía apuntando a **una sola
fila**, suprime el campo menos valioso para el análisis. El orden del
sacrificio es deliberado: primero el sexo, luego el mes, y la edad agrupada
solo como último recurso, porque es la que describe la cohorte.

Resultado, en `datos/ccjn/control_de_divulgacion.json`:

| | |
|---|---|
| Combinaciones únicas antes | 13 |
| Celdas de `sexo` suprimidas | 11 |
| Celdas de `anio_mes` suprimidas | 7 |
| Celdas de `edad` suprimidas | 1 |
| **k mínimo final** | **2** |
| Combinaciones únicas restantes | **0** |

19 celdas suprimidas de 528 filas. Ninguna combinación publicada identifica ya
a una sola fila.

### 3 · Tapar la línea de edad en las hojas

Las hojas también imprimían «Edad: N». El script cubre esa franja del sello
—por geometría, porque las hojas no tienen capa de texto que buscar— y escribe
en su lugar una referencia al rango publicado en la tabla.

Y emite una **hoja de contacto**: una lámina con los sellos de 24 hojas
tratadas, apilados, en `docs/evidencias/verificacion_control_divulgacion.png`.
La comprobación de que el sello quedó tapado no debe hacerse leyendo un número
en una consola: debe verse.

Para repetirlo o inspeccionarlo sin escribir nada:

```bash
python scripts/control_de_divulgacion.py --simular
```

El script es idempotente. Los respaldos con la edad exacta quedan como
`*.csv.sin_agrupar`, excluidos por `.gitignore`, y **no se publican**.

---

## Lo que NO se publica, y no se va a publicar

### La llave de seudonimización

Dos carpetas, que **no salen de la institución**:

```
ccjn_LLAVE_NO_DISTRIBUIR/
    correspondencia.csv      documento -> paciente_seudonimo
    sal.txt                  la sal de 32 bytes
revision_cardiologo/LLAVE_INVESTIGADOR_NO_COMPARTIR/
    llave_124_registros.csv  el desciego de la lectura
```

Su propio archivo de advertencia lo dice:

> Esta carpeta permite reidentificar a los pacientes del estudio. NO debe
> salir de la Clínica Cardiovascular Jesús de Nazareth ni acompañar al
> conjunto de datos anonimizado en ningún envío, anexo o repositorio. Si se
> pierde la sal, la reidentificación deja de ser posible, que es el
> comportamiento deseado una vez cerrado el estudio.

**No la solicite.** Nadie fuera de la clínica puede entregarla, y el autor
tampoco. `.gitignore` excluye los patrones `*LLAVE*`, `*NO_DISTRIBUIR*`,
`*NO_COMPARTIR*`, `correspondencia.csv` y `sal.txt`, y
`scripts/armar_repositorio.command` **aborta** si encuentra cualquiera de
ellos dentro del repositorio. Eso es una red de seguridad, no un sustituto de
la verificación manual.

### Los PDF originales

Los 528 PDF tal como salieron del equipo, con nombre, documento y fecha
quemados en la hoja. No están, no estarán, y `.gitignore` excluye
`**/originales/`, `**/sin_anonimizar/`, `**/con_phi/` y `*.dcm`.

### Las edades exactas

Se publican en rangos. Los respaldos con el valor exacto se quedan en la
máquina del investigador.

---

## Por qué las hojas van en una *Release* y no en el repositorio

Decisión deliberada, y la razón es irreversibilidad.

Un adjunto de una *Release* de GitHub **se puede borrar**, y deja de estar
disponible. Un archivo que entra al historial de Git sobrevive en cada clon
que alguien haya hecho y en cada bifurcación, y no se puede retirar aunque se
reescriba el historial del original.

Con 719 MB de hojas clínicas, esa diferencia no es un detalle de ingeniería:
es la diferencia entre poder corregir un error y no poder.

Por eso `scripts/armar_repositorio.command` tiene el modo `release` por
omisión, y `.gitignore` excluye `datos/ccjn/hojas/` y
`datos/lectura_ciega/ecg/` a propósito.

---

## Las 124 hojas de la lectura ciega

Van en la *Release* igual que las de la cohorte, con una condición adicional:
**no llevan impresa la interpretación del equipo.**

Si la llevaran, la lectura de la especialista habría dejado de servir como
patrón de referencia, porque habría estado anclada por lo que el equipo ya
decía. Las hojas se publican en ese estado precisamente para que quien quiera
repetir el ejercicio obtenga una lectura comparable.

---

## Lista de comprobación antes de publicar

Para el autor, punto por punto, antes de cada `git push`.

```bash
# 1. No hay llaves ni correspondencias dentro del repositorio
find . -iname '*LLAVE*' -o -iname '*NO_DISTRIBUIR*' -o -iname '*NO_COMPARTIR*' \
       -o -iname 'correspondencia.csv' -o -iname 'sal.txt' | grep -v '^./.git/'
#    -> debe salir vacío

# 2. El control de divulgación está aplicado y k >= 2
python scripts/control_de_divulgacion.py --simular | grep -E 'k minimo|unica'

# 3. No quedan edades exactas publicadas
python -c "
import pandas as pd
d = pd.read_csv('datos/ccjn/tablas/cohorte_ccjn.csv')
exactas = [x for x in d.edad.dropna().unique() if str(x).isdigit()]
print('edades exactas:', exactas or 'ninguna')
"

# 4. No hay respaldos sin agrupar a punto de subirse
git status --porcelain | grep sin_agrupar      # -> vacío

# 5. Ninguna hoja tiene patrones identificables
#    (lo hace armar_repositorio.command, y aborta si falla)
bash scripts/armar_repositorio.command release

# 6. MIRAR la hoja de contacto, con los ojos
open docs/evidencias/verificacion_control_divulgacion.png

# 7. Todo sigue funcionando
bash scripts/prueba_de_humo.sh

# 8. Qué se va a subir exactamente
git add -A && git status
git diff --cached --stat | tail -5
```

El paso 6 no se puede automatizar y es el que más importa. Los demás son
redes de seguridad.

---

## Si encuentra un dato identificable

1. **No lo redistribuya** ni lo reproduzca en ningún sitio público.
2. Abra un *issue* describiendo **dónde** lo vio —archivo, fila, zona de la
   hoja— **sin reproducir el dato**.
3. El autor retirará el material afectado de la *Release*, corregirá el
   procedimiento y publicará de nuevo.

Que esto sea posible es la razón por la que las hojas están en una *Release*.
