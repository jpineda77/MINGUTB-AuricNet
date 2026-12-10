# Detección de fibrilación auricular en ECG de 12 derivaciones

**Herramienta de apoyo diagnóstico basada en redes neuronales profundas.**
Material completo del trabajo de grado para optar al título de Magíster en
Ingeniería, Universidad Tecnológica de Bolívar.

José David Pineda Arregocés · Maestría en Ingeniería, énfasis en Sistemas y
Computación · Cartagena, Colombia · 2026

> **Herramienta de investigación.** No es un dispositivo médico, no está
> validada clínicamente y no debe usarse para decisiones asistenciales.
> **Sobre aleteo auricular este modelo marca positivo el 41 % de las
> veces**: ante un trazado con sospecha de aleteo, su resultado no decide
> nada.

---

## Qué es esto

Una herramienta que recibe un electrocardiograma en **cuatro formatos**
—CSV de señal, DICOM, imagen y PDF de un trazado impreso— y devuelve la
probabilidad de fibrilación auricular, su margen respecto del umbral de
decisión, el trazado con los complejos detectados y las trece medidas de
variabilidad del intervalo RR que sostienen la decisión.

Este repositorio contiene **todo lo necesario para reproducir la
investigación**: el código, los modelos entrenados, los datos derivados,
el material de demostración y nueve experimentos que permiten probar el
sistema parte por parte.

| | |
|---|---|
| **Desempeño interno** | AUROC 0,9967 (IC 95 %: 0,9948–0,9983), sensibilidad 0,992, especificidad 0,976 sobre 1.597 registros de prueba |
| **Validación externa** | 528 electrocardiogramas de una cohorte clínica colombiana |
| **Modelo** | SE-ResNet1D + rama densa de 13 descriptores de RR · 3.482.562 parámetros |
| **Código** | 6.493 líneas de Python en 30 archivos (`afdet/`, `webapp/`, `tools/`), más 707 de interfaz |
| **Para probarlo** | 9 experimentos (1.665 líneas) y 6 utilidades (1.648) |
| **Verificaciones** | 38 pruebas catalogadas, con criterio de aceptación y resultado |

---

## Empezar en cinco minutos

```bash
git clone https://github.com/<usuario>/JPINEDAMAESTRIA.git
cd JPINEDAMAESTRIA

python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/verificar_entorno.py      # dice qué tienes y qué te falta
python experimentos/01_ver_un_ecg.py     # tu primer ECG, sin descargar nada
```

Los nueve experimentos funcionan **sin descargar la base de datos
completa**: el repositorio incluye registros de ejemplo y los veinte
electrocardiogramas de demostración.

Para levantar la aplicación:

```bash
python -m webapp.app --port 5001
```

y abrir `http://127.0.0.1:5001`. Arrastra `datos/demos/ecg_16.pdf`: es un
aleteo auricular que el modelo clasifica como fibrilación con probabilidad
0,82. Es el caso que mejor explica el trabajo.

---

## Qué hay en cada carpeta

```
JPINEDAMAESTRIA/
├── afdet/              El paquete: datos, filtros, descriptores, modelos,
│                       entrenamiento, evaluación, digitalización
├── webapp/             La aplicación con servidor (Flask + PyTorch), 4 formatos
├── app_autonoma/       La misma red en el navegador, sin instalar nada (ONNX)
├── tools/              Herramientas de línea de órdenes del estudio externo
│
├── experimentos/       ⭐ Nueve experimentos para probar el sistema parte por parte
├── scripts/            Verificación del entorno, prueba de humo, utilidades
│
├── datos/
│   ├── ejemplos/       Nueve registros de ejemplo, uno por ritmo
│   ├── demos/          20 ECG impresos en PDF, con su clave de verdad
│   ├── chapman_shaoxing/   Script de descarga de la base pública (2,4 GB)
│   ├── ccjn/           Cohorte clínica colombiana: tablas y hojas
│   └── lectura_ciega/  Material y resultados de la lectura por especialista
│
├── modelos/            Los dos modelos desplegados, con sus métricas
├── resultados/         Métricas y configuración de las 43 corridas
└── docs/               ⭐ La guía completa, diez documentos
    └── evidencias/     Lo que deberías ver cuando ejecutes
```

---

## La guía

| Documento | Para qué |
|---|---|
| [01 · Inicio rápido](docs/01-INICIO-RAPIDO.md) | Cinco minutos, sin entrenar nada |
| [02 · Instalación](docs/02-INSTALACION.md) | Entorno, dependencias, comprobaciones |
| [03 · Guía de pruebas](docs/03-GUIA-DE-PRUEBAS.md) | **Paso a paso, prueba por prueba, con lo que debe salir** |
| [04 · La aplicación](docs/04-LA-APLICACION.md) | Levantarla, usarla, qué significa cada panel |
| [05 · Experimentar](docs/05-EXPERIMENTAR.md) | Los nueve experimentos y cómo romperlos |
| [06 · Reproducir el documento](docs/06-REPRODUCIR-EL-DOCUMENTO.md) | De cada tabla y figura al comando que la produce |
| [07 · Los datos](docs/07-LOS-DATOS.md) | Qué es cada conjunto, de dónde sale, cómo obtenerlo |
| [08 · Ética y privacidad](docs/08-ETICA-Y-PRIVACIDAD.md) | Marco normativo, anonimización, verificación, acceso |
| [09 · La arquitectura](docs/09-ARQUITECTURA.md) | El modelo capa por capa |
| [10 · Solución de problemas](docs/10-SOLUCION-DE-PROBLEMAS.md) | Síntoma, causa, arreglo |
| [Evidencias](docs/evidencias/README.md) | Capturas y figuras: lo que debe salir en cada paso |

---

## Los nueve experimentos

Cada uno se ejecuta solo, imprime qué está haciendo y **qué deberías
estar viendo**, y guarda sus figuras en `salidas/`.

| | Experimento | Qué enseña |
|---|---|---|
| 1 | `01_ver_un_ecg.py` | Qué hay dentro de un registro y por qué el umbral del detector no puede ser absoluto |
| 2 | `02_probar_filtros.py` | Los filtros con tus parámetros, y por qué el filtrado es de fase cero |
| 3 | `03_detector_paso_a_paso.py` | Pan–Tompkins etapa por etapa, y cómo romperlo |
| 4 | `04_descriptores_hrv.py` | Las trece variables sobre tres ritmos, y qué las degrada |
| 5 | `05_digitalizar_una_hoja.py` | Recuperar la señal de un papel, y el límite del formato 3×4 |
| 6 | `06_clasificar_un_registro.py` | De dónde sale cada número de la respuesta |
| 7 | `07_barrer_el_umbral.py` | Que el umbral no es un detalle: es la decisión clínica |
| 8 | `08_comparar_balanceo.py` | Las cuatro estrategias de balanceo y lo que dio cada una |
| 9 | `09_lote_de_demostracion.py` | Los veinte ECG de una vez, contra la clave |

Empieza por el 1 y sigue el orden; cada uno te dice cuál es el siguiente.

---

## Reproducibilidad

El experimento 9 es la verificación de que estás ejecutando el mismo
sistema que produjo los resultados publicados:

```bash
python experimentos/09_lote_de_demostracion.py
```

Si tus veinte probabilidades coinciden con `datos/demos/clave.csv` hasta
la cuarta cifra decimal —y deberían, porque la clave se generó en otra
máquina y otro sistema operativo—, el despliegue es determinista.

Para reproducir una cifra concreta del documento, el mapa completo está en
[docs/06](docs/06-REPRODUCIR-EL-DOCUMENTO.md).

---

## Datos

| Conjunto | Qué es | Dónde está |
|---|---|---|
| **Chapman–Shaoxing** | 10.646 ECG de 12 derivaciones, 500 Hz, 10 s. Base pública con anotación por cardiólogo | No se redistribuye. `python datos/chapman_shaoxing/descargar.py` |
| **Ejemplos** | Nueve registros del conjunto de prueba, uno por ritmo | `datos/ejemplos/` |
| **Demostración** | 20 ECG impresos en PDF con su clave | `datos/demos/` |
| **Cohorte CCJN** | 528 ECG de la Clínica Cardiovascular Jesús de Nazareth, anonimizados, con tablas derivadas | `datos/ccjn/` — ver [docs/08](docs/08-ETICA-Y-PRIVACIDAD.md) |
| **Lectura ciega** | Lectura de 124 registros por médica internista, a ciegas | `datos/lectura_ciega/` |

**La base Chapman–Shaoxing no se redistribuye aquí**: son 2,4 GB, tiene su
propia licencia y sus autores la publican en una fuente estable. El script
de descarga la obtiene, verifica la integridad y construye la caché.

---

## Licencias

- **Código** (`afdet/`, `webapp/`, `tools/`, `experimentos/`, `scripts/`):
  [MIT](LICENSE).
- **Datos y modelos** (`datos/`, `modelos/`, `resultados/`):
  [CC BY 4.0](LICENSE-DATOS.md).
- La base Chapman–Shaoxing conserva la licencia de sus autores y no se
  redistribuye en este repositorio.

Si usas este material, cita el trabajo: ver [CITATION.cff](CITATION.cff).

---

## Advertencia y límites

Lo que este sistema **no** hace, escrito antes de que nadie lo descubra
por su cuenta:

1. **No es un dispositivo médico.** No tiene marcación regulatoria, no ha
   sido evaluado prospectivamente y no debe intervenir en ninguna decisión
   asistencial.
2. **Sobre aleteo auricular marca positivo el 41 % de las veces.** El
   83 % de sus falsos positivos son arritmias auriculares. Sobre ritmos
   sinusales la tasa de falso positivo es inferior al 1 %.
3. **El rendimiento sobre entrada de imagen no está caracterizado.** No
   existe en este trabajo un conjunto de ECG en imagen con etiqueta de
   referencia con el que medirlo.
4. **El umbral viaja con el modelo, no con la población.** Se fijó sobre
   el conjunto de validación de una cohorte hospitalaria china. Aplicarlo
   a otra población requiere recalibración y verificación.
5. **En la cohorte clínica colombiana, la concordancia con el
   electrocardiógrafo cayó a 0,801 de AUROC.** La lectura ciega por
   especialista mostró después que el patrón de referencia del propio
   equipo era incorrecto en la mayoría de los casos que declaraba
   positivos. Ese hallazgo —y no las cifras de la base pública— es la
   conclusión del trabajo.

---

## Cómo contribuir o preguntar

Abre un *issue* en el repositorio. Si vas a reportar un resultado que no
reproduce, incluye la salida de `python scripts/verificar_entorno.py`.
