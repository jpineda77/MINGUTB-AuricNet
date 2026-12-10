# 01 · Inicio rápido

Cinco minutos, sin entrenar nada, sin descargar la base de datos.

Si solo va a hacer una cosa con este repositorio, haga esta.

---

## Paso 1 · Clonar e instalar

```bash
git clone https://github.com/<usuario>/JPINEDAMAESTRIA.git
cd JPINEDAMAESTRIA

python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Compruebe que los dos modelos llegaron completos. **Deben pesar 14 MB cada
uno**; el repositorio no usa Git LFS, así que un clon normal los trae enteros:

```bash
ls -lh modelos/entregable/best.pt modelos/derivacion_ii/best.pt
```

## Paso 2 · Comprobar que todo está

```bash
python scripts/verificar_entorno.py
```

Este script no es decorativo. Dice qué paquetes tiene, qué le falta, si los
modelos llegaron completos y, al final, carga el punto de control y cuenta sus
parámetros. Debe terminar con:

```
  parametros entrenables: 3.482.562
          coincide con el documento (3.482.562)
  ...
  Puede ejecutar los nueve experimentos.
  Puede levantar la aplicacion.
```

Si algo falla, [docs/10](10-SOLUCION-DE-PROBLEMAS.md) tiene el síntoma, la
causa y el arreglo.

## Paso 3 · Su primer electrocardiograma

```bash
python experimentos/01_ver_un_ecg.py
```

Abre un registro de fibrilación auricular del conjunto de prueba, imprime el
rango de cada derivación en milivoltios y guarda dos figuras en `salidas/`.
Abra `salidas/01_derivacion_II_afib.png` y mire la separación entre los
complejos. Es desigual. Eso, y no otra cosa, es lo que el modelo aprende a
reconocer.

## Paso 4 · Clasificar los veinte ECG de demostración

```bash
python experimentos/09_lote_de_demostracion.py
```

Pasa los veinte PDF de `datos/demos/` por el sistema completo —extracción
vectorial del trazado, digitalización, detección de QRS, descriptores,
modelo— y compara cada probabilidad con `datos/demos/clave.csv`.

Lo que debe ver:

```
  coinciden con la clave (4 decimales):  20 de 20
  aciertos de clasificacion:             15 de 20
  tiempo por registro: mediana 0,21 s
```

**Las veinte probabilidades deben coincidir hasta la cuarta cifra decimal.**
La clave se generó en otra máquina y otro sistema operativo; si coinciden, el
despliegue es determinista y usted está ejecutando exactamente el mismo
sistema que produjo los resultados publicados.

**Los cinco errores también son parte del resultado**, y no un defecto de la
demostración. El lote está armado a propósito con los casos difíciles: cuatro
aleteos auriculares (el modelo marca positivo en tres), una fibrilación de
baja amplitud y una con respuesta ventricular regularizada. Un lote con veinte
casos fáciles habría dado 20 de 20 y no habría enseñado nada.

> No lea «15 de 20» como el desempeño del sistema. El desempeño está medido
> sobre 1.597 registros de prueba y es AUROC 0,9967; esto es una selección
> deliberada de casos límite. Las cifras reales están en
> [docs/06](06-REPRODUCIR-EL-DOCUMENTO.md).

## Paso 5 · La aplicación

```bash
python -m webapp.app --port 5001
```

Abra `http://127.0.0.1:5001` y arrastre `datos/demos/ecg_16.pdf`.

Es un aleteo auricular. El sistema lo clasifica como fibrilación con
probabilidad 0,82. **Es un falso positivo, y es el caso que mejor explica este
trabajo**: el modelo decide sobre la irregularidad del intervalo entre
latidos, el aleteo con conducción variable produce esa misma irregularidad, y
por tanto el error no es un accidente de entrenamiento sino una consecuencia
de aquello en lo que el modelo se apoya. Arrastre después `ecg_05.pdf`, que
es otro aleteo y sí sale negativo, y compare los dos paneles de descriptores.

[docs/04](04-LA-APLICACION.md) explica cada panel de la pantalla.

---

## Lo que acaba de verificar

| | |
|---|---|
| El entorno carga el modelo y sus 3.482.562 parámetros coinciden con el documento | paso 2 |
| El flujo completo corre de punta a punta sobre señal real | paso 3 |
| El sistema es determinista entre máquinas: 20 de 20 probabilidades idénticas | paso 4 |
| La aplicación recibe un PDF impreso, lo digitaliza y decide | paso 5 |
| El sistema falla donde el documento dice que falla | pasos 4 y 5 |

## A dónde ir ahora

- Quiere **probarlo todo, de forma ordenada** → [docs/03 · Guía de pruebas](03-GUIA-DE-PRUEBAS.md)
- Quiere **entender la herramienta** → [docs/04 · La aplicación](04-LA-APLICACION.md)
- Quiere **experimentar y romper cosas** → [docs/05 · Experimentar](05-EXPERIMENTAR.md)
- Quiere **verificar una cifra del documento** → [docs/06 · Reproducir el documento](06-REPRODUCIR-EL-DOCUMENTO.md)
- Es jurado y quiere **el recorrido corto** → siga con el paso a paso de
  [docs/03](03-GUIA-DE-PRUEBAS.md), que está ordenado por lo que más importa
  verificar.
