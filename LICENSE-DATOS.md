# Licencia de los datos, los modelos y los resultados

**Creative Commons Attribution 4.0 International (CC BY 4.0)**

Esta licencia cubre:

| Directorio | Contenido |
|---|---|
| `datos/ejemplos/` | Registros de ejemplo, uno por ritmo |
| `datos/demos/` | 20 electrocardiogramas de demostración en PDF y su clave |
| `datos/ccjn/` | Tablas derivadas y hojas anonimizadas de la cohorte clínica |
| `datos/lectura_ciega/` | Material y resultados de la lectura por especialista |
| `modelos/` | Pesos entrenados, métricas y particiones |
| `resultados/` | Artefactos de las corridas reportadas en el documento |
| `docs/evidencias/` | Capturas y figuras de verificación |

Texto completo de la licencia:
<https://creativecommons.org/licenses/by/4.0/legalcode.es>
Resumen legible: <https://creativecommons.org/licenses/by/4.0/deed.es>

## Qué puede hacer

Copiar, redistribuir, adaptar y construir sobre este material, incluso con
fines comerciales, en cualquier medio y formato.

## Con una condición

**Atribución.** Debe dar crédito de manera adecuada, enlazar a la licencia e
indicar si hizo cambios. La forma sugerida de citar está en
[`CITATION.cff`](CITATION.cff).

Cita mínima sugerida:

> Pineda Arregocés, J. D. (2026). *Detección de fibrilación auricular en
> electrocardiogramas de 12 derivaciones mediante redes neuronales profundas*
> [conjunto de datos y modelos]. Universidad Tecnológica de Bolívar.
> Licencia CC BY 4.0.

---

## Lo que NO cubre esta licencia

### La base Chapman–Shaoxing

Los 10.646 registros de la base de Chapman University y el Shaoxing People's
Hospital **no se redistribuyen en este repositorio** y no están cubiertos por
esta licencia. Conservan la licencia que les dieron sus autores. Obténgalos de
la fuente original con `python datos/chapman_shaoxing/descargar.py`, y cítelos
de forma independiente:

> Zheng, J., Zhang, J., Danioko, S., Yao, H., Guo, H., & Rakovski, C. (2020).
> A 12-lead electrocardiogram database for arrhythmia research covering more
> than 10.000 patients. *Scientific Data*, 7, 48.
> <https://doi.org/10.1038/s41597-020-0386-x>

Todo resultado de este trabajo que se apoye en esa base debe citarla.

### Los datos clínicos de la cohorte CCJN

Los 528 registros de la Clínica Cardiovascular Jesús de Nazareth y los
derivados de la lectura ciega se publican bajo CC BY 4.0 **en su forma
anonimizada y con control de divulgación aplicado**, que es la forma en que
aparecen aquí. Ese material tiene además condiciones de uso que la licencia
no deroga y que se detallan en
[`docs/08-ETICA-Y-PRIVACIDAD.md`](docs/08-ETICA-Y-PRIVACIDAD.md):

1. **No se permite ningún intento de reidentificación** de los pacientes, ni
   el cruce de estas tablas con otras fuentes con ese propósito.
2. La llave de seudonimización **no se publicó, no se publicará y no existe
   fuera de la institución**. No la solicite: nadie fuera de la clínica puede
   entregarla.
3. Los números de identificación, nombres y fechas completas se eliminaron en
   origen; las edades se publican en rangos y no de forma exacta. Quien
   encuentre un dato identificable que haya sobrevivido a ese proceso debe
   reportarlo como *issue* y no redistribuirlo.

Este material se recolectó en un estudio retrospectivo sin riesgo, con aval
del comité de ética de la institución y autorización institucional para el uso
investigativo de los registros.

---

## Los modelos

Los pesos en `modelos/` se publican bajo CC BY 4.0, pero se entrenaron sobre
la base Chapman–Shaoxing. Quien los redistribuya o los use como punto de
partida debe citar también esa base.

Los modelos **no tienen validez diagnóstica**. Los límites conocidos están
listados en el `README.md` y desarrollados en
[`docs/04-LA-APLICACION.md`](docs/04-LA-APLICACION.md). El más importante:
sobre aleteo auricular el modelo marca positivo el 41 % de las veces.
