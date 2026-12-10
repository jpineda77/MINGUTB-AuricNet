# Evidencias

Lo que usted debería ver cuando ejecute. Si su salida no se parece a esto, es
un hallazgo: abra un *issue*.

Las capturas de la aplicación se tomaron con Playwright a escala 2 sobre la
aplicación realmente en ejecución, con los dos modelos de `modelos/`. Las de
mayor tamaño se reescalaron a la mitad para la vista web; las figuras de
matplotlib están tal como las generan los experimentos.

---

## La aplicación

| Archivo | Qué muestra |
|---|---|
| `01-pantalla-inicial.png` | la pantalla al abrir, antes de subir nada |
| `02-alcance-y-limites.png` | el panel de alcance y límites, que la aplicación muestra sin que se lo pidan |
| `03-veredicto-afib.png` | veredicto sobre fibrilación auricular (CSV, p ≈ 0,9997) |
| `04-veredicto-sinusal.png` | veredicto sobre ritmo sinusal (CSV, p < 0,0001) |
| `05-veredicto-limitrofe.png` | un caso limítrofe: margen pequeño sobre el umbral |
| `06-veredicto-aleteo.png` | **el falso positivo**: aleteo auricular clasificado como fibrilación |
| `07-trazado-con-complejos.png` | el trazado con los picos R marcados |
| `08-panel-de-descriptores.png` | los trece descriptores de variabilidad del RR |
| `09-digitalizacion-desde-pdf.png` | el panel de digitalización: vía, formato, escala, segundos reales por derivación |
| `10-lectura-dicom.png` | metadatos de un DICOM, con la fiabilidad rebajada por los 250 Hz |
| `11-pantalla-completa-afib.png` | la pantalla entera, de arriba abajo, en un caso de fibrilación |

Reproducirlas: `python -m webapp.app --port 5001 --run-dir modelos/entregable
--run-dir-imagen modelos/derivacion_ii`, y los archivos de
[docs/03, prueba A6](../03-GUIA-DE-PRUEBAS.md).

## Las figuras del documento

| Archivo | Qué muestra | Se regenera con |
|---|---|---|
| `12-pan-tompkins-etapas.png` | las siete etapas de Pan–Tompkins, una por panel | `experimentos/03_detector_paso_a_paso.py` |
| `13-poincare-tres-ritmos.png` | diagramas de Poincaré de fibrilación, ritmo sinusal y aleteo | `experimentos/04_descriptores_hrv.py` |

## Los experimentos

Cada una es la salida real de su experimento, con los parámetros por omisión.

| Archivo | Experimento |
|---|---|
| `exp_01_doce_derivaciones_afib.png` | 1 · las doce derivaciones |
| `exp_01_derivacion_II_afib.png` | 1 · la derivación II ampliada |
| `exp_02_filtros_afib_0.5-40Hz.png` | 2 · antes y después del pasa-banda |
| `exp_03_pan_tompkins_afib.png` | 3 · el detector etapa por etapa |
| `exp_04_poincare.png` | 4 · Poincaré sobre tres ritmos |
| `exp_05_previsualizacion_ecg_04.png` | 5 · la señal leída superpuesta al trazado impreso |
| `exp_05_recuperada_ecg_04.png` | 5 · la señal recuperada del papel |
| `exp_07_barrido_umbral.png` | 7 · el barrido de umbral |

## La arquitectura

| Archivo | Qué es |
|---|---|
| `tabla_arquitectura.txt` | la tabla capa por capa, los recuentos por bloque y el campo receptivo, **generados instrumentando los pesos** |

```bash
python scripts/tabla_arquitectura.py
```

## El control de divulgación

| Archivo | Qué es |
|---|---|
| `verificacion_control_divulgacion.png` | los sellos de 24 hojas tratadas, apilados, para comprobar **con los ojos** que la línea de edad quedó tapada |

Lo genera `scripts/control_de_divulgacion.py --hojas ...` y solo aparece
cuando se tratan las hojas, que viven en la *Release*. Véase
[docs/08](../08-ETICA-Y-PRIVACIDAD.md).
