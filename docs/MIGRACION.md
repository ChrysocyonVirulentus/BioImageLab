# Migración: dónde quedó cada cosa y qué cambió

## Mapa viejo → nuevo
| Antes (`bioImageLab/nucleo/…`) | Ahora (`bioimagelab/…`) |
|---|---|
| `filtrador/ realzador/ segmentador/ transformador/ cuantificador/ modelador/ analizador/` | `metodos/…` (idénticos; solo cambia la línea `from … import registrar_en`, salvo las correcciones listadas abajo) |
| `preprocesador/normalizador/` | `metodos/normalizador/` (dominio `normalizacion`) |
| `preprocesador/corrector/` | `metodos/corrector/` — **sección propia** (dominio `correccion`), ver "Por qué `corrector/`" |
| `analizador/plots/Estetica.py` (`Estetica`, `EsteticaGrafico`) | `estetica/` (`EstiloGrafico` + presets JSON + exportadores); `Estetica.py` queda como alias de compatibilidad |
| `monadas/Either_Result.py` | `nucleo/Either_Result.py` (corregido) |
| `controlador/Controlador_BioImagen.py` (`BioImagenData`) | `nucleo/Tipos_Dato.py` + `entrada_salida/Lectores.py` |
| `gestorLab/Registro_Metodos.py` | `nucleo/Registro_Metodos.py` (+ metadatos inferidos) |
| `controlador/Controlador_*.py` (8) + `Controlador_Base.py` | `motor/Aplicador.py` (+ `PoliticaDominio`) |
| `controlador/Estrategias_Aplicacion.py` | `motor/Estrategias_Aplicacion.py` |
| `gestorLab/Flujo_Trabajo.py`, `Gestor_Lab.py` | `motor/Grafo_Pipeline.py`, `motor/Ejecutor.py` |
| `gestorLab/Constructor_Flujo_Trabajo.py`, `Validar_Flujo_Trabajo.py` | `especificacion/Constructor.py`, `motor/Validacion.py` |
| `gestorLab/Operacion.py`, `Categoria_Operacion.py`, `Validacion_Operacion.py` | absorbidos por `Nodo`, `TipoDato` y `Validacion` |
| `analizador/plots/QC_Visualizacion.py` | `servicio/Control_Calidad.py`, reescrito sobre las cajas Either del nuevo motor; usa los paneles de `bioimagenes.py` |
| `*_backup.py`, `___init__.py`, `__initi__.py`, `output/`, rutas absolutas en `test.yaml` | eliminados / reparados |

## YAML
Compatible: `nombre_pipeline`, `etapas`, bloques, `split`, `merge`, `anchor`, `canal`, `tipo_aplicacion`, `params`.
Nuevo: `modo: estricto|suave|tiempo_real` (el viejo `modo_estricto: bool` se sigue leyendo), `dominio:` opcional,
`nombre:`, `entradas:`. `con_referencia` se acepta y equivale a `por_corte_espaciotemporal`.

## Cambios de comportamiento (revisalos)
1. **dtype**: al reinsertar un canal se promueve el dtype (antes `uint16` truncaba silenciosamente un resultado en [0,1]).
2. **`to_uint8` / `to_uint16`** sobre algunos canales devuelven una imagen con *solo* esos canales (un array 5D no mezcla
   dtypes); con `canal: null` se conservan todos. Los canales tienen nombre (`C3`) y `canal:` acepta nombre o índice.
3. **Máscaras binarias 0/255 → 0/1** al entrar a cuantificadores (varios exigen binaria 0/1; los segmentadores devuelven 0/255).
4. **Métodos con varias salidas** (wavelet, sobel…): el DAG sigue por la primera de igual shape y avisa (WARN) del descarte.
5. **`remuestreo`/`redimensionar`** pasan a "shape libre" (cambiar el tamaño es su objetivo).
6. Los cuantificadores ahora reciben **máscara real** (antes se pasaba por `metadata` y no llegaba al método).
7. Los parámetros de `__call__` (modo, angulo, por_region…) ahora son alcanzables desde `params:`.
8. Un método desconocido o un parámetro mal escrito se detecta **antes** de ejecutar, con sugerencia ("¿quisiste decir…?").

## Por qué `corrector/` y no `preprocesador/`
`normalizador` cambia la **escala o el tipo** de los valores (zscore, to_uint8); `corrector` **repara defectos de adquisición**
(iluminación desigual, hot/dead pixels, rayado, deformaciones). Tienen entradas, riesgos y cadencias de uso distintos y mezclarlos
en "preprocesamiento" ocultaba que una corrección puede destruir señal si se aplica mal. Ahora son dos secciones hermanas, con el mismo
patrón de nombres que el resto (`filtrador`→filtracion, `corrector`→correccion). `preprocesamiento:` sigue valiendo como etiqueta libre de
un bloque del YAML. Si preferís otra organización es un `git mv` y no cambia el código (el registro se arma por decoradores, no por rutas).

## Funciones modificadas (autorizadas; no cambian su matemática)
| método | problema | cambio |
|---|---|---|
| `cuantificacion/haralick` | `NameError: GLCM` | usa `GrayLevelCoocurrenceMatrix` (el nombre real de la clase) |
| `cuantificacion/metricas_esqueleticas` | skimage `label` recibe conectividad 1–2, no 4/8 | traducción 4→1, 8→2 |
| `filtracion/bilateral`, `filtracion/mediana` | OpenCV no acepta float64 (ni uint16 con máscara grande) | conversión temporal a float32 / `scipy.ndimage.median_filter`; devuelven el dtype de entrada |
| `filtracion/bm3d` | bm3d ≥ 4 espera el enum `BM3DStages` | mapeo de `'hard'/'all'` al enum |
| `realzado/laplaciano_cero` | devuelve puntos, no una imagen | declarado con `salida=TABLA` y `columnas_salida=(x, y, orientacion)`: una fila por punto |
| `realzado/psf_simulacion` | (era mi auditor: no le pasaba la imagen opcional) | sin cambios en la función |
| `segmentacion/random_walk` | skimage retiró `multichannel` | `channel_axis` |
| `segmentacion/superpixel_slic` | skimage renombró `max_iter` | `max_num_iter` |
| `segmentacion/corte_grafico` | `slic`/RAG sobre 2D; además re-indexaba una imagen ya etiquetada | `channel_axis=None`, RAG con 3 canales, sin doble indexado |
| `segmentacion/segmentacion_espectral` | `np.maximum`/`np.diag`/`np.eye` sobre matriz sparse | operaciones sparse (mismo resultado, sin densificar n_píxeles²) |
| `transformacion/gabor` | devolvía (H,W,n_filtros) | nuevo parámetro `salida`: `banco` (original, por defecto) · `magnitud_max` · `orientacion` |
| `transformacion/hough` | `canny` importado de `skimage.filters` | `skimage.feature` |
| `transformacion/transformada_abel` | método por defecto inexistente para la directa; recorte de 1 columna; `center`→`origin` | `hansenlaw` en directa, relleno al shape de entrada, compatible con ambas versiones de PyAbel |
| `transformacion/distancia_geodesica` | semillas float usadas como índice | `semillas > 0` |
| `correccion/rollingBall` | `_chequear_radio` sin `self` | corregido (y registrado en `correccion`) |
| `filtracion/wavelet`, `transformacion/wavelet` | devuelven coeficientes de distinto tamaño | marcados **no ejecutables** con motivo (hace falta decidir: tipo COLECCION, modo reconstrucción o tabla de energías) |
| `transformacion/deformar` | necesita campos de desplazamiento (arrays) | marcado no ejecutable con motivo |

Nota de dependencias: tu `requirements.txt` lista `abel==0.0.6`; el paquete de PyPI que el código importa como `abel` es **PyAbel**.

## Nuevo en esta etapa
- `corrector/iluminacion/ajuste_superficie.py` (AjustePolinomial, AjustePlano, AjusteMediana) y `sombreado.py` completo, con variantes
  parametrizables por YAML (`sombreado_polinomial`, `sombreado_plano`, `sombreado_mediana_stack`, `sombreado_lowpass`).
  `piso_relativo` evita que la división explote donde el polinomio extrapola cerca de cero (lo detectó el QC sobre una imagen real).
- Sistema de estilos (`estetica/`, `docs/ESTILOS.md`), dominio `graficos` (18 plots), `bioimagen graficar` y `bioimagen estilos`.
- `Control_Calidad.py` + `bioimagenes.py` conectado al estilo; `qc:` en el YAML y `--qc` en el CLI.

## Pendiente / límites conocidos
- **modelado** (14 clases): listadas, no ejecutables en pipelines hasta tener adaptador a la API fit/predict.
- **Gráficos de imagen** (`mip_proyeccion`, `stack_viewer`...) funcionan dentro del DAG; `overlay_mascara` necesita un puerto de máscara.
- **`.svs`**: lee un nivel reducido de la pirámide (≤4096 px por lado, RGB). Probado solo con una pirámide TIFF sintética.
- `.ics/.ids`: lector nativo probado con tus archivos; otros bioformatos vía `bioio` (no probado aquí, requiere Java).
- Métodos que exigen una PSF (richardson_lucy, tikhonov, wiener) o un kernel/curvas por array: sin origen en el DAG aún.
- Los temas web (CSS/Plotly/ECharts/Chart.js) se generan y validan estructuralmente; no se renderizaron en un navegador.
- El `Readme.md` de la raíz todavía describe la arquitectura de controladores (salvo el árbol de carpetas, que actualicé).
