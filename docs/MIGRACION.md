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
| `filtracion/wavelet`, `transformacion/wavelet`, `filtracion/piramide_laplaciana` | devolvían coeficientes de distinto tamaño (no encajaban en el DAG) | **ya no se registran**: sus clases son los *motores* de la nueva arquitectura multiescala (ver abajo y `docs/MULTIESCALA.md`) |
| `transformacion/deformar` | necesita campos de desplazamiento (arrays) | marcado no ejecutable con motivo |

Nota de dependencias: tu `requirements.txt` lista `abel==0.0.6`; el paquete de PyPI que el código importa como `abel` es **PyAbel**.

## Nuevo en esta etapa
- `corrector/iluminacion/ajuste_superficie.py` (AjustePolinomial, AjustePlano, AjusteMediana) y `sombreado.py` completo, con variantes
  parametrizables por YAML (`sombreado_polinomial`, `sombreado_plano`, `sombreado_mediana_stack`, `sombreado_lowpass`).
  `piso_relativo` evita que la división explote donde el polinomio extrapola cerca de cero (lo detectó el QC sobre una imagen real).
- Sistema de estilos (`estetica/`, `docs/ESTILOS.md`), dominio `graficos` (18 plots), `bioimagen graficar` y `bioimagen estilos`.
- `Control_Calidad.py` + `bioimagenes.py` conectado al estilo; `qc:` en el YAML y `--qc` en el CLI.

## Valores provisorios para parámetros obligatorios
Los métodos que exigían un parámetro (`gaussiano/sigma`, `filtrado_notch/puntos_ruido`, `convolucion_frecuencia`, `correccion_bordes` y
`kernel_personalizado` con `kernel`, `kernel_separable/kernel_x`, `integral_de_linea/curvas`, `transformacion_afin/matriz`) ahora corren en cualquier DAG:
`@registrar_en(..., defaults_provisorios={...})` declara un valor de reserva **junto a la clase** (la firma de Python sigue exigiendo el parámetro).
Usarlo genera un **aviso** al compilar (modo estricto lo permite) y otro en el `log.txt` de cada nodo, y `bioimagen ayuda` lo muestra. Elegí valores neutros:
sigma=1.0, kernels = identidad (no modifican la imagen), notch en (20, 30) (el ejemplo del docstring), una curva diagonal corta. Cada docstring lleva una
NOTA que indica ajustarlo. Además, los kernels, puntos y curvas ahora se pueden **escribir en el YAML** (las listas se convierten a arrays según la anotación).
`integral_de_linea` devuelve una TABLA (una fila por curva).

## Multiescala: nueva arquitectura (ver `docs/MULTIESCALA.md`)
- Nueva clase **`ResultadoMultiescala`** (`nucleo/Multiescala.py`) y nuevo tipo de dato **`TipoDato.MULTIESCALA`**: homologan wavelet, pirámide laplaciana y
  espacio-escala (DoG). Escala 1 = la más fina; arrays `[T,Z,C,h,w]`; reconstrucción exacta (error ~1e-12) para las tres familias.
- Nueva sección **`multiescala/`** con las descomposiciones (`wavelet`, `piramide_laplaciana`, `espacio_escala`) y `reconstruir`. Los motores son tus clases
  `WaveletTransform`, `PiramideLaplaciana` y `Gaussiano` (sin cambios de lógica; ya no están registradas como métodos).
- Cada sección que usa multiescala opera sobre el resultado: `filtracion/{denoising_multiescala, aislar_escalas}`, `realzado/realce_multiescala`,
  `transformacion/{fusion_multiescala, compresion_multiescala}`, `cuantificacion/{estadisticos_multiescala, textura_multiescala}`.
- **Rompe** los YAML que usaban `filtracion/piramide_laplaciana` (devolvía solo el primer nivel con un aviso): ahora es `multiescala/piramide_laplaciana` + `reconstruir`.
  `filtracion/wavelet` y `transformacion/wavelet` nunca corrieron en un pipeline.
- Motor: nuevo camino "directo" para métodos cuyas entradas son TABLA o MULTIESCALA, y camino de descomposición; el validador avisa si una descomposición no se reconstruye ni se mide.

## Correctores implementados (`corrector/`)
| método | qué hace | notas |
|---|---|---|
| `hot_pixels`, `dead_pixels` | reemplazan píxeles anómalos por la mediana local; modo `temporal` (solo defectos estables), `mapa_defectos`, `valor_muerto` | rechazan (error) si detectan > `max_fraccion` (1 %) para no borrar señal |
| `striping` | rayas horizontales/verticales: perfil por línea − su suavizado (`sigma`), aditivo o multiplicativo | las rayas más anchas que `sigma` no se distinguen de la iluminación |
| `rigida` | traslación (correlación cruzada subpíxel refinada) + rotación opcional (espectros en polares) | rotación fuera de `rotacion_maxima` ⇒ **error**, no corrección silenciosa |
| `afin` | ECC (`cv2.findTransformECC`): traslación, euclidiana o afín completa | no convergencia ⇒ error con sugerencias |
| `demons`, `elastica`, `b_splines` | registro no rígido: demonios fluido / demonios elástico / FFD con B-splines cúbicas | **no son inocuos**: verificar con `--qc`; reducen >90 % del error en deformaciones suaves sintéticas |

Todos alinean cuadros del volumen `[T,Z,Y,X]` de un canal (`eje: t|z`, `referencia: primero|media|mediana|anterior`) y llevan `tipo_aplicacion: global` por defecto
(nuevo `aplicacion_por_defecto` del registro). Aplican el resultado con **funciones de transformación**: `TransformacionAfin` y `Traslacion` (nuevas en
`transformador/geometricos`) y `Deformar` (modo `grid`). Nuevo cuantificador `cuantificacion/deriva` mide el desplazamiento por cuadro: sirve para decidir si registrar
y para comprobar que la deriva posterior es ~0 (hay un test que encadena `deriva → rigida → deriva`).
Hallazgo: `phase_cross_correlation` de skimage con su normalización por defecto devolvía 0 en texturas suaves; se usa correlación cruzada con ventana de Hann y refinamiento.

## Pendiente / límites conocidos
- **modelado** (14 clases): listadas, no ejecutables en pipelines hasta tener adaptador a la API fit/predict.
- **Alinear canales entre sí** (diferencias cromáticas, mencionado en `afin`): el motor procesa un canal por paso; haría falta un método que reciba dos canales a la vez.
- **Multiescala**: faltan SWT (wavelet estacionaria), curvelets/shearlets y gráficos de descomposiciones.
- **Gráficos de imagen** (`mip_proyeccion`, `stack_viewer`...) funcionan dentro del DAG; `overlay_mascara` necesita un puerto de máscara.
- **`.svs`**: lee un nivel reducido de la pirámide (≤4096 px por lado, RGB). Probado solo con una pirámide TIFF sintética.
- `.ics/.ids`: lector nativo probado con tus archivos; otros bioformatos vía `bioio` (no probado aquí, requiere Java).
- Métodos que exigen una PSF (richardson_lucy, tikhonov, wiener) o un kernel/curvas por array: sin origen en el DAG aún.
- Los temas web (CSS/Plotly/ECharts/Chart.js) se generan y validan estructuralmente; no se renderizaron en un navegador.
- El `Readme.md` de la raíz todavía describe la arquitectura de controladores (salvo el árbol de carpetas, que actualicé).
