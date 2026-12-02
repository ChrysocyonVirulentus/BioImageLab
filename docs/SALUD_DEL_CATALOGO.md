# Salud del catálogo (auditoría automática)

Total: 152 métodos · ejecutan OK: **106** · fallan: **19** · omitidos: 27

## Fallan con parámetros por defecto sobre datos sintéticos

| método | error |
|---|---|
| `cuantificacion/haralick` | NameError: name 'GLCM' is not defined |
| `cuantificacion/metricas_esqueleticas` | ValueError: Connectivity for 2D image should be in [1, ..., 2]. Got 8. |
| `filtracion/bilateral` | error: OpenCV(5.0.0) /io/opencv/modules/imgproc/src/bilateral_filter.dispatch.cpp:467: error: (-210:Unsupported format or combination of for |
| `filtracion/bm3d` | ImportError: Se requiere bm3d. Instalar con: pip install bm3d |
| `filtracion/mediana` | error: OpenCV(5.0.0) /io/opencv/modules/imgproc/src/median_blur.simd.hpp:887: error: (-210:Unsupported format or combination of formats)  in |
| `filtracion/wavelet` | ImportError: Se requiere PyWavelets (pywt). Instalar con: pip install PyWavelets |
| `realzado/afilacion_wavelet` | ImportError: Se requiere PyWavelets (pywt). Instalar: pip install PyWavelets |
| `realzado/laplaciano_cero` | TypeError: salida tuple no convertible a un volumen de shape (48, 48) |
| `realzado/psf_simulacion` | IndexError: list index out of range |
| `segmentacion/corte_grafico` | ValueError: channel_axis=-1 indicates multichannel, which is not supported for a two-dimensional image; use channel_axis=None if the image i |
| `segmentacion/random_walk` | TypeError: random_walker() got an unexpected keyword argument 'multichannel' |
| `segmentacion/segmentacion_espectral` | ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all(). |
| `segmentacion/superpixel_slic` | TypeError: slic() got an unexpected keyword argument 'max_iter' |
| `transformacion/deformar` | ValueError: Parámetros insuficientes para el modo especificado |
| `transformacion/distancia_geodesica` | IndexError: arrays used as indices must be of integer (or boolean) type |
| `transformacion/gabor` | NameError: name 'cv2' is not defined |
| `transformacion/hough` | ImportError: cannot import name 'canny' from 'skimage.filters' (/usr/local/lib/python3.12/dist-packages/skimage/filters/__init__.py) |
| `transformacion/transformada_abel` | ImportError: Se requiere PyAbel: pip install PyAbel |
| `transformacion/wavelet` | ImportError: Se requiere PyWavelets: pip install PyWavelets |

## Omitidos (no son fallos)

| método | motivo |
|---|---|
| `cuantificacion/correlaciones` | entrada TABLA: requiere una tabla previa |
| `cuantificacion/distribuciones` | entrada TABLA: requiere una tabla previa |
| `cuantificacion/estadisticos_descriptivos` | entrada TABLA: requiere una tabla previa |
| `filtracion/filtrado_notch` | parámetros obligatorios: ['puntos_ruido'] |
| `filtracion/gaussiano` | parámetros obligatorios: ['sigma'] |
| `modelado/dbscan` | no se pudo inferir ningún puerto de entrada |
| `modelado/evaluador_clasificacion` | no se pudo inferir ningún puerto de entrada |
| `modelado/evaluador_clustering` | no se pudo inferir ningún puerto de entrada |
| `modelado/hdbscan` | no se pudo inferir ningún puerto de entrada |
| `modelado/kmeans` | no se pudo inferir ningún puerto de entrada |
| `modelado/logistic_regression` | no se pudo inferir ningún puerto de entrada |
| `modelado/manejador_desbalanceo` | no se pudo inferir ningún puerto de entrada |
| `modelado/pca` | no se pudo inferir ningún puerto de entrada |
| `modelado/random_forest` | no se pudo inferir ningún puerto de entrada |
| `modelado/selector_k` | no se pudo inferir ningún puerto de entrada |
| `modelado/svm` | no se pudo inferir ningún puerto de entrada |
| `modelado/tsne` | no se pudo inferir ningún puerto de entrada |
| `modelado/umap` | no se pudo inferir ningún puerto de entrada |
| `modelado/validador_cruzado` | no se pudo inferir ningún puerto de entrada |
| `realzado/convolucion_frecuencia` | parámetros obligatorios: ['kernel'] |
| `realzado/correccion_bordes` | parámetros obligatorios: ['kernel'] |
| `realzado/kernel_personalizado` | parámetros obligatorios: ['kernel'] |
| `realzado/kernel_separable` | parámetros obligatorios: ['kernel_x'] |
| `realzado/richardson_lucy` | requiere entradas tipo array sin origen en el DAG todavía: ['psf'] |
| `realzado/tikhonov` | requiere entradas tipo array sin origen en el DAG todavía: ['psf'] |
| `realzado/wiener` | requiere entradas tipo array sin origen en el DAG todavía: ['psf'] |
| `transformacion/integral_de_linea` | parámetros obligatorios: ['curvas'] |

## Módulos que no se pudieron importar

- `bioimagelab.metodos.analizador.exportacion.bioimagenes`: ImportError: cannot import name 'EsteticaGrafico' from 'bioimagelab.metodos.analizador.plots.Estetica' (/home/claude/refac/bioimagelab/metodos/analizador/plots/
- `bioimagelab.metodos.preprocesador.corrector.iluminacion.sombreado`: ModuleNotFoundError: No module named 'ajuste_superficie'
