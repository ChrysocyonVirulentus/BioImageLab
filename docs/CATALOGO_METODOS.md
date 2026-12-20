# Catálogo de métodos

> Generado automáticamente desde el registro (`cargar_metodos()`): **196 métodos** en 10 dominios. Para la ficha completa de uno: `bioimagen ayuda <dominio>/<metodo>` o `GET /metodos/<dominio>/<metodo>` en la API web.
> Un método marcado ⛔ está en el catálogo pero todavía no puede correr dentro de un pipeline (el validador explica el motivo).

Convención de columnas: **Entradas** = puertos de flujo de datos (tipo); **Sale** = tipo de dato que produce; **Parámetros** = los que se escriben bajo `params:` en el YAML (`*` = obligatorio; con valor provisorio ⚠ si el motor puede suplirlo).

## Índice

- [`normalizacion`](#normalizacion) — 8 métodos
- [`correccion`](#correccion) — 15 métodos
- [`filtracion`](#filtracion) — 17 métodos
- [`realzado`](#realzado) — 37 métodos
- [`multiescala`](#multiescala) — 4 métodos
- [`segmentacion`](#segmentacion) — 23 métodos
- [`transformacion`](#transformacion) — 19 métodos
- [`cuantificacion`](#cuantificacion) — 41 métodos
- [`modelado`](#modelado) — 14 métodos
- [`graficos`](#graficos) — 18 métodos

## normalizacion

Cambia la escala o el tipo de dato (zscore, to_uint8…).

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| `max_norm` | img:imagen | imagen | — | (sin documentación) |
| `min_max_norm` | img:imagen | imagen | — | (sin documentación) |
| `percentil_norm` | img:imagen | imagen | p_bajo, p_alto | (sin documentación) |
| `to_float32` | img:imagen | imagen | — | Convierte cualquier imagen a float32 (0.0-1.0 si era uint8/16). |
| `to_float64` | img:imagen | imagen | — | Convierte cualquier imagen a float64 (0.0-1.0 si era uint8/16). |
| `to_uint16` | img:imagen | imagen | — | Convierte cualquier imagen a uint16 (0-65535). |
| `to_uint8` | img:imagen | imagen | — | Convierte cualquier imagen a uint8 (0-255). |
| `zscore_norm` | img:imagen | imagen | — | (sin documentación) |

## correccion

Repara defectos de adquisición: iluminación, píxeles anómalos, rayado, deformaciones.

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| `afin` | img:imagen | imagen | eje, referencia, movimiento, iteraciones, tolerancia, suavizado | Registro AFÍN: estima una transformación x′ = A·x + t (rotación, escala, cizalla y traslación, 6 parámetros) |
| `b_splines` | img:imagen | imagen | eje, referencia, malla, niveles, iteraciones, paso, suavizado, interpolacion | Registro no rígido por B-SPLINES (free-form deformation): el desplazamiento de cada punto sale de interpolar, |
| `correccion_fondo_estimada` | img:imagen | imagen | radio | (sin documentación) |
| `dead_pixels` | img:imagen | imagen | tamano_ventana, umbral_sigma, modo, persistencia, delta_minimo, max_fraccion, mapa_defectos, valor_muerto | Corrección de píxeles MUERTOS: píxeles del sensor que no responden (leen 0 o un valor fijo bajo) aunque |
| `demons` | img:imagen | imagen | eje, referencia, niveles, iteraciones, sigma, suavizado, interpolacion | Registro no rígido por el algoritmo de los DEMONIOS de Thirion, multirresolución, con regularización fluida. |
| `elastica` | img:imagen | imagen | eje, referencia, niveles, iteraciones, sigma, suavizado, interpolacion | Registro no rígido ELÁSTICO: estima un campo de desplazamiento denso con la fuerza de los demonios y suaviz… |
| `flat_field_estimado` | img:imagen | imagen | sigma, mascara | (sin documentación) |
| `hot_pixels` | img:imagen | imagen | tamano_ventana, umbral_sigma, modo, persistencia, delta_minimo, max_fraccion, mapa_defectos | Corrección de píxeles CALIENTES: píxeles del sensor con intensidad anormalmente alta, típicos de exposiciones |
| `rigida` | img:imagen | imagen | eje, referencia, rotacion, rotacion_maxima, upsample, suavizado | Registro RÍGIDO: alinea cada cuadro con la referencia corrigiendo solo un desplazamiento (y opcionalmente una |
| `rollingBall` | img:imagen | imagen | radio | (sin documentación) |
| `sombreado_lowpass` | img:imagen | imagen | sigma | Corrección usando filtro pasa-bajos para estimar iluminación de fondo. |
| `sombreado_mediana_stack` | img:imagen | imagen | eje | Corrección usando la mediana del PROPIO volumen [T,Z,Y,X] como estimación del sombreado. |
| `sombreado_plano` | img:imagen | imagen | robusto, iteraciones, umbral_sigma, unilateral, piso_relativo | Corrección de sombreado ajustando un PLANO (gradiente lineal de iluminación). |
| `sombreado_polinomial` | img:imagen | imagen | grado, robusto, iteraciones, umbral_sigma, unilateral, piso_relativo | Corrección de sombreado ajustando una superficie POLINOMIAL a la propia imagen. |
| `striping` | img:imagen | imagen | direccion, sigma, metodo, percentil | Elimina rayas horizontales o verticales. |

## filtracion

Reduce ruido o fondo (locales, espectrales, no locales, sobre coeficientes multiescala).

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| `aislar_escalas` | ms:multiescala | multiescala | escalas, conservar_aproximacion | Conserva solo las escalas indicadas y anula el resto: un filtro PASA-BANDA en escala. |
| `bilateral` | img:imagen | imagen | diam, sigma_color, sigma_espacio | Filtro bilateral para suavizado preservando bordes. |
| `bm3d` | img:imagen | imagen | sigma_psd, stage_arg | Block-Matching 3D (BM3D) para denoising estado del arte. |
| `caja_blur` | img:imagen | imagen | mascara | Filtro de caja (promedio uniforme) para suavizado rápido. |
| `denoising_multiescala` | ms:multiescala | multiescala | umbral, modo_umbral, escalas, bandas, factor | Denoising selectivo: umbraliza los coeficientes de detalle de las escalas y bandas elegidas. |
| `diferencia_gaussiana` | img:imagen | imagen | sigma1, sigma2, k | Filtro de Diferencia de Gaussianas (DoG) para detección de blobs. |
| `diferencia_laplaciana` | img:imagen | imagen | sigma1, sigma2, ksize | Filtro de Diferencia de Laplacianas (DoL) para detección multiescala. |
| `difusion_anisotropica` | img:imagen | imagen | n_iter, kappa, gamma, opcion | Filtro de difusión anisotrópica para suavizado adaptativo. |
| `fft_bandstop` | img:imagen | imagen | r_centro, ancho | Filtro rechaza-banda (band-stop/notch) en el dominio de frecuencias. |
| `fft_pasaalto` | img:imagen | imagen | radio | Filtro pasaalto (high-pass) gaussiano en el dominio de frecuencias. |
| `fft_pasabajo` | img:imagen | imagen | radio | Filtro pasabajo (low-pass) gaussiano en el dominio de frecuencias. |
| `fft_pasabanda` | img:imagen | imagen | r_bajo, r_alto | Filtro pasabanda (band-pass) en el dominio de frecuencias. |
| `filtrado_notch` | img:imagen | imagen | puntos_ruido*⚠, radio | Filtro notch para eliminación de múltiples frecuencias específicas. |
| `gaussiano` | img:imagen | imagen | sigma*⚠, mascara | Filtro gaussiano para suavizado espacial general. |
| `mediana` | img:imagen | imagen | mascara | Filtro de mediana para eliminación de ruido impulsivo. |
| `non_local_means` | img:imagen | imagen | h, template_window_size, search_window_size | Filtro Non-Local Means (NLM) para denoising preservando texturas. |
| `non_local_means_multiescala` | img:imagen | imagen | escalas, h_base, template_window_size, search_window_size | Variante multiescala de Non-Local Means para mejor manejo de ruido. |

## realzado

Explicita bordes y detalle: contraste, convolución, deconvolución, morfología, gradientes, estructuras tubulares.

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| `afilacion_gradiente` | img:imagen | imagen | alpha, operador, direccion | Afilación basada en la magnitud del gradiente (Sobel/Scharr). |
| `afilacion_laplaciana` | img:imagen | imagen | alpha, kernel_tipo | Afilación basada en el operador Laplaciano. |
| `afilacion_wavelet` | img:imagen | imagen | wavelet, niveles, alphas, umbral_denoising | Afilación multiescala usando transformada wavelet. |
| `apertura` | img:imagen | imagen | tamanio, forma, iteraciones | Operador de apertura morfológica (erosión seguida de dilatación). |
| `blind_deconvolucion` | img:imagen | imagen | psf_size, iteraciones, iteraciones_rl, simetria, suavidad_psf, psf_inicial | Deconvolución ciega para cuando la PSF es desconocida. |
| `bottom_hat` | img:imagen | imagen | tamanio, forma | Operador Bottom-Hat (Black Top-Hat) para extracción de objetos oscuros pequeños. |
| `canny` | img:imagen | imagen | umbral_bajo, umbral_alto, sigma, aperture_size | Detector de bordes de Canny - algoritmo óptimo. |
| `cierre` | img:imagen | imagen | tamanio, forma, iteraciones | Operador de cierre morfológico (dilatación seguida de erosión). |
| `clahe` | img:imagen | imagen | clip_limit, tile_grid_size | Contrast Limited Adaptive Histogram Equalization. |
| `convolucion_frecuencia` | img:imagen | imagen | kernel*⚠, modo, padding_fft | Implementación de convolución mediante Transformada Rápida de Fourier. |
| `correccion_bordes` | img:imagen | imagen | kernel*⚠, modo_borde, valor_constante | Convolución con extrapolación avanzada de bordes. |
| `ecualizacion_histograma` | img:imagen | imagen | — | Ecualización de histograma global para distribución uniforme de intensidades. |
| `filtro_high_boost` | img:imagen | imagen | A, B, sigma | Filtro High-Boost para realce controlado de alta frecuencia. |
| `frangi` | img:imagen | imagen | sigmas, alpha, beta, gamma, black_ridges | Filtro de Frangi para vesselness basado en razón de eigenvalores Hessianos. |
| `gamma` | img:imagen | imagen | gamma | Corrección Gamma para ajuste no lineal de brillo y contraste. |
| `gradiente_morfologico` | img:imagen | imagen | tamanio, forma, tipo | Operador de gradiente morfológico para detección de bordes. |
| `hessiano` | img:imagen | imagen | sigma, umbral_ratio, detectar_oscuros | Análisis de la matriz Hessiana para detección de tubos. |
| `kernel_personalizado` | img:imagen | imagen | kernel*⚠, normalizar, modo, padding | Convolución con kernel arbitrario definido por el usuario. |
| `kernel_separable` | img:imagen | imagen | kernel_x*⚠, kernel_y, normalizar | Optimización de convolución para kernels separables. |
| `laplaciano` | img:imagen | imagen | kernel_tipo, detectar_cruces, suavizado_sigma | Operador Laplaciano para detección de bordes por segunda derivada. |
| `laplaciano_cero` | img:imagen | tabla | sigmas, umbral_contraste | Detector de bordes por cruces por cero del Laplaciano con subpixel. |
| `logaritmico` | img:imagen | imagen | c | Transformación logarítmica para compresión de rango dinámico. |
| `mascara_enfoque` | img:imagen | imagen | sigma, amount, threshold | Unsharp Masking (Máscara de Enfoque) clásico. |
| `prewitt` | img:imagen | imagen | normalizar | Operador Prewitt - alternativa simple al Sobel. |
| `psf_simulacion` | img:imagen | imagen | tipo, na, lambda_nm, n_medio, resolucion_pixel_nm, tamanio_psf | Simulación de Funciones de Dispersión de Punto (PSF) teóricas. |
| `realce_multiescala` | ms:multiescala | multiescala | ganancia, escalas, bandas, ganancia_aproximacion | Realce de bordes y detalle: C'(escala, banda) = ganancia · C(escala, banda). |
| `reconstruccion_morfologica` | marcador:imagen, mascara:mascara | imagen | conectividad, tipo | Reconstrucción morfológica por dilatación geodésica. |
| `retinex` | img:imagen | imagen | sigma, multi_escala, sigmas | Algoritmo Retinex para corrección de iluminación desigual. |
| ⛔ `richardson_lucy` | img:imagen | imagen | iteraciones, clip, filtro_tv, psf* | Deconvolución de Richardson-Lucy (máxima verosimilitud Poisson). |
| `roberts` | img:imagen | imagen | normalizar | Operador de Roberts - detector cruzado de 2x2. |
| `sato` | img:imagen | imagen | sigmas, alpha, beta, black_ridges | Filtro de Sato (mejora del Frangi) para vesselness. |
| `scharr` | img:imagen | imagen | calcular_direccion, normalizar | Operador Scharr - mejora isotrópica del Sobel. |
| `sobel` | img:imagen | imagen | ksize, calcular_direccion, normalizar | Operador Sobel para cálculo de gradientes con suavizado integrado. |
| `tensor_estructural` | img:imagen | imagen | sigma_derivada, rho_integracion, umbral_coherencia, umbral_energia, modo | Tensor de estructura (Structure Tensor) para análisis de coherencia local. |
| ⛔ `tikhonov` | img:imagen | imagen | lambda_reg, orden, psf* | Deconvolución regularizada de Tikhonov (norma L2). |
| `top_hat` | img:imagen | imagen | tamanio, forma | Operador Top-Hat (White Top-Hat) para extracción de objetos brillantes pequeños. |
| ⛔ `wiener` | img:imagen | imagen | K, balance, psf* | Filtro de Wiener para deconvolución en dominio de frecuencia. |

## multiescala

Descomposiciones (wavelet, pirámide laplaciana, espacio-escala) y reconstrucción.

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| `espacio_escala` | img:imagen | multiescala | niveles, sigma_inicial, factor | Espacio-escala gaussiano: la imagen se suaviza con sigmas crecientes σ_i = sigma_inicial · factor^(i-1) y cada |
| `piramide_laplaciana` | img:imagen | multiescala | niveles | Pirámide laplaciana: cada escala es la diferencia entre un nivel de la pirámide gaussiana y el siguiente |
| `reconstruir` | ms:multiescala | imagen | — | Reconstruye la imagen desde una descomposición multiescala (de cualquier familia) y la devuelve al pipeline. |
| `wavelet` | img:imagen | multiescala | wavelet, niveles, modo | Transformada wavelet 2D multinivel (DWT). Cada escala tiene tres bandas de detalle: |

## segmentacion

Separa objetos: binarización, instancias, regiones, etiquetado.

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| `adaptativo` | img:imagen | mascara | tamaño_ventana, metodo, C | Umbralización adaptativa con umbral local variable. |
| `corte_grafico` | img:imagen, semillas:mascara | mascara | lambda_suavidad, sigma_color, n_iter, algoritmo, n_regiones | Segmentación por corte mínimo en grafo (Graph Cut). |
| `distancia_watershed` | mascara:mascara | mascara | min_distance, sigma_suavizado, umbral_distancia_relativo, compactness | Watershed sobre transformada de distancia para objetos redondos/convexos. |
| `global` | img:imagen | mascara | umbral, invertir | Umbralización global con valor fijo manual. |
| `isodata` | img:imagen | mascara | max_iter, tol | Método Isodata (Ridler-Calvard) iterativo. |
| `marcador_controlado` | img:imagen, mascara:mascara, marcadores:mascara | mascara | area_minima_marcador, area_minima_segmento, usar_fallback, metodo_fallback | Watershed con control estricto de marcadores para casos difíciles. |
| `mean` | img:imagen | mascara | — | Umbralización usando la media de intensidades. |
| `mean_shift_segmentacion` | img:imagen | mascara | bandwidth_color, bandwidth_space, min_region_size, bin_seeding | Segmentación por modo de densidad (Mean Shift clustering). |
| `minimum` | img:imagen | mascara | suavizado | Método Minimum para histogramas bimodales. |
| `otsu` | img:imagen | mascara | — | Método de Otsu para umbralización automática óptima. |
| `percentil` | img:imagen | mascara | percentil | Umbralización basada en percentil del histograma. |
| `random_walk` | img:imagen, semillas:mascara | mascara | beta, modo, tol, multichannel | Segmentación por caminos aleatorios (Random Walker). |
| `region_growing` | img:imagen, semillas:mascara | mascara | criterio, umbral, conectividad, min_area, max_iter | Crecimiento de regiones desde semillas según criterio de homogeneidad. |
| `segmentacion_espectral` | img:imagen | mascara | n_regiones, sigma, modo, n_vecinos | Segmentación espectral basada en eigenvalores de matriz de similitud. |
| `split_distancial` | mascara:mascara | mascara | metodo, min_distance, sigma_suavizado, umbral_area | División de objetos tocantes por análisis de máximos de distancia. |
| `split_watershed` | mascara:mascara | mascara | niveles, factor_marcadores, criterio_division, umbral_division | División jerárquica por watershed para objetos anidados o múltiples escalas. |
| `superpixel_felzenszwalb` | img:imagen | mascara | scale, sigma, min_size | Superpíxeles por partición de grafos (Felzenszwalb-Huttenlocher). |
| `superpixel_slic` | img:imagen | mascara | n_superpixels, compactness, sigma, max_iter, enforce_connectivity | Segmentación en superpíxeles compactos y homogéneos (SLIC). |
| `triangle` | img:imagen | mascara | — | Método Triangle para histogramas unimodales con cola larga. |
| `watershed` | img:imagen, mascara:mascara | mascara | usar_gradiente, sigma_gradiente, compactness | Segmentación Watershed clásica basada en topografía de intensidad. |
| `watershed_hibrido` | img:imagen, mascara:mascara | mascara | alpha, sigma_gradiente, sigma_distancia, min_distance, compactness | Watershed híbrido combinando gradiente de intensidad y distancia geométrica. |
| `watershed_marcado` | img:imagen, mascara:mascara, marcadores_manual:mascara | mascara | metodo_marcador, min_distance, umbral_relativo, usar_distancia, sigma_distancia | Watershed con marcadores controlados para evitar sobre-segmentación. |
| `watershed_regiones` | img:imagen | mascara | sigma_gradiente, marcadores, compactness | Watershed como segmentacionr regional sin máscara binaria previa. |

## transformacion

Cambios estructurales: geométricos, espectrales, integrales/proyectivos, multiescala.

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| `compresion_multiescala` | ms:multiescala | multiescala | conservar | Compresión con pérdida: conserva solo la fracción `conservar` de los coeficientes de detalle de mayor magnitud |
| ⛔ `deformar` | img:imagen | imagen | modo, interpolacion, campo_x, campo_y, puntos_origen, puntos_destino | Warping no rígido (deformación espacial libre). |
| `distancia_geodesica` | img:imagen, semillas:mascara, mascara:mascara | imagen | modo, peso | Transformada de distancia geodésica (a lo largo de superficie). |
| `eje_medial` | img:imagen | imagen | return_distance, suavizar, sigma | Eje Medial (Medial Axis Transform) con radio local. |
| `esqueletizacion` | img:imagen | imagen | metodo, remover_espuelas, longitud_espuela | Reducción topológica a esqueleto de líneas de 1 píxel. |
| `fourier` | img:imagen | imagen | shift, norm | Transformada de Fourier 2D para análisis espectral global. |
| `fusion_multiescala` | ms:multiescala, ms_b:multiescala | multiescala | regla_detalles, regla_aproximacion | Fusión de dos imágenes en el dominio multiescala: se combinan coeficiente a coeficiente y luego se reconstr… |
| `gabor` | img:imagen | imagen | frecuencias, orientaciones, sigma, gamma, salida | Transformada de Gabor para análisis de textura direccional. |
| `hough` | img:imagen | imagen | forma, rango_radios | Transformada de Hough para detección de formas paramétricas. |
| `integral_de_linea` | img:imagen | tabla | interpolacion, curvas*⚠, ancho | Integración de intensidad a lo largo de líneas curvas o rectas. |
| `radon` | img:imagen | imagen | theta, circle | Transformada de Radon (proyecciones a lo largo de líneas). |
| `redimensionar` | img:imagen | imagen | interpolacion, anti_aliasing, preserve_range, factor, tamanio | Cambio de escala espacial con interpolación controlada. |
| `remuestreo` | img:imagen | imagen | orden, modo, factor*, direccion | Cambio de muestreo espacial con control de aliasing y preservación. |
| `rotacion` | img:imagen | imagen | interpolacion, modo_borde, valor_constante, angulo*, centro, escalar, recortar | Rotación con preservación de información y tamaño controlado. |
| `transformacion_afin` | img:imagen | imagen | matriz*⚠, mapa_inverso, interpolacion, modo_borde | Transformación afín 2D dada por una matriz 2x3: [[a, b, tx], [c, d, ty]]. |
| `transformacion_distancia` | img:imagen, mascara:mascara | imagen | metrica, return_indices, invertir | Transformada de distancia euclidiana y funciones derivadas. |
| `transformada_abel` | img:imagen | imagen | direccion, center | Transformada de Abel para simetría cilíndrica (proyecciones axiales). |
| `transformada_hilbert` | img:imagen | imagen | eje | Transformada de Hilbert para análisis de fase y señales analíticas. |
| `traslacion` | img:imagen | imagen | dy, dx, interpolacion, modo_borde | Traslación (desplazamiento) de la imagen en píxeles, con subpíxel. |

## cuantificacion

Mide propiedades y produce TABLAS: intensidad, morfometría, topología, textura, estadísticos, deriva, multiescala.

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| `area` | img_segmentada:mascara | tabla | por_region | Área de regiones segmentadas en píxeles. |
| `asimetria_intensidad` | img_segmentada:mascara, img_procesada:imagen | tabla | — | Asimetría (skewness) de la distribución de intensidades en la máscara. |
| `branching` | img_segmentada:mascara | tabla | orden_metodo, min_longitud_rama, retornar_arbol | Análisis de ramificación y árbol de conectividad. |
| `caja_frontera` | img_segmentada:mascara | tabla | por_region | Bounding box (caja envolvente) de regiones. |
| `centroide` | img_segmentada:mascara | tabla | por_region | Centro geométrico (centro de masa) de regiones. |
| `circularidad` | img_segmentada:mascara | tabla | por_region, suavizar | Circularidad (o forma) de regiones. |
| `coeficiente_variacion` | img_segmentada:mascara, img_procesada:imagen | tabla | como_porcentaje, ddof | Coeficiente de variación (CV) de intensidades en la región segmentada. |
| `compactacion` | img_segmentada:mascara | tabla | por_region, normalizada | Compacidad: ratio entre perímetro y área. |
| `concavidad` | img_segmentada:mascara | tabla | por_region, modo | Concavidad: medida de profundidad de indentaciones. |
| `conectividad` | img_segmentada:mascara | tabla | conectividad | Métricas de conectividad de componentes y agujeros. |
| `contornos` | img_segmentada:mascara | tabla | metodo_contorno, suavizado, por_region, retornar_contornos | Detección y análisis de contornos de objetos. |
| `convexidad` | img_segmentada:mascara | tabla | por_region | Convexidad: ratio entre área y área del convex hull. |
| `correlaciones` | datos:tabla | tabla | metodo, umbral_significancia, corregir_multiple, variables | Análisis de correlaciones entre métricas e imágenes. |
| `curtosis_intensidad` | img_segmentada:mascara, img_procesada:imagen | tabla | exceso | Curtosis de la distribución de intensidades en la región segmentada. |
| `deriva` | img:imagen | tabla | eje, referencia, upsample, suavizado | Deriva (desplazamiento traslacional) de cada cuadro respecto de la referencia. |
| `desviacion_estandar` | img_segmentada:mascara, img_procesada:imagen | tabla | ddof | Desviación estándar de intensidades en la región segmentada. |
| `diametro_equivalente` | img_segmentada:mascara | tabla | por_region | Diámetro de círculo con igual área que la región. |
| `distancia_geodesica` | img_segmentada:mascara | tabla | conectividad, punto_fuente, punto_destino, retornar_mapa_completo | Distancias geodésicas dentro de objetos segmentados. |
| `distribuciones` | datos:tabla | tabla | distribuciones, test_normalidad, bins_histograma, columna | Análisis de distribuciones y ajuste de modelos probabilísticos. |
| `energia_laws` | img_segmentada:mascara, img_procesada:imagen | tabla | filtros, tamaño_ventana_energia, combinar_transpuestos, estadisticas | Energía de textura de Laws (Laws' Texture Energy Measures). |
| `estadisticos_descriptivos` | datos:tabla | tabla | estadisticos, percentiles, ignorar_nan, agrupar_por | Estadísticos descriptivos clásicos de población de objetos. |
| `estadisticos_multiescala` | ms:multiescala | tabla | tolerancia_cero | Estadísticos por escala y banda de la descomposición. |
| `excentricidad` | img_segmentada:mascara | tabla | por_region | Excentricidad de la elipse equivalente. |
| `filtros_gabor` | img_segmentada:mascara, img_procesada:imagen | tabla | frecuencias, orientaciones, sigma_x, sigma_y, n_std | Banco de filtros de Gabor 2D para análisis de textura orientada en frecuencia. |
| `forma_hu_moments` | img_segmentada:mascara | tabla | por_region, log_transform | Descriptor de forma compuesto (HU moments). |
| `glcm` | img_segmentada:mascara, img_procesada:imagen | tabla | distancias, angulos, num_niveles, simetrica, promediar_angulos, normalizar | Matriz de Co-ocurrencia de Niveles de Gris (Gray-Level Co-occurrence Matrix). |
| `glrlm` | img_segmentada:mascara, img_procesada:imagen | tabla | angulos, num_niveles, promediar_angulos | Matriz de Longitud de Corrida de Niveles de Gris (Gray-Level Run-Length Matrix). |
| `haralick` | img_segmentada:mascara, img_procesada:imagen | tabla | distancias, angulos, num_niveles, promediar_angulos, features | Las 13 características de textura de Haralick derivadas de la GLCM. |
| `intensidad_integrada` | img_segmentada:mascara, img_procesada:imagen | tabla | normalizar_por_area | Intensidad integrada (suma total) de la región segmentada. |
| `lbp` | img_segmentada:mascara, img_procesada:imagen | tabla | radio, num_puntos, metodo, normalizar_histograma | Patron Binario Local (Local Binary Pattern) dentro de la máscara. |
| `maximo_intensidad` | img_segmentada:mascara, img_procesada:imagen | tabla | advertir_saturacion | Valor máximo de intensidad dentro de la región segmentada. |
| `media_intensidad` | img_segmentada:mascara, img_procesada:imagen | tabla | — | Media aritmética de intensidades en la región segmentada. |
| `mediana_intensidad` | img_segmentada:mascara, img_procesada:imagen | tabla | — | Mediana de intensidades en la región segmentada. |
| `metricas_esqueleticas` | img_segmentada:mascara | tabla | conectividad, pruning, longitud_min_rama, retornar_esqueleto | Métricas del esqueleto/medial axis de objetos. |
| `minimo_intensidad` | img_segmentada:mascara, img_procesada:imagen | tabla | — | Valor mínimo de intensidad dentro de la región segmentada. |
| `orientacion` | img_segmentada:mascara | tabla | por_region, modo | Orientación principal de regiones (ángulo del eje mayor). |
| `percentil_intensidad` | img_segmentada:mascara, img_procesada:imagen | tabla | percentil | Percentil arbitrario de la distribución de intensidades en la máscara. |
| `perfil_lineal` | img_segmentada:mascara, img_procesada:imagen | tabla | punto_inicio, punto_fin, num_puntos, solo_en_mascara, orden_interpolacion | Perfil de intensidad a lo largo de una línea dentro de la máscara. |
| `perimetro` | img_segmentada:mascara | tabla | por_region, metodo | Perímetro de regiones segmentadas. |
| `relacion_senal_ruido` | img_segmentada:mascara, img_procesada:imagen | tabla | usar_media_fondo | Relación señal/ruido (SNR) entre objeto segmentado y fondo. |
| `textura_multiescala` | ms:multiescala | tabla | — | Firma de textura multiescala: una fila por corte con la energía MEDIA (energía / nº de coeficientes) de cada |

## modelado

Reducción de dimensionalidad, clustering y clasificación sobre tablas.

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| ⛔ `dbscan` | — | imagen | eps, min_samples, metric, calcular_eps_auto, k_vecinos, percentil_eps | Density-Based Spatial Clustering of Applications with Noise. |
| ⛔ `evaluador_clasificacion` | — | imagen | promedio | Métricas de evaluación para clasificación supervisada. |
| ⛔ `evaluador_clustering` | — | imagen | metrica_distancia | Métricas de evaluación interna y externa para clustering. |
| ⛔ `hdbscan` | — | imagen | min_cluster_size, min_samples, cluster_selection_method, allow_single_cluster, metric, gen_min_span_tree | Hierarchical DBSCAN: clustering jerárquico basado en densidad. |
| ⛔ `kmeans` | — | imagen | n_clusters, seleccionar_k_auto, selector_k, n_init, max_iter, semilla | K-Means clustering con selección automática de k. |
| ⛔ `logistic_regression` | — | imagen | C, penalty, solver, class_weight, max_iter, l1_ratio, multi_class | Regresión Logística para clasificación de fenotipos celulares. |
| ⛔ `manejador_desbalanceo` | — | imagen | estrategia | Estrategias para manejar clases desbalanceadas en microscopía. |
| ⛔ `pca` | — | imagen | n_componentes, n_componentes_varianza, svd_solver, semilla | Análisis de Componentes Principales via sklearn.decomposition.PCA. |
| ⛔ `random_forest` | — | imagen | n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features, class_weight, criterio, bootstrap, oob_score | Random Forest para clasificación de fenotipos celulares. |
| ⛔ `selector_k` | — | imagen | k_min, k_max, metodo, n_refs_gap | Métodos para determinar el número óptimo de clusters en K-Means. |
| ⛔ `svm` | — | imagen | C, kernel, gamma, class_weight, probability | Support Vector Machine para clasificación de fenotipos celulares. |
| ⛔ `tsne` | — | imagen | n_componentes, perplexidad, learning_rate, n_iter, n_iter_sin_progreso, metodo, semilla, preprocesar_pca | t-distributed Stochastic Neighbor Embedding (van der Maaten & Hinton 2008). |
| ⛔ `umap` | — | imagen | n_componentes, n_vecinos, min_dist, metrica, n_epocas, semilla, preprocesar_pca | Uniform Manifold Approximation and Projection (McInnes et al. 2018). |
| ⛔ `validador_cruzado` | — | imagen | n_splits, semilla, scoring | Validación cruzada estratificada y selección de hiperparámetros. |

## graficos

Figuras (histogramas, scatter, overlays, modelos) a partir de TABLAS o IMÁGENES; se aplican con el estilo elegido.

| Método | Entradas | Sale | Parámetros | Qué hace |
|---|---|---|---|---|
| `biplot_pca` | data:tabla | figura | componentes, hue, escala_flechas, mostrar_labels, tamano_punto | Biplot PCA: proyección de muestras + loadings de features. |
| `boxplot_canales` | data:tabla | figura | columnas, orient, mostrar_outliers | Boxplot comparativo entre canales/columnas. |
| `cluster_map` | data:tabla | figura | metrica, metodo, estandarizar, tamano_fig | Heatmap con clustering jerárquico (clustermap). |
| `comparacion_canales` | data:imagen | figura | t, z, canales, cmaps, titulo | Comparación lado a lado de todos los canales de un slice. |
| `curva_roc` | data:tabla | figura | columna_scores, columna_etiquetas, titulo | Curva ROC para clasificación binaria. |
| `heatmap_correlacion` | data:tabla | figura | metodo, annot, tamano_fig | Heatmap de matriz de correlación. |
| `histograma_intensidad` | data:tabla | figura | columna, bins, rango, kde, log_scale | Histograma de intensidades de una o más columnas numéricas. |
| `importancia_features` | data:tabla | figura | columna_feature, columna_importancia, top_n, horizontal | Barplot de importancia de features (ej: Random Forest). |
| `matriz_confusion` | data:tabla | figura | columna_pred, columna_real, normalizar, titulo | Matriz de confusión visual. |
| `mip_proyeccion` | data:imagen | figura | eje, canal, t, cmap, titulo | Maximum Intensity Projection sobre un eje. |
| `ortho_view` | data:imagen | figura | z_ref, t_ref, canal, punto_ref, cmap | Vista ortogonal (XY, XZ, YZ) de un punto de referencia. |
| ⛔ `overlay_mascara` | data:imagen | figura | mascara_datos, canal, t, z, alpha, color_mascara, titulo | Overlay de máscara sobre imagen base con colores por etiqueta. |
| `perfil_intensidad` | data:imagen | figura | punto_inicio, punto_fin, canal, t, z, n_puntos | Perfil de intensidad a lo largo de una línea. |
| `scatter_features` | data:tabla | figura | x, y, hue, size, alpha, tamano_punto | Scatter plot de dos features con posible color por categoría. |
| `separabilidad_clases` | data:tabla | figura | columna_clase, features, tipo, max_features | Visualización de separabilidad entre clases (pairplot reducido o distribuciones). |
| `stack_viewer` | data:imagen | figura | canal, t, ncols, z_range, cmap | Grid de slices Z para un timepoint y canal. |
| `umap_scatter` | data:tabla | figura | hue, tamano_punto, alpha, n_neighbors, min_dist | Scatter plot de embedding UMAP. |
| `violin_distribucion` | data:tabla | figura | columna_x, columna_y, split, inner | Violin plot para distribuciones. |
