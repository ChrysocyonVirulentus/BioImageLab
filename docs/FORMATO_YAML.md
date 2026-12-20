# Formato del pipeline (YAML)

El mismo `.yaml` sirve para el CLI y para la web. Se puede escribir a mano, **generar** desde el armador web, o
**construir** en modo tiempo real (`bioimagen construir`). Lo lee `especificacion/Yaml_Pipeline.py` (`leer_yaml`) y lo
vuelve a escribir `escribir_yaml` (cada ejecución guarda el suyo como `pipeline.yaml`).

## Estructura general
```yaml
nombre_pipeline: mi_pipeline        # nombre; define la carpeta de salida
modo: estricto                      # estricto | suave | tiempo_real   (aliases: strict, soft, real_time)
ruta_imagen: datos/img.ids          # opcional; si no, se pasa con --imagen (CLI) o se sube (web)
estilo: iwanttopublish              # opcional: preset | ruta .json | {base: preset, <overrides>}
figuras: {formatos: [png, svg], dpi: 200}   # opcional: formato y dpi de TODAS las figuras (gráficos y QC)
qc: {activar: true, canal: 3}       # opcional: control de calidad visual
etapas:                             # lista ordenada de bloques, split y merge
  - <etiqueta>: [ paso, paso, … ]
  - split: {…}
  - merge: {…}
```
- `modo_estricto: true|false` (formato anterior) se sigue leyendo.
- Las claves que el motor no interpreta se **preservan** al reescribir el YAML (no se pierde información).
- La **etiqueta** de un bloque (`preprocesamiento`, `filtracion`, `mi_etapa`…) es libre y legible; además es un
  *checkpoint* automático que apunta al último nodo del bloque.

## Paso
```yaml
- metodo: fft_pasabajo              # OBLIGATORIO: nombre en el catálogo
  dominio: filtracion               # opcional: solo si el nombre no es único en el catálogo
  canal: 3                          # índice, lista [0, 2], nombre "C3", o null = todos. Por defecto 0
  tipo_aplicacion: por_corte_espaciotemporal
  params: {radio: 5}                # parámetros del método (de __init__ y opciones de __call__)
  anchor: post_filtrado             # nombre de checkpoint para referenciar este punto
  nombre: mi_nodo                   # id del nodo (por defecto dominio_metodo, con sufijo si se repite)
  entradas: {img: post_norm}        # cableado EXPLÍCITO de puertos (uso avanzado, "bajo su riesgo")
```
Forma compacta equivalente: `- {metodo: fft_pasabajo, canal: 3, params: {radio: 5}}`.

**`tipo_aplicacion`** (cómo se recorre el volumen `[T,Z,Y,X]` de cada canal):

| Valor | Bloques |
|---|---|
| `global` | un solo bloque: todo el volumen |
| `por_corte_z` | un bloque `[T,Y,X]` por cada z |
| `por_timepoint` / `por_volumen_3d` | un bloque `[Z,Y,X]` por cada t |
| `por_corte_espaciotemporal` | un bloque `[Y,X]` por cada (t,z) — **por defecto** |

(`con_referencia`, del formato anterior, equivale a `por_corte_espaciotemporal`.) Un método puede declarar su propia
estrategia por defecto (p. ej. `global` para registro de cuadros o mediana de stack).

**Canales.** Las imágenes se manejan como `[T,Z,C,Y,X]`. Los canales tienen nombre (`C0`, `C1`, …) y `canal:` acepta nombre
o índice. Tras `to_uint8`/`to_uint16` sobre algunos canales, la imagen queda con **solo esos canales** (un array no mezcla
dtypes), por eso en `pipeline_basico.yaml` el canal 3 pasa a llamarse `C3` y es el único.

## Puertos y cableado automático
Cada método declara **puertos** de entrada con tipo (`img`→IMAGEN, `mascara`/`img_segmentada`→MASCARA, `datos`→TABLA,
`ms`→MULTIESCALA…). El `Constructor` mantiene, por rama, un *entorno* `{IMAGEN: nodo, MASCARA: nodo, TABLA: nodo}` con el productor más reciente de
cada tipo y conecta cada puerto con el de su tipo. Un método que produce MASCARA **no** reemplaza a la IMAGEN principal (sigue
disponible para otro consumidor). Por eso:
- **split** = un nodo con ≥ 2 consumidores; **merge** = un nodo con ≥ 2 puertos alimentados (p. ej. un cuantificador toma la
  máscara del segmentador y la imagen del filtro). No hace falta pedirlos.
- Para cablear a mano: `entradas: {puerto: anchor_o_nodo}`.

## Split y merge explícitos (opcionales)
```yaml
- split:
    nombre: rama_segmentacion       # nombre de la rama
    desde: post_norm                # checkpoint de donde parte (no avanza la rama principal)
    etapas:                         # misma sintaxis que `etapas` (bloques, y hasta otros split/merge)
      - preprocesamiento: [{metodo: to_uint8, canal: 3, tipo_aplicacion: global}]
      - segmentacion:     [{metodo: otsu, canal: C3}]
- merge: {nombre: fusion, estrategia: imagen_mascara, imagen: post_filtrado, mascara: rama_segmentacion}
```

## Gráficos dentro del DAG
```yaml
- graficos:
    - metodo: histograma_intensidad
      params: {columna: media_intensidad, bins: 16}
      entradas: {data: cuantificacion_media_intensidad}   # sin esto, toma la última TABLA
```
Cada figura se guarda con el estilo, formato y dpi elegidos. Un gráfico puede llevar su propio estilo: `params: {estilo: matrix}`.

## Multiescala
La descomposición produce un `ResultadoMultiescala` (no una imagen); otros pasos lo filtran, realzan o miden, y `reconstruir`
devuelve la imagen al pipeline. Escala 1 = la más fina. Para fusionar dos descomposiciones se indica la segunda con
`entradas:` (ver [`MULTIESCALA.md`](MULTIESCALA.md) y `ejemplos/pipeline_multiescala.yaml`).

## Control de calidad (`qc:`)
`true`, o un diccionario con las claves: `activar` (bool), `canal` (índice o nombre; por defecto el del primer paso),
`t`, `z` (instante y plano mostrados), `pasos_por_figura` (por defecto 5), `umbral_cambio` (por defecto `1e-6`).
Una clave desconocida es un error con la lista de las válidas. Produce `qc_pasos_N.<formato>` y `qc_pasos.tsv`
(`valores_modificados`, `cambio_estructural` por paso).

## Qué detecta el validador *antes* de ejecutar
- Grafo con ciclos; método inexistente (con sugerencia "¿quisiste decir…?") o no ejecutable (con el motivo).
- Parámetro mal escrito o parámetro obligatorio ausente (salvo que tenga valor provisorio: corre y avisa en el log).
- Puerto sin origen o con tipo incompatible (un cuantificador exige MASCARA, no IMAGEN).
- Avisos: ramas sin salida útil, estrategia inválida, descomposición multiescala que nadie reconstruye ni mide.

## Ejemplos incluidos (`ejemplos/`)
| Archivo | Qué muestra |
|---|---|
| `pipeline_basico.yaml` | normalización → filtro FFT → split (Otsu) → merge → cuantificación (intensidad y área) |
| `pipeline_correccion.yaml` | corrección de iluminación (sombreado polinomial) antes de segmentar, con QC y estilo |
| `pipeline_multiescala.yaml` | wavelet → estadísticos → denoising → realce → reconstruir → segmentar |
| `pipeline_qc_graficos.yaml` | QC visual y un gráfico dentro del DAG, estilo `matrix` |
