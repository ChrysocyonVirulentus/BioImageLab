# Estilos de gráficos

Un **estilo** es un archivo JSON (`EstiloGrafico`) que describe cómo se ve una figura. Se define una vez y se usa en
matplotlib/seaborn, ggplot2 (R), gnuplot y una web interactiva. Sirve igual para los **gráficos dentro de un pipeline**,
para los **gráficos a posteriori** sobre tablas ya guardadas y para los **paneles de control de calidad**.

## Presets
| nombre | look |
|---|---|
| `matrix` | negro, verde neón (con amarillo-verde y verde-agua para distinguir series), tipografía monoespaciada, degradé negro→verde para imágenes |
| `luxury_minimal_neon` | negro, neones fríos (cian, violeta, rosa), tipografía serif elegante, ejes mínimos (solo izquierdo e inferior) |
| `otonal` | papel sepia, marrones y verdes mate análogos, serif |
| `iwanttopublish` | blanco sobrio, paleta Okabe-Ito (apta para daltonismo), Arial/Helvetica, 300 dpi, ejes mínimos |
| `base`, `oscuro` | estilo base claro y el antiguo `estetica_oscuro` |

Las fuentes tienen alternativas: si la primera no está instalada se usa la siguiente (sin warnings).
`bioimagen estilos` lista los presets y los estilos propios.

## Pedir un estilo
```bash
# en el CLI (flags)
bioimagen graficar salida/p/img/cuantificacion_area.tsv --tipo histograma_intensidad --param columna=area \
    --estilo luxury_minimal_neon --fuente "Georgia" --tamano-titulo 18 --tamano-subtitulo 12 --tamano-ejes 11 \
    --paleta "#00D4FF,#A855F7,#FF3DAF" --formato png,svg,jpg --dpi 300 --salida figuras/
bioimagen ejecutar p.yaml --imagen x.ids --qc --estilo matrix --formato-figura png,svg --dpi 200

bioimagen ejecutar "ejemplos/pipeline_basico.yaml" --imagen "ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids" --qc --estilo iwanttopublish --formato-figura png,svg --dpi 200
```
```yaml
# en el YAML del pipeline
estilo: {base: matrix, tamano_titulo: 16}       # preset + overrides; o `estilo: otonal`, o una ruta a un .json
figuras: {formatos: [png, svg], dpi: 300}
```
Un gráfico puede además llevar su propio estilo: `params: {estilo: luxury_minimal_neon}`.
Flags/overrides disponibles: `fuente`, `tamano_titulo`, `tamano_subtitulo`, `tamano_ejes`, `tamano_ticks`, `tamano_leyenda`,
`paleta`, `fondo`, `texto`, `cmap`, `dpi`, `figsize`, `grosor_linea`, `rejilla`, y cualquier `seccion.campo`
(`--set fuentes.peso_titulo=normal`). Un override desconocido es un error con la lista de válidos.

## Guardar el estilo propio y compartirlo
```bash
bioimagen estilos guardar matrix --como mi_matrix --fuente "DejaVu Sans Mono" --tamano-titulo 20
#   → ~/.bioimagen/estilos/mi_matrix.json   (carpeta configurable con BIOIMAGEN_ESTILOS)
bioimagen graficar ... --estilo mi_matrix          # o --estilo ruta/a/estilo.json
```
Esquema (resumen): `colores{fondo,fondo_ejes,texto,ejes,rejilla}` · `paleta{primario…quinario,categorico[],continuo,divergente,secuencial}`
· `fuentes{familia,alternativas[],tamano_*,peso_*}` · `layout{figsize_*,dpi,padding}` · `linea{…}` · `ejes{rejilla,spines_superior_derecho,…}`
· `imagen{cmap,mascara_alpha,…}`. Un JSON parcial es válido (lo que falta toma el valor por defecto).
Los colormaps aceptan degradés propios: `"gradient:#000000,#00FF41"`.

## Usarlo en otras herramientas
```bash
bioimagen estilos exportar matrix --a ggplot   --salida matrix.R    # ggplot2: tema_bioimagen() + scale_colour_bioimagen()
bioimagen estilos exportar matrix --a gnuplot  --salida matrix.gp   # load 'matrix.gp'  (--terminal pngcairo|svg|pdfcairo)
bioimagen estilos exportar matrix --a seaborn  --salida matrix.py   # sns.set_theme(...) con la misma paleta
bioimagen estilos exportar matrix --a matplotlib --salida matrix.mplstyle
bioimagen estilos exportar matrix --a css      --salida matrix.css  # variables --bil-* para la web
bioimagen estilos exportar matrix --a web      --salida matrix.json # temas Plotly / ECharts / Chart.js + CSS
```
Verificado: los exportadores a gnuplot y ggplot2 se probaron renderizando figuras reales (gnuplot 6.0, R con ggplot2 3.4.4).
Los temas web (CSS/JSON para Plotly, ECharts, Chart.js) son texto/JSON generado y se probaron solo estructuralmente.

## Agregar un preset
Copiá un JSON de `bioimagelab/estetica/presets/`, cambiá `nombre`/`descripcion` y los valores. Aparece solo en `bioimagen estilos`.
