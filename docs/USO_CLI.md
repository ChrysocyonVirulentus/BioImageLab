# Uso por línea de comandos (`bioimagen`)

El CLI es un cliente **fino** de `servicio/Servicio_Pipeline.py`: traduce argumentos en llamadas al servicio y resultados
en texto. No tiene lógica propia (la web consume el mismo servicio). Entrada: `bioimagelab.cli.Aplicacion_Cli:main`
(registrado como script `bioimagen` en `pyproject.toml`).

```
bioimagen <comando> [opciones]
comandos: metodos · ayuda · autocompletar · validar · ejecutar · graficar · estilos · construir
```
Códigos de salida de `ejecutar`: `0` todo OK · `1` alguna imagen con errores · `2` uso incorrecto o pipeline ilegible.

## Explorar el catálogo
```bash
bioimagen metodos                       # todo el catálogo
bioimagen metodos fft                   # solo lo que empieza con "fft" (trie de prefijos)
bioimagen metodos --dominio filtracion  # un dominio
bioimagen ayuda segmentacion/otsu       # qué hace, puertos (entradas/salida) y parámetros
bioimagen ayuda otsu                    # sin dominio, si el nombre es único
bioimagen autocompletar wav             # sugerencias por prefijo (para integrar con el shell)
```

## Validar sin ejecutar
```bash
bioimagen validar ejemplos/pipeline_basico.yaml
```
Comprueba: grafo acíclico, métodos existentes y ejecutables, `params` válidos, cada puerto con origen y **tipo compatible**.
Muestra errores y avisos con el nodo y el contrato roto. Un método mal escrito o un parámetro inexistente sugiere
"¿quisiste decir…?".

## Ejecutar
```bash
bioimagen ejecutar PIPELINE.yaml (--imagen IMG | --lista LISTA.txt) [opciones]
```
| Opción | Efecto |
|---|---|
| `--imagen RUTA` | una imagen (también vale `ruta_imagen:` dentro del YAML). Para ICS, el `.ics` o el `.ids` (el par se encuentra solo) |
| `--lista ARCHIVO` | varias imágenes: un nombre por línea (relativo al archivo de la lista, o absoluto) |
| `--dir-imagenes DIR` | carpeta base para resolver las rutas relativas de `--lista` |
| `--modo estricto\|suave` | pisa el `modo:` del YAML. (`tiempo_real` se usa con `construir`) |
| `--salida DIR` | carpeta de salida (por defecto `salida/`) |
| `--formato tsv\|csv` | formato de las **tablas** (por defecto `tsv`) |
| `--formato-figura png,svg,jpg,pdf` | formatos de las figuras, separados por coma |
| `--dpi N` | resolución de las figuras (por defecto la del estilo) |
| `--qc` | genera el control de calidad visual de cada paso |
| `--qc-canal C` · `--qc-t T` · `--qc-z Z` | canal (índice o nombre), instante y plano mostrados en el QC |
| `--estilo X` + flags de estilo | ver [`ESTILOS.md`](ESTILOS.md) |

Ejemplos:
```bash
bioimagen ejecutar ejemplos/pipeline_basico.yaml --imagen "ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids" --modo estricto
bioimagen ejecutar ejemplos/pipeline_multiescala.yaml --imagen "ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids" --modo estricto
bioimagen ejecutar ejemplos/pipeline_basico.yaml --lista ejemplos/lista_imagenes.txt --modo suave
bioimagen ejecutar ejemplos/pipeline_basico.yaml --imagen X.ids --qc --estilo iwanttopublish --formato-figura png,svg --dpi 200
```
Por cada imagen imprime `[OK ]`/`[ERR]`, la ruta del `log.txt`, los primeros errores y las figuras/QC generados.
La carpeta de resultados está descripta en [`FUNCIONAMIENTO.md`](FUNCIONAMIENTO.md#salidas-de-una-ejecución).

**Estricto vs. suave.** En estricto, si el pipeline no valida **no se ejecuta nada** y el log explica por qué. En suave
se ejecuta todo lo posible: los nodos con error (o que dependen de uno) quedan como `Err`, las ramas independientes
siguen y todo se informa.

## Modo tiempo real: `construir`
```bash
bioimagen construir --imagen X.ids [--guardar mi_pipeline.yaml] [--nombre sesion]
```
Abre un REPL con autocompletado por **Tab**. No se conoce la estructura final: cada comando agrega un paso, recompila,
valida y ejecuta **solo lo nuevo**. Si un paso falla, se descarta y se informa: el YAML de la sesión contiene únicamente
pasos que ya corrieron bien.

| Comando | Hace |
|---|---|
| `<dominio/metodo> [clave=valor …]` | agrega y ejecuta un paso (p. ej. `filtracion/gaussiano sigma=2`) |
| `ver` | estado actual del pipeline |
| `deshacer` | quita el último paso |
| `ayuda <metodo>` | ficha del método |
| `yaml` | muestra el YAML construido hasta ahora |
| `guardar [ruta]` | escribe el YAML (reutilizable con `ejecutar`, en estricto/suave y en batch) |
| `salir` (`exit`, `q`) | termina |

## Gráficos a posteriori
```bash
bioimagen graficar TABLA.tsv [TABLA2.tsv …] --tipo histograma_intensidad \
    [--param columna=area] [--titulo "…"] [--formato png,svg] [--dpi 300] [--salida DIR] [--estilo matrix]
```
Lee tablas **ya persistidas** y llama a la misma función de `graficos` que usaría el DAG: se pueden pedir gráficos de varios
pipelines ya ejecutados sin recalcular nada. `--param` es repetible. Sin `--salida`, la figura queda junto a la tabla.

## Estilos
```bash
bioimagen estilos listar | mostrar NOMBRE
bioimagen estilos guardar PRESET --como MI_ESTILO [flags]       # → ~/.bioimagen/estilos/MI_ESTILO.json
bioimagen estilos exportar NOMBRE --a matplotlib|seaborn|ggplot|gnuplot|css|web --salida ARCHIVO
```
Detalle de presets, flags (`--fuente`, `--tamano-titulo`, `--paleta`, `--set seccion.campo=valor`…) y exportadores en
[`ESTILOS.md`](ESTILOS.md). La carpeta de estilos propios se cambia con la variable `BIOIMAGEN_ESTILOS`.
