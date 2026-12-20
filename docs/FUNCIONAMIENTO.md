# Cómo funciona BioImageLab

Esta página sigue el recorrido completo de un pipeline, de la imagen a las tablas, y explica cada concepto en el orden en
que aparece. La estructura por capas y las decisiones de diseño están en [`ARQUITECTURA.md`](ARQUITECTURA.md); el inventario de
clases y funciones, en [`REFERENCIA_MODULOS.md`](REFERENCIA_MODULOS.md).

## 1. Idea central
1. Cada función de `metodos/` es **agnóstica**: recibe un dato y devuelve otro. No conoce canales, DAG, Either ni YAML.
2. Un **pipeline** es un **DAG** de esas funciones, descripto en un YAML.
3. Cada nodo se ejecuta dentro de una caja **Either** (`Ok` / `Err`): nada lanza excepciones hacia afuera.
4. Lo más valioso que sale del pipeline son **tablas** (`.tsv`/`.csv`) que se pueden regraficar con otro software; las figuras son
   derivadas de esas tablas.

## 2. Recorrido de una ejecución
```
 YAML / CLI / web ─▶ PipelineSpec ─▶ Constructor ─▶ GrafoPipeline ─▶ validar() ─▶ Ejecutor ─▶ cajas Either
   (un solo formato)    (datos)     (infiere split/merge)   (DAG)      (contratos)  (por nodo)      │
                                                                                                    ├─▶ <nodo>.tsv/.csv  (TABLAS)
                                                                                                    ├─▶ figuras, QC
                                                                                                    └─▶ log.txt (de los Err y avisos)
```
| Paso | Módulo | Qué pasa |
|---|---|---|
| Leer | `especificacion/Yaml_Pipeline.py` | YAML → `PipelineSpec` (los errores de estructura son `Err`, no excepciones) |
| Compilar | `especificacion/Constructor.py` | `PipelineSpec` → `GrafoPipeline`; cablea puertos por tipo e infiere split/merge. Nunca lanza: lo no resoluble queda anotado en el grafo |
| Validar | `motor/Validacion.py` | verificación **estática** (sin datos): ciclos, métodos, parámetros, puertos y tipos |
| Leer la imagen | `entrada_salida/Lectores.py` | según la extensión, produce `BioImagenData` (array 5D `[T,Z,C,Y,X]`) |
| Ejecutar | `motor/Ejecutor.py` | recorre el grafo en orden topológico; cada nodo produce una caja Either |
| Adaptar | `motor/Aplicador.py` | frontera entre la función agnóstica y el nodo: canales, estrategia de recorrido, dtype, ndarray→DataFrame |
| Persistir | `servicio/Servicio_Pipeline.py` | guarda tablas y figuras, `pipeline.yaml`, QC y `log.txt` |

## 3. Datos: `TipoDato` y `BioImagenData`
Las aristas del DAG llevan un tipo (`nucleo/Tipos_Dato.py`):

| Tipo | Contenido |
|---|---|
| `IMAGEN` | `BioImagenData` con rol imagen: `np.ndarray` 5D `[T,Z,C,Y,X]` |
| `MASCARA` | `BioImagenData` con rol máscara (0 = fondo, ≠0 = objeto). Una MASCARA *es-una* IMAGEN, no al revés |
| `TABLA` | `pandas.DataFrame`: el producto principal; se persiste siempre |
| `MULTIESCALA` | `ResultadoMultiescala` (aproximación + detalles por escala) |
| `FIGURA` | figura de matplotlib |
| `ARCHIVO` / `CUALQUIERA` | ruta de un archivo escrito (sumidero) / comodín |

`BioImagenData` guarda el array, `Dimensiones(T,Z,C,Y,X)`, los nombres de canal (`C0`, `C1`…), la ruta de origen y metadatos.

## 4. Registro de métodos y puertos
`nucleo/Registro_Metodos.py` guarda, por cada método, un `MetadatosMetodo`: dominio, nombre, clase, **puertos** de entrada,
tipo de **salida**, parámetros (de `__init__` y opciones de `__call__`), resumen y documentación. Se completa con `@registrar_en(dominio)`
sobre la clase y **se infiere por introspección**: el nombre de los parámetros de `__call__` decide el puerto
(`img`/`img_procesada`/`marcador`→IMAGEN · `mascara`/`img_segmentada`/`semillas`/`marcadores`→MASCARA · `datos`→TABLA · `ms`→MULTIESCALA).
Es la fuente única de verdad para el CLI (`metodos`, `ayuda`), el trie de autocompletado, la validación y la web (`/metodos`).

Metadatos opcionales: `puertos`, `salida`, `entrada_nativa` (exige uint8/uint16, no castear a float), `no_ejecutable` (motivo),
`defaults_provisorios`, `aplicacion_por_defecto`, `entradas_distintas`. Ver [`GUIA_COLABORADORES.md`](GUIA_COLABORADORES.md).

## 5. Split y merge
Salen de la **topología**, no de lo que pide el usuario:
- el compilador lleva, por rama, un entorno `{IMAGEN, MASCARA, TABLA}` → nodo más reciente de ese tipo;
- un método que produce MASCARA no reemplaza a la IMAGEN principal → la imagen queda disponible para otro consumidor (**split implícito**);
- un método con dos puertos (p. ej. `img_segmentada` + `img_procesada`) toma cada uno del entorno (**merge implícito**).
Un `split:`/`merge:` explícito en el YAML es opcional (uso avanzado, "bajo su riesgo"). En batch (varias imágenes) la semántica es otra:
cada imagen es independiente y los resultados se acumulan (`particionar`).

## 6. Either, errores y bitácora
`nucleo/Either_Result.py`:
- `Ok(valor)` / `Err(ErrorPipeline)`; ambos arrastran una **bitácora** de eventos (`LogEvento`).
- Operaciones: `map`, `bind`, `map_err`, `unwrap`, `unwrap_or`, `pipe`, `tap`, `log`.
- `intentar(f, etapa=…)` envuelve cualquier función para que **nunca lance**: es la frontera entre el mundo con excepciones (numpy, scipy…)
  y el mundo Either. Lo usa el `Aplicador`.
- `combinar(entradas, f)` = MERGE de cajas; `secuenciar` = falla en el primer `Err`; `particionar` = BATCH (una imagen que falla no frena a las demás);
  `result_do` = notación `do` con generadores.
- `ErrorPipeline(etapa, mensaje, nodo, metodo, contrato)`: dice **qué** falló, **dónde** y **qué contrato** se rompió.

## 7. Los tres modos (`motor/Modos.py`)
| Modo | Comportamiento |
|---|---|
| **estricto** | el pipeline debe compilar y validar sin errores; si no, **no se ejecuta nada** y el log dice qué contrato se rompió y en qué nodo |
| **suave** | se compila igual y se ejecuta todo lo posible; los nodos con error (propios o heredados de un ancestro) quedan `Err`; las ramas independientes siguen; se informa todo |
| **tiempo_real** | el usuario construye y ejecuta paso a paso (`servicio/Sesion_Interactiva.py`); el YAML se va escribiendo con cada paso |

**Tiempo real, en detalle.** Cada `agregar(paso)`: (1) lo suma a la especificación, (2) recompila, (3) valida, (4) ejecuta **solo lo nuevo**
(las cajas ya calculadas se reusan por **huella de Merkle**: si no cambió el nodo ni sus ancestros, no se recalcula). Si el paso falla se
descarta; `deshacer()` quita el último; `cambiar_param()` re-ejecuta solo lo afectado; `yaml()`/`guardar()` entregan un pipeline compatible con
estricto/suave, reutilizable en batch.

## 8. Estrategias de aplicación
Cómo se recorre el volumen de cada canal (`motor/Estrategias_Aplicacion.py`, enum `Aplicacion`): `global`, `por_corte_z`, `por_timepoint`
(= `por_volumen_3d`) y `por_corte_espaciotemporal` (por defecto). Para agregar una, se suma un miembro con su método `bloques(shape)`.

## 9. El `Aplicador`
Adaptador único entre función agnóstica y nodo (reemplazó a 8 controladores). Según el metadato del método construye un operador
`{puerto → dato} → Resultado[dato, ErrorPipeline]`:
```
np.ndarray (IMAGEN/MASCARA)  ─[método]─▶ np.ndarray → BioImagenData    (misma forma, o forma libre si el método lo declara)
IMAGEN + MASCARA             ─[método]─▶ DataFrame                      (cuantificación)
DataFrame (TABLA)            ─[método]─▶ DataFrame                      (estadística)
```
Reglas que aplica (relevantes para entender resultados):
- el dtype se **promueve** al reinsertar un canal (no se trunca un resultado en [0,1] a `uint16`);
- las máscaras 0/255 de los segmentadores entran como **0/1** a los cuantificadores;
- un método con varias salidas (wavelet, sobel…) continúa por la primera de igual forma y avisa del descarte;
- los **valores provisorios** de parámetros obligatorios se usan si el YAML no los da y dejan un **aviso** en el log;
- los métodos que cambian el tamaño (`remuestreo`, `redimensionar`) tienen "shape libre".

## 10. Salidas de una ejecución
Ejemplo real (`pipeline_basico.yaml` con `--qc`):
```
salida/ejemplo_basico/lgg1-daf-2 lgg1A+lgg2 D - 1/
├── pipeline.yaml                          # el pipeline ejecutado
├── cuantificacion_media_intensidad.tsv    # una tabla por nodo de cuantificación
├── cuantificacion_area.tsv                #   columnas: t, z, canal, <medida>
├── qc_pasos.tsv                           # (QC) qué pasos modificaron la imagen
├── qc_pasos_1.png                         # (QC) panel por paso: imagen + histograma + estadísticos
└── log.txt
```
`log.txt` tiene tres secciones: **1) VERIFICACIÓN DEL DAG** (nodos, aristas, splits, merges, errores y avisos), **2) EJECUCIÓN** (estado de
cada nodo, con los avisos debajo) y **3) ARCHIVOS PRODUCIDOS**, y cierra con `RESULTADO: OK` o `RESULTADO: CON ERRORES (n)`.
Si la imagen no se puede leer, el `log.txt` lo informa y no se ejecuta ningún nodo.

`qc_pasos.tsv` trae por paso: `orden, nodo, metodo, rol, canal_mostrado, valores_modificados, cambio_estructural, cambio_la_imagen, min, max,
media, desvio, dtype, shape`. Sirve para **comprobar con números** que cada paso del YAML se ejecutó y modificó la imagen.

## 11. Gráficos
Son métodos del dominio `graficos` con puerto `data` (TABLA o IMAGEN) y salida FIGURA. **Dentro del DAG**: un paso `graficos:` toma la última
TABLA (o la de `entradas: {data: <nodo>}`). **A posteriori**: `bioimagen graficar` / `ServicioPipeline.graficar` leen una tabla persistida y
llaman a la **misma** función. El estilo se inyecta como parámetro `estetica` y rige solo durante la creación de la figura. Ver [`ESTILOS.md`](ESTILOS.md).

## 12. Lectores y escritores
| Extensión | Lector | Dependencia |
|---|---|---|
| `.ics`, `.ids` | `LectorICS` (ICS v1: `.ics` + `.ids`; v2: datos tras la línea `end`) | ninguna |
| `.svs` | `LectorSVS` | `tiffslide` (`[svs]`) |
| `.tif`, `.tiff` | `LectorTiff` | `tifffile` |
| `.png`, `.jpg`, `.jpeg`, `.bmp` | `LectorEstandar` | opencv |
| `.czi`, `.lif`, `.nd2`, `.oib`, `.oif`, `.lsm` | `LectorBioIO` | `bioio`, `bioio-bioformats` (baja su propio JRE; `[bioformatos]`) |

Para sumar un formato: una clase con `extensiones` y `leer(ruta) -> BioImagenData`, decorada con `@lector` (ningún otro archivo cambia).
Escritores: `guardar_tabla` (tsv/csv) y `guardar_figura` (png/jpg/svg/pdf con dpi).

## 13. Autocompletado (trie)
`cli/Trie_Prefijos.py`: `TriePrefijos` (estructura de prefijos) e `IndiceCatalogo` (indexa cada método como `dominio/metodo` y, si el nombre es único, también como `metodo`; además `dominio/`).
Lo usan `bioimagen metodos <prefijo>`, `autocompletar`, el Tab del REPL y la búsqueda del catálogo en la web (`GET /metodos?prefijo=`).

## 14. Limitaciones conocidas
Ver [`SALUD_DEL_CATALOGO.md`](SALUD_DEL_CATALOGO.md): métodos de `modelado` y varios `graficos` que requieren tablas con columnas específicas,
`wiener`/`richardson_lucy`/`tikhonov` (necesitan una PSF sin origen en el DAG todavía), `deformar` (campos de desplazamiento). Carpetas
`segmentador/etiquetado/*.py` existen pero están vacías. `filtrador/variacionales`, `contornos_activos` y `modelador/dinamica_temporal`
(mencionados en el README anterior) **no existen** en el árbol.
