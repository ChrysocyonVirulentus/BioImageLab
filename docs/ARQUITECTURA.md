# Arquitectura

## Idea central
Cada función de `metodos/` es **agnóstica**: transforma un dato y nada más (no conoce canales, DAG, Either
ni YAML). Todo lo demás es orquestación y está en capas que dependen **solo hacia adentro**:

```
 cli/ · api/                     clientes finos (terminal / web)
   └─ servicio/                  FACHADA: compilar · ejecutar · batch · graficar · tiempo real · log.txt · QC visual
        ├─ especificacion/       YAML ⇄ PipelineSpec ⇄ Constructor  → GrafoPipeline
        ├─ motor/                Grafo · Validación (¿DAG ejecutable?) · Ejecutor · Aplicador · Estrategias
        ├─ entrada_salida/       Lectores por extensión (.ics/.ids, .svs, .tif, png…) · Escritores (tsv/csv · png/jpg/svg/pdf)
        ├─ estetica/             EstiloGrafico (JSON) · presets · overrides · exportadores a ggplot/gnuplot/web
        └─ nucleo/               Either/Ok/Err · TipoDato/BioImagenData · Registro con metadatos
 metodos/                        las funciones (solo importan nucleo/Registro para decorarse), por sección:
                                 normalizador · corrector · filtrador · realzador · segmentador · transformador ·
                                 cuantificador · modelador · analizador (plots → dominio `graficos`)
```

## Flujo de un pipeline
```
 YAML / CLI / web ──▶ PipelineSpec ──▶ Constructor ──▶ GrafoPipeline ──▶ validar() ──▶ Ejecutor ──▶ cajas Either
  (un solo formato)     (datos)        (infiere split/merge)   (DAG)     (contratos)   (por nodo)        │
                                                                                                          ├─▶ <nodo>.tsv  (DataFrames)
                                                                                                          └─▶ log.txt     (de los Err)
```

## Por qué es mejor que la estructura anterior
| Antes | Ahora | Beneficio |
|---|---|---|
| 8 controladores (~5.200 líneas, ~170 `crear_*` que repetían el registro) | 1 `Aplicador` genérico + `PoliticaDominio` (datos) | agregar un método = decorar la clase; cero código de pegamento |
| Las funciones importaban `gestorLab` (dependencia al revés) | importan `nucleo/Registro_Metodos` (neutral) | las funciones siguen agnósticas de verdad |
| Mapeos categoría/dominio/estrategia a mano en 3 dicts | el registro **infiere** puertos y tipo de salida por introspección | una sola fuente de verdad, también para CLI/web |
| 6 funciones `aplicar_*` casi idénticas | 1 enum `Aplicacion` que genera los bloques | se lee en 40 líneas |
| Cuantificadores sin máscara real (iba en `metadata`) | puertos tipados: `img_segmentada: MASCARA`, `img_procesada: IMAGEN` | merge explícito en el grafo y validable |
| `Either` con `Resultado` indefinido (no importaba) | `Either` coherente + `combinar`, `secuenciar`, `particionar` | merge/batch con la semántica correcta |
| Sin contrato verificable antes de ejecutar | `Validacion.validar()` → diagnósticos | modo estricto real; log dice qué contrato se rompió |
| Sin CLI/API/modo tiempo real | `servicio/` + `cli/` + `api/` | web = otra capa fina sobre las mismas funciones |

Líneas: `controlador/` + `gestorLab/` = 7.913 (incluye 2 backups) → `nucleo/` + `motor/` + `especificacion/` =
~1.900 con docstrings, **incluyendo** capacidades que antes no existían (3 modos, contratos de tipo, lectores).

## Conceptos clave
- **TipoDato**: IMAGEN, MASCARA, TABLA, FIGURA… MASCARA *es-una* IMAGEN, no al revés.
- **Puerto**: cada parámetro de `__call__` que es flujo de datos (`img`, `mascara`, `img_segmentada`, `datos`…).
- **Split/Merge**: salen de la topología. Split = un nodo con ≥2 consumidores; merge = un nodo con ≥2 puertos
  alimentados. El usuario no los pide; un `split:`/`merge:` explícito en el YAML es opcional ("bajo su riesgo").
- **Either con bitácora**: toda excepción se captura en la frontera (`Aplicador`) y viaja como `Err(ErrorPipeline)`
  con `etapa`, `nodo`, `método` y `contrato`. `Bitacora.redactar` los vuelca al log.txt.
- **Huella de Merkle** por nodo: el modo tiempo real re-ejecuta solo lo que cambió.
- **ndarray → DataFrame**: ocurre en el Aplicador para los cuantificadores (`_a_fila`); las TABLA se persisten siempre.

## Gráficos: dentro del DAG o a posteriori (la misma función)
Los plots son métodos del dominio `graficos` con un puerto `data` (TABLA o IMAGEN) y salida FIGURA.
- **En el DAG**: un paso `graficos: [{metodo: histograma_intensidad, params: {columna: area}}]` toma la última TABLA
  (o la que se indique con `entradas: {data: <nodo>}`); el Ejecutor guarda cada figura con el estilo, formato y dpi elegidos.
- **A posteriori**: `ServicioPipeline.graficar(tabla.tsv, tipo, estilo=...)` / `bioimagen graficar` leen una tabla persistida
  y llaman al MISMO método: se pueden pedir gráficos de varios pipelines ya ejecutados sin recalcular nada.
El estilo se inyecta (parámetro `estetica`) y rige solo durante la creación de la figura (contexto de matplotlib).

## Control de calidad visual
`servicio/Control_Calidad.py` toma las cajas Either de una ejecución y arma, con `analizador/exportacion/bioimagenes.py`,
un panel por paso del `.yaml` (imagen + histograma + estadísticos) y `qc_pasos.tsv`, que **demuestra con números** si cada
paso modificó la imagen (`valores_modificados`, `cambio_estructural`). Se activa con `qc:` en el YAML o `--qc` en el CLI.

## Multiescala, correcciones y valores provisorios
- **Multiescala** es una descomposición APARTE que alimenta a filtros, realzadores, transformadores y cuantificadores: un tipo de dato
  (`MULTIESCALA`) con una clase que homologa wavelets, pirámides y espacio-escala, y un paso `reconstruir` que devuelve la imagen al pipeline.
  Detalle en `docs/MULTIESCALA.md`.
- **Correcciones** (`corrector/`, dominio `correccion`): iluminación, píxeles anómalos, rayado y registro de cuadros (rígido, afín, no rígido), todos
  con funciones de transformación del proyecto para aplicar el resultado.
- **Valores provisorios**: un método puede declarar un valor de reserva para un parámetro obligatorio; el pipeline corre y deja un aviso en el log.
- El registro de métodos aprendió tres metadatos nuevos: `defaults_provisorios`, `aplicacion_por_defecto` y `entradas_distintas`.

## Capa web (`api/`) y CLI (`cli/`): dos clientes, un servicio
Ambos son **clientes finos** de `servicio/Servicio_Pipeline.py`: traducen su entrada (argumentos / HTTP) a llamadas al servicio y su salida
(texto / JSON). No contienen lógica de negocio, por eso un cambio en el motor aparece en los dos a la vez.

```
 bioimagen (cli/Aplicacion_Cli.py) ─┐
                                    ├─▶ ServicioPipeline ─▶ compilar · ejecutar · ejecutar_batch · graficar · catalogo · documentar
 uvicorn …Esqueleto_Api:app ────────┘                       (+ SesionInteractiva en el CLI para el modo tiempo real)
        │
        ├─ routers/Router_Metodos       GET  /metodos, /metodos/{dominio}/{nombre}
        ├─ routers/Router_Pipelines     POST /validar, /yaml/pasos · GET /ejemplos
        ├─ routers/Router_Ejecuciones   POST/GET/DELETE /ejecuciones · archivos · zip
        ├─ routers/Router_Frontend      GET  /   (+ /static → api/web/)
        ├─ Dependencias_Api             ServicioPipeline e IndiceCatalogo únicos (lru_cache)
        ├─ Configuracion_Api            carpetas (salida_web/{subidas,resultados,zips})
        └─ Utilidades_Api               funciones puras sin FastAPI (testeables solas)
```
- **Por qué routers:** cada grupo de endpoints vive en su archivo (antes, en la rama `main`, todos estaban dentro de un único
  `Esqueleto_Api.py`); `Esqueleto_Api.py` solo arma la app. Las funciones puras (`Utilidades_Api.py`) no dependen de FastAPI.
- **Por qué un frontend estático modular:** `index.html` + `css/estilos.css` + módulos ES en `js/` (`api.js` concentra todas las
  llamadas al servidor). No hay *build*: se despliega copiando la carpeta y lanzando `uvicorn`.
- **FastAPI es opcional:** si no está instalado, `Esqueleto_Api` define `app = None` y el resto del paquete sigue funcionando.
- **Diferencias CLI / web** (modos, entrada de imágenes, historial, estilos): ver la tabla del `README.md` y [`USO_CLI.md`](USO_CLI.md) /
  [`USO_WEB.md`](USO_WEB.md).

