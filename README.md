# BioImageLab

Gestor de **pipelines de procesamiento de bioimágenes de microscopía** al estilo Snakemake: funciones
**agnósticas** (solo transforman datos) encadenadas en un **DAG** con *split/merge* inferidos, ejecutadas dentro
de cajas **Either** (`Ok`/`Err`), con resultados persistidos como **tablas `.tsv`/`.csv`**, figuras y un
**`log.txt`** que dice qué falló, en qué etapa y qué contrato se rompió.

> Estado: `v0.2.0` (camino a v1.0). Licencia MIT. Probado con imágenes `.ics/.ids` (ICS v1/v2); lectores para
> `.svs`, `.tif`, `.png/.jpg` y bioformatos (`.czi`, `.lif`, `.nd2`…).

BioImageLab se usa de **dos maneras** que comparten el mismo motor y el mismo formato de pipeline (YAML):

| | **CLI** (`bioimagen`) | **Web** (frontend + API) |
|---|---|---|
| Para quién | quien trabaja en terminal, scripts, clusters | quien prefiere una página, sin instalar nada más que el servidor |
| Cómo se arranca | `pip install -e .` → comando `bioimagen` | `pip install -e .[web]` → `uvicorn bioimagelab.api.Esqueleto_Api:app` |
| Armar el pipeline | escribir el `.yaml`, o modo **tiempo real** (`bioimagen construir`, con Tab) | elegir un ejemplo o **armarlo paso a paso** con buscador de métodos; el YAML se genera solo |
| Imágenes | una (`--imagen` o `ruta_imagen:` en el YAML) o varias (`--lista` con un archivo de nombres; `--dir-imagenes` fija la carpeta base de la lista) | subir una o varias imágenes (cada `.ics` junto a su `.ids`) |
| Modos | `estricto`, `suave`, `tiempo_real` | `estricto` / `suave` (el que diga el YAML) |
| Resultados | carpeta `salida/<pipeline>/<imagen>/` | historial en la página: ver, **reusar**, borrar, descargar `.zip` |
| Gráficos a posteriori | `bioimagen graficar tabla.tsv …` | (siguiente paso; hoy los gráficos van dentro del DAG) |
| Estilos / exportación a R, gnuplot… | `bioimagen estilos …` | usa el estilo declarado en el YAML |
| Control de calidad visual | `--qc` o `qc:` en el YAML | `qc:` en el YAML |

Ambos se explican en detalle en [`docs/USO_CLI.md`](docs/USO_CLI.md) y [`docs/USO_WEB.md`](docs/USO_WEB.md).

---

## Qué trae

- **Catálogo de 196 métodos** en 10 dominios (normalización, corrección, filtración, realzado, multiescala,
  segmentación, transformación, cuantificación, modelado, gráficos): ver [`docs/CATALOGO_METODOS.md`](docs/CATALOGO_METODOS.md).
- **Pipeline = DAG** verificable *antes* de ejecutar (acíclico, métodos existentes, parámetros válidos, puertos con
  origen y **tipos compatibles**: un cuantificador exige `MASCARA`, no `IMAGEN`).
- **Split/merge inferidos** de la topología; el usuario solo los escribe si quiere cablear a mano ("bajo su riesgo").
- **Tres modos**: **estricto** (valida todo o no ejecuta nada) · **suave** (ejecuta lo posible e informa) ·
  **tiempo real** (paso a paso; el YAML se escribe solo y solo se recalcula lo que cambió, por huella de Merkle).
- **Mónada Either con bitácora**: ninguna excepción sale de un nodo; todo es `Err(ErrorPipeline)` con etapa, nodo,
  método y contrato roto → `log.txt`.
- **Ejecución en batch** (varias imágenes) con **tablas combinadas** de todas.
- **Lectores por extensión** (`.ics/.ids`, `.svs`, `.tif/.tiff`, `.png/.jpg/.bmp`, bioformatos) extensibles con un decorador.
- **Correcciones de adquisición**: iluminación (sombreado, flat-field, rolling ball, ajuste de superficie), hot/dead pixels,
  rayado (*striping*) y **registro/deformaciones** (rígida, afín, elástica, demons, B-splines).
- **Multiescala** unificada (wavelet, pirámide laplaciana, espacio-escala/DoG) con `ResultadoMultiescala` y paso `reconstruir`:
  [`docs/MULTIESCALA.md`](docs/MULTIESCALA.md).
- **Valores provisorios**: un método con parámetro obligatorio puede correr con un valor neutro y deja un aviso en el log.
- **Control de calidad visual (QC)**: un panel por paso del YAML + `qc_pasos.tsv` que demuestra con números qué pasos
  modificaron la imagen.
- **Estilos de gráficos** (JSON): presets `matrix`, `luxury_minimal_neon`, `otonal`, `iwanttopublish`, `base`, `oscuro`;
  overrides por flags; exportables a **matplotlib, seaborn, ggplot2 (R), gnuplot, CSS y temas web**: [`docs/ESTILOS.md`](docs/ESTILOS.md).
- **Gráficos dentro del DAG o a posteriori** sobre tablas ya guardadas, con la misma función.
- **CLI con autocompletado por prefijo** (trie) y ayuda por método.
- **API HTTP (FastAPI)** + **frontend estático** modular (HTML/CSS/JS sin build), con historial de ejecuciones,
  descarga `.zip`, mensajes de error traducidos a lenguaje llano y carga diferida de tablas y figuras.

---

## Requisitos

- Python **≥ 3.10**.
- **Java: no hace falta instalarlo.** Solo se usa para bioformatos propietarios (`.czi`, `.lif`, `.nd2`…): `bioio-bioformats`
  (vía `scyjava`/`cjdk`) **descarga y cachea solo un JRE (Zulu 11)** y los `.jar` de Bio-Formats la primera vez que se lee uno
  (necesita internet esa vez). Las imágenes `.ics/.ids`, `.tif`, `.png/.jpg` y `.svs` no lo necesitan. Ojo: `JAVA_HOME` del sistema
  **no** decide qué Java se usa (ver [`docs/INSTALACION.md`](docs/INSTALACION.md#4-java-bioformatos)).

## Instalación (resumen)

**En un paso** (crea el venv, instala todo y deja configuradas las variables de Java **dentro** del venv, una sola vez):

```bash
bash scripts/configurar_entorno.sh            # crea .venv_bioimagelab (o: bash scripts/configurar_entorno.sh RUTA_VENV)
source .venv_bioimagelab/bin/activate
```

O a mano:

```bash
python3 -m venv .venv_bioimagelab && source .venv_bioimagelab/bin/activate
python -m pip install --upgrade pip

pip install -e .                # núcleo + CLI `bioimagen`
pip install -e .[web]           # + FastAPI/uvicorn (frontend web)
pip install python-multipart    # necesario para subir imágenes en la web (ver nota abajo)
pip install -e .[multiescala]   # + PyWavelets, bm3d, PyAbel
pip install -e .[svs]           # + tiffslide (.svs)
pip install -e .[bioformatos]   # + bioio, bioio-bioformats (baja su propio JRE)
pip install -e .[dev]           # + pytest, httpx
```

`requirements.txt` es un *freeze* del entorno de desarrollo (incluye dependencias opcionales como `hdbscan`,
`umap-learn`, `imbalanced-learn`, pero **no** `fastapi`, `uvicorn` ni `python-multipart`); para usar el proyecto alcanza
con los *extras* de arriba.

> **Nota (web):** el extra `[web]` de `pyproject.toml` trae `fastapi` y `uvicorn`, pero `POST /ejecuciones` (subida de
> imágenes) necesita además **`python-multipart`**; sin él la app no arranca (`RuntimeError: Form data requires
> "python-multipart"`). Hasta que se agregue al extra, instalalo aparte como arriba.
Detalle, variables de entorno y Java en [`docs/INSTALACION.md`](docs/INSTALACION.md).

---

## Inicio rápido — CLI

```bash
bioimagen metodos fft                                   # catálogo filtrado por prefijo (trie)
bioimagen ayuda segmentacion/otsu                       # ficha de un método
bioimagen validar ejemplos/pipeline_basico.yaml         # ¿es un DAG ejecutable? (no ejecuta)

# una imagen, modo estricto
bioimagen ejecutar ejemplos/pipeline_basico.yaml \
    --imagen "ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids" --modo estricto

# varias imágenes, modo suave
bioimagen ejecutar ejemplos/pipeline_basico.yaml --lista ejemplos/lista_imagenes.txt --modo suave

# con control de calidad visual y estilo
bioimagen ejecutar ejemplos/pipeline_basico.yaml --imagen "ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids" \
    --qc --estilo iwanttopublish --formato-figura png,svg --dpi 200

# tiempo real: se arma paso a paso y el YAML se escribe solo (Tab autocompleta)
bioimagen construir --imagen "ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids" --guardar mi_pipeline.yaml

# gráficos a posteriori sobre una tabla ya guardada
bioimagen graficar salida/ejemplo_basico/<imagen>/cuantificacion_area.tsv --tipo histograma_intensidad --param columna=area
```

## Inicio rápido — Web

```bash
pip install -e .[web] python-multipart
uvicorn bioimagelab.api.Esqueleto_Api:app --reload      # abrir http://127.0.0.1:8000/
```

1. Elegí un **pipeline de ejemplo** (o abrí *Armar mi propio pipeline paso a paso*).
2. **Validá** el YAML (diagnósticos del DAG en pantalla).
3. Subí la imagen (`.ics` **y** `.ids`; pueden ser varias) y **Ejecutá**.
4. Mirá tablas, figuras y log; descargá todo en `.zip`; **Reusá** una ejecución anterior desde el historial.

Documentación interactiva de la API: `http://127.0.0.1:8000/docs`. Lo que se sube y se genera queda en
`salida_web/` (ignorada por git).

---

## Un pipeline, en una mirada

```yaml
nombre_pipeline: ejemplo_basico
modo: estricto
estilo: iwanttopublish
figuras: {formatos: [png], dpi: 200}
qc: {activar: true, canal: 3}
etapas:
  - preprocesamiento:
      - {metodo: max_norm, canal: 3, tipo_aplicacion: global, anchor: post_norm}
  - filtracion:
      - {metodo: fft_pasabajo, canal: 3, tipo_aplicacion: por_corte_espaciotemporal, params: {radio: 5}, anchor: post_filtrado}
  - split:                                   # rama paralela desde un checkpoint
      nombre: rama_segmentacion
      desde: post_norm
      etapas:
        - preprocesamiento: [{metodo: to_uint8, canal: 3, tipo_aplicacion: global}]
        - segmentacion:     [{metodo: otsu, canal: C3}]
  - merge: {nombre: fusion, estrategia: imagen_mascara, imagen: post_filtrado, mascara: rama_segmentacion}
  - cuantificacion:
      - {metodo: media_intensidad, canal: 3}
      - {metodo: area, canal: 3}
```

Referencia completa del formato: [`docs/FORMATO_YAML.md`](docs/FORMATO_YAML.md). Ejemplos listos en [`ejemplos/`](ejemplos/):
`pipeline_basico`, `pipeline_correccion`, `pipeline_multiescala`, `pipeline_qc_graficos`.

### Qué produce una ejecución

```
salida/<nombre_pipeline>/<nombre_imagen>/
├── pipeline.yaml              # el pipeline tal cual se ejecutó (reutilizable)
├── <nodo>.tsv | .csv          # cada TABLA (cuantificaciones, estadísticos…): lo más importante de guardar
├── <figura>.png|.svg|…        # gráficos del DAG, al formato y dpi pedidos
├── qc_pasos.tsv + qc_pasos_N.png   # (con --qc) qué pasos modificaron la imagen
└── log.txt                    # qué falló, en qué etapa y qué contrato se rompió
```

---

## Estructura del repositorio

Árbol **real** (rama `api-frontend`; la rama `main` es idéntica salvo la capa `api/`, que allí es un solo archivo
y un `index.html` monolítico — ver [`docs/CAMBIOS_DOCUMENTACION.md`](docs/CAMBIOS_DOCUMENTACION.md)).

```
BioImageLab/
├── pyproject.toml · requirements.txt · LICENSE · README.md · .gitignore
├── bioimagelab/                         # el paquete
│   ├── nucleo/                          # contratos base, sin dependencias hacia afuera
│   │   ├── Either_Result.py             #   Either / Ok / Err, ErrorPipeline, combinar, secuenciar, particionar, result_do
│   │   ├── Tipos_Dato.py                #   TipoDato (IMAGEN, MASCARA, TABLA, MULTIESCALA, FIGURA…), BioImagenData, Dimensiones
│   │   ├── Multiescala.py               #   ResultadoMultiescala, Descomposicion2D, registrar_familia
│   │   └── Registro_Metodos.py          #   RegistroMetodos, @registrar_en, MetadatosMetodo (puertos inferidos)
│   ├── especificacion/                  # YAML ⇄ datos ⇄ grafo
│   │   ├── Especificacion_Pipeline.py   #   PipelineSpec, BloqueSpec, PasoSpec, SplitSpec, MergeSpec
│   │   ├── Yaml_Pipeline.py             #   leer_yaml / escribir_yaml
│   │   └── Constructor.py               #   PipelineSpec → GrafoPipeline (infiere split/merge y cableado)
│   ├── motor/                           # ejecución
│   │   ├── Grafo_Pipeline.py            #   GrafoPipeline, Nodo
│   │   ├── Validacion.py                #   ¿DAG ejecutable? diagnósticos y contratos
│   │   ├── Ejecutor.py                  #   recorre el grafo, cajas Either, huella de Merkle
│   │   ├── Aplicador.py                 #   adaptador único función agnóstica ⇄ nodo
│   │   ├── Estrategias_Aplicacion.py    #   global · por_corte_z · por_timepoint · por_volumen_3d · por_corte_espaciotemporal
│   │   └── Modos.py                     #   ModoEjecucion: estricto · suave · tiempo_real
│   ├── entrada_salida/
│   │   ├── Lectores.py                  #   .ics/.ids · .svs · .tif · .png/.jpg · bioformatos (@lector)
│   │   ├── Escritores.py                #   guardar_tabla (tsv/csv) · guardar_figura (png/jpg/svg/pdf)
│   │   └── Tablas.py                    #   leer_tabla (para graficar a posteriori)
│   ├── estetica/
│   │   ├── Estilo_Grafico.py            #   EstiloGrafico (JSON) y sus secciones
│   │   ├── Registro_Estilos.py          #   cargar / guardar / listar / exportar estilos
│   │   ├── Exportadores_Estilo.py       #   → matplotlib · seaborn · ggplot2 · gnuplot · CSS · web
│   │   └── presets/                     #   base · oscuro · matrix · luxury_minimal_neon · otonal · iwanttopublish (.json)
│   ├── servicio/                        # FACHADA que usan CLI y web
│   │   ├── Servicio_Pipeline.py         #   compilar · ejecutar · ejecutar_batch · graficar · catalogo · documentar
│   │   ├── Sesion_Interactiva.py        #   modo tiempo real (agregar / deshacer / cambiar_param / yaml / guardar)
│   │   ├── Control_Calidad.py           #   QC visual por paso + qc_pasos.tsv
│   │   └── Bitacora.py                  #   redacta log.txt desde los Err
│   ├── cli/                             # cliente de terminal
│   │   ├── Aplicacion_Cli.py            #   comando `bioimagen` (metodos, ayuda, validar, ejecutar, graficar, estilos, construir…)
│   │   └── Trie_Prefijos.py             #   TriePrefijos / IndiceCatalogo (autocompletado)
│   ├── api/                             # cliente web
│   │   ├── Esqueleto_Api.py             #   crea la app FastAPI y monta routers y /static
│   │   ├── Configuracion_Api.py         #   carpetas: web/, ejemplos/, salida_web/{subidas,resultados,zips}
│   │   ├── Dependencias_Api.py          #   ServicioPipeline e IndiceCatalogo únicos (lru_cache)
│   │   ├── Utilidades_Api.py            #   funciones puras: pares .ics/.ids, URLs, tablas combinadas
│   │   ├── routers/
│   │   │   ├── Router_Metodos.py        #   GET /metodos, /metodos/{dominio}/{nombre}
│   │   │   ├── Router_Pipelines.py      #   POST /validar, /yaml/pasos · GET /ejemplos
│   │   │   ├── Router_Ejecuciones.py    #   POST/GET/DELETE /ejecuciones, archivos, zip
│   │   │   └── Router_Frontend.py       #   GET /  (index.html)
│   │   └── web/                         #   frontend estático, sin build
│   │       ├── index.html · css/estilos.css
│   │       └── js/  main · api · armador · resultados · historial · errores · estado · util
│   └── metodos/                         # las funciones agnósticas (catálogo)
│       ├── normalizador/                #   Metodos_Normalizacion · Metodos_CambioTipos
│       ├── corrector/                   #   iluminacion/ · artefactos/ · deformaciones/
│       ├── multiescala/                 #   Descomposiciones.py (wavelet, pirámide, espacio-escala, reconstruir)
│       ├── filtrador/                   #   locales/ · espectrales/ · noLocales/ · multiescala/
│       ├── realzador/                   #   contraste · convolucion · deconvolucion · morfologicos · afilacion · estructura · gradientes · multiescala
│       ├── segmentador/                 #   binarizacion/ · instancial/ · regional/ · etiquetado/ (vacío, pendiente)
│       ├── transformador/               #   geometricos · espectrales · integrales · multiescala
│       ├── cuantificador/               #   intensidad · morfometria · topologicos · texturas · estadisticos · deriva · multiescala
│       ├── modelador/                   #   dimensionalidad · clustering · clasificacion
│       └── analizador/                  #   plots/ (gráficos) · exportacion/ (paneles de imagen, csv/tsv/parquet/figures)
├── ejemplos/                            # pipelines .yaml, lista_imagenes.txt e imagen de ejemplo (.ics/.ids)
├── docs/                                # documentación (índice en docs/README.md) · docs/tex/ (manual en LaTeX)
├── tests/                               # pytest (135 pruebas, imágenes sintéticas)
├── scripts/configurar_entorno.sh        # crea/configura el venv una vez (extras de pip + variables de Java en <venv>/bin/activate)
├── herramientas/auditar_catalogo.py     # ejecuta cada método sobre datos sintéticos → docs/SALUD_DEL_CATALOGO.md
└── pruebas/                             # imágenes de prueba locales (`gusano_*.ics/.ids`; la carpeta figura en .gitignore)
```

Capas (las dependencias solo apuntan hacia abajo):

```
 cli/ · api/             clientes finos (terminal / web)
   └─ servicio/          fachada: compilar · ejecutar · batch · graficar · tiempo real · log.txt · QC
        ├─ especificacion/   YAML ⇄ PipelineSpec ⇄ Constructor → GrafoPipeline
        ├─ motor/            validación · ejecutor · aplicador · estrategias
        ├─ entrada_salida/   lectores y escritores
        ├─ estetica/         estilos de gráficos
        └─ nucleo/           Either · tipos · registro
 metodos/                funciones agnósticas (solo importan nucleo/Registro_Metodos para decorarse)
```

### Los 8 pasos conceptuales del análisis y dónde viven

| # | Etapa | Dominio en el YAML | Carpeta |
|---|---|---|---|
| 1 | Preprocesamiento (escala/tipo) | `normalizacion` | `metodos/normalizador/` |
| 1b | Corrección de artefactos | `correccion` | `metodos/corrector/` |
| 2 | Filtración (reducir ruido/fondo) | `filtracion` | `metodos/filtrador/` |
| 3 | Realzado (bordes/detalle) | `realzado` | `metodos/realzador/` |
| – | Descomposición multiescala | `multiescala` | `metodos/multiescala/` |
| 4 | Transformación | `transformacion` | `metodos/transformador/` |
| 5 | Segmentación | `segmentacion` | `metodos/segmentador/` |
| 6 | Cuantificación (→ tablas) | `cuantificacion` | `metodos/cuantificador/` |
| 7 | Modelado (PCA, clustering, clasificación) | `modelado` | `metodos/modelador/` |
| 8 | Gráficos y exportación | `graficos` | `metodos/analizador/` |

> En el YAML la etiqueta de cada bloque (`preprocesamiento:`, `filtracion:`…) es libre; lo que decide el dominio de
> un paso es su `metodo` (o su `dominio:` explícito si el nombre se repite).

---

## Pruebas

```bash
pip install -e .[web,dev,multiescala] python-multipart
pytest                                   # 135 pruebas: 133 pasan, 2 se omiten si falta una dependencia opcional
python herramientas/auditar_catalogo.py  # debe decir "fallan: 0"
```

## Documentación

Índice completo en [`docs/README.md`](docs/README.md). Atajos:
[Instalación](docs/INSTALACION.md) ·
[Uso CLI](docs/USO_CLI.md) ·
[Uso Web/API](docs/USO_WEB.md) ·
[Formato YAML](docs/FORMATO_YAML.md) ·
[Funcionamiento](docs/FUNCIONAMIENTO.md) ·
[Arquitectura](docs/ARQUITECTURA.md) ·
[Referencia de módulos](docs/REFERENCIA_MODULOS.md) ·
[Catálogo](docs/CATALOGO_METODOS.md) ·
[Guía para colaboradores](docs/GUIA_COLABORADORES.md) ·
[Manual LaTeX](docs/tex/bioImageLab.tex).

## Licencia y cómo citar

MIT (ver `LICENSE`). Si usás o modificás BioImageLab en un trabajo, citá a sus autores y al laboratorio.
*(Pendiente: DOI — por ejemplo, vía Zenodo al publicar la primera versión etiquetada — y un archivo `CITATION.cff`.)*
