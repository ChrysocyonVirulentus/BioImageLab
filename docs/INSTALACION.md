# Instalación

## 1. Requisitos
- Python **≥ 3.10** (`pyproject.toml`: `requires-python = ">=3.10"`).
- Linux o macOS (el script `.sh` es para bash/zsh; en Windows, usar WSL o los pasos manuales). **No hace falta instalar Java** (ver 4).

## 2. Entorno virtual
```bash
python3 -m venv .venv_bioimagelab
source .venv_bioimagelab/bin/activate          # Windows: .venv_bioimagelab\Scripts\activate
python -m pip install --upgrade pip
```

## 3. Instalar el paquete
Desde la raíz del repositorio:

| Comando | Qué agrega |
|---|---|
| `pip install -e .` | núcleo + comando `bioimagen`. Dependencias: numpy, scipy, pandas, scikit-image, matplotlib, seaborn, pillow, pyyaml, tifffile, opencv-python-headless, scikit-learn |
| `pip install -e .[web]` | `fastapi`, `uvicorn` → frontend web y API. **Instalar además `pip install python-multipart`** (ver nota) |
| `pip install -e .[multiescala]` | `PyWavelets`, `bm3d`, `PyAbel` (en PyPI es `PyAbel`; el módulo se importa como `abel`) → wavelets, BM3D, transformada de Abel |
| `pip install -e .[svs]` | `tiffslide` → imágenes `.svs` |
| `pip install -e .[bioformatos]` | `bioio`, `bioio-bioformats` → `.czi`, `.lif`, `.nd2`, `.oib`, `.oif`, `.lsm` (baja su propio JRE, ver 4) |
| `pip install -e .[dev]` | `pytest`, `httpx` (para los tests de la API) |

Se pueden combinar: `pip install -e ".[web,dev,multiescala,svs]" python-multipart`.

> **`python-multipart` (web).** FastAPI lo exige para recibir archivos y formularios (`POST /ejecuciones`). El extra `[web]`
> de `pyproject.toml` no lo incluye todavía: sin él, `uvicorn bioimagelab.api.Esqueleto_Api:app` falla al importar con
> `RuntimeError: Form data requires "python-multipart"`, y los tests de `tests/test_api.py` no corren.

> `requirements.txt` es un *freeze* completo del entorno de desarrollo (incluye también `hdbscan`, `umap-learn`,
> `imbalanced-learn`, `dask`, etc.; **no** incluye `fastapi`, `uvicorn` ni `python-multipart`). Sirve para reproducir ese entorno exacto con `pip install -r requirements.txt`,
> pero para trabajar alcanza con los *extras* de la tabla. Los métodos de `modelado` que dependen de `hdbscan`,
> `umap-learn` o `imbalanced-learn` avisan con un `UserWarning` si esos paquetes faltan.

## 4. Java (bioformatos)
Los formatos `.ics/.ids`, `.tif/.tiff`, `.png/.jpg/.bmp` y `.svs` se leen **sin Java**. Solo `.czi`, `.lif`, `.nd2`, `.oib`, `.oif`, `.lsm`
pasan por `bioio-bioformats`.

### Qué Java usa realmente
`bioio-bioformats` lee con Bio-Formats a través de `bffile` → `scyjava` → `jgo`/`cjdk`. En `scyjava` (versión 1.12.5, la del
`requirements.txt`) el valor por defecto es `fetch="always"`, `vendor="zulu-jre"`, `version="11"`: **descarga y cachea un JRE Zulu 11
con `cjdk` e ignora el Java del sistema y `JAVA_HOME`**. Los `.jar` de Bio-Formats se bajan con `jgo` la primera vez que se lee un
bioformato. Consecuencias:

- **No hay que instalar ningún Java.** Hace falta internet **la primera vez** (después queda en caché).
- Exportar `JAVA_HOME` en `~/.bashrc` (como indicaba el README anterior) **no cambia** qué Java usa BioImageLab.
- Lo que sí conviene fijar son las **carpetas de caché**, para que todo quede dentro del venv y se pueda borrar junto con él.

### Variables que importan
| Variable | Para qué | Valor que deja el script |
|---|---|---|
| `CJDK_CACHE_DIR` | dónde guarda `cjdk` el JRE descargado | `<venv>/java/cjdk` |
| `JGO_CACHE_DIR` | dónde guarda `jgo` los `.jar` de Bio-Formats | `<venv>/java/jgo` |
| `JAVA_HOME`, `PATH` | solo si pasás `--java-home` (ver abajo); por defecto **no se tocan** | — |
| `CJDK_VENDOR`, `CJDK_INDEX_URL` | avanzado: cambiar de proveedor de JDK o de índice (p. ej. un espejo del laboratorio) | — |

### Configurarlo una vez en el venv: `scripts/configurar_entorno.sh`
```bash
bash scripts/configurar_entorno.sh                 # crea .venv_bioimagelab, instala, configura y baja el JRE
bash scripts/configurar_entorno.sh ~/software/envs/bil          # otro lugar para el venv
bash scripts/configurar_entorno.sh --extras "web,dev"           # menos extras (--extras "" = solo el núcleo)
bash scripts/configurar_entorno.sh RUTA_VENV --sin-instalar     # solo (re)configurar las variables de un venv ya armado
bash scripts/configurar_entorno.sh --sin-descarga               # no pre-descargar el JRE (se baja al leer el primer bioformato)
source .venv_bioimagelab/bin/activate
echo $CJDK_CACHE_DIR                               # .../.venv_bioimagelab/java/cjdk
```
Qué hace: (1) crea el venv si falta y actualiza `pip`; (2) instala `-e .[extras]` más `python-multipart`; (3) agrega al final de
`<venv>/bin/activate` un bloque entre marcas `# >>> bioimagelab … <<<` que exporta las variables **solo mientras el venv está activo**
y las restaura en `deactivate`; (4) pre-descarga el JRE. Es **idempotente**: volver a correrlo reemplaza su bloque sin duplicarlo. Para
quitarlo, borrar ese bloque de `bin/activate`.

En un equipo **sin internet**, correr el script en una máquina con conexión y copiar la carpeta `<venv>/java/` (o apuntar
`CJDK_CACHE_DIR`/`JGO_CACHE_DIR` a una carpeta compartida ya poblada). Los `.jar` de Bio-Formats se descargan al leer el primer
bioformato, así que conviene abrir una vez uno con conexión antes de pasar a trabajar offline.

### Si querés usar un Java del sistema (opcional, no recomendado)
1. Instalarlo (Debian/Ubuntu/Pop!_OS): `sudo apt install openjdk-21-jre-headless` (alcanza un JRE; `scyjava` pide ≥ 11).
2. `bash scripts/configurar_entorno.sh --sin-instalar --java-home "$(dirname "$(dirname "$(readlink -f "$(which java)")")")"`
   deja `JAVA_HOME` y `PATH` dentro del venv.
3. **Además** hay que decirle a `scyjava` que lo use, porque por defecto lo ignora: antes de la primera lectura de un bioformato,
   `scyjava.config.set_java_constraints(fetch="auto")` (usa el del sistema y baja uno solo si no encuentra) o `fetch="never"`
   (solo el del sistema). Hoy el código de `LectorBioIO` no lo hace, así que este paso exige una línea de código en el repo.

> Verificado leyendo el código de `scyjava` 1.12.5 y la documentación de `bioio-bioformats`. La descarga del JRE no se pudo probar en el
> entorno donde se revisó la documentación (sin salida a internet hacia los servidores del JDK), pero el resto del script sí se probó.

## 5. Verificar
```bash
bioimagen metodos | head                        # el CLI responde y el catálogo carga
pytest                                          # 135 pruebas (133 pasan, 2 se omiten sin dependencias opcionales)
python herramientas/auditar_catalogo.py         # "fallan: 0"
```
Si `bioimagen` no se encuentra, el entorno virtual no está activado o falta `pip install -e .`.

## 6. Datos de ejemplo
- `ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ics` + `.ids` (imagen de 4 canales; los pipelines de ejemplo trabajan el canal 3).
- `ejemplos/lista_imagenes.txt` (una imagen por línea, ruta relativa al propio archivo o absoluta).
- `pruebas/gusano_*.ics/.ids`: imágenes de prueba locales.

Una imagen ICS v1 son **dos archivos** con el mismo nombre: `.ics` (encabezado de texto) y `.ids` (píxeles). Ambos
deben estar juntos. En ICS v2 los datos van dentro del `.ics`.
