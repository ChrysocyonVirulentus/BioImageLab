# Instalación

## 1. Requisitos
- Python **≥ 3.10** (`pyproject.toml`: `requires-python = ">=3.10"`).
- Linux, macOS o Windows. Java **solo** si leés bioformatos propietarios (ver 4).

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
| `pip install -e .[bioformatos]` | `bioio`, `bioio-bioformats` → `.czi`, `.lif`, `.nd2`, `.oib`, `.oif`, `.lsm` (**requiere Java**) |
| `pip install -e .[dev]` | `pytest`, `httpx` (para los tests de la API) |

Se pueden combinar: `pip install -e ".[web,dev,multiescala,svs]" python-multipart`.

> **`python-multipart` (web).** FastAPI lo exige para recibir archivos y formularios (`POST /ejecuciones`). El extra `[web]`
> de `pyproject.toml` no lo incluye todavía: sin él, `uvicorn bioimagelab.api.Esqueleto_Api:app` falla al importar con
> `RuntimeError: Form data requires "python-multipart"`, y los tests de `tests/test_api.py` no corren.

> `requirements.txt` es un *freeze* completo del entorno de desarrollo (incluye también `hdbscan`, `umap-learn`,
> `imbalanced-learn`, `dask`, etc.; **no** incluye `fastapi`, `uvicorn` ni `python-multipart`). Sirve para reproducir ese entorno exacto con `pip install -r requirements.txt`,
> pero para trabajar alcanza con los *extras* de la tabla. Los métodos de `modelado` que dependen de `hdbscan`,
> `umap-learn` o `imbalanced-learn` avisan con un `UserWarning` si esos paquetes faltan.

## 4. Java (solo para bioformatos)
Los formatos `.ics/.ids`, `.tif/.tiff`, `.png/.jpg/.bmp` y `.svs` se leen **sin Java**. Para `.czi`, `.lif`, `.nd2`…
`bioio-bioformats` usa una JVM:

```bash
readlink -f $(which java)                      # ver qué Java se está usando / dónde está
# En ~/.bashrc (o ~/.zshrc):
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
export PATH=$JAVA_HOME/bin:$PATH
source ~/.bashrc                               # recargar (o source ~/.zshrc)
```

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
