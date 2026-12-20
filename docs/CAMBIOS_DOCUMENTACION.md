# Revisión de la documentación: qué cambió y qué quedó pendiente

Base: rama `api-frontend` (`9d061ca`), comparada con `main` (`a488398`). Ambas comparten el ancestro `fc8c3ab`.

## 1. Sobre los dos README
- Los archivos eran `README.md` (corto, 109 tests, refactor `bioimagelab/`) y `Readme.md` (largo, escrito para el proyecto anterior
  "BioPictureTools"). **Son idénticos en `main` y en `api-frontend`** (`git diff` vacío); lo que difiere entre ramas es el código de `api/`.
- Conviven dos archivos que solo se distinguen por mayúsculas: en Windows y macOS (sistemas de archivos que no distinguen mayúsculas) el
  *checkout* los pisa entre sí. Se unificaron en **un único `README.md`** y debe borrarse `Readme.md`.
- El `Readme.md` viejo describía una estructura que ya no existe: `nucleo/controlador/Controlador*.py`, `gestorLab/`, un `main.py` y un
  `RastreadorNucleos.py` (eliminado del repo), `output/output_example.png`, y la marcaba como "NO IMPLEMENTADO" en varias carpetas. Se reemplazó por el árbol real.
  Rescatado y actualizado: instalación (corregida en una segunda pasada: el Java de bioformatos lo descarga `cjdk`, no se instala ni depende de `JAVA_HOME`), los ocho pasos del análisis (ahora con su dominio YAML y carpeta), el diagrama de lectura de archivos.
- `README.md` anterior: se conservaron sus comandos y se completó con web, modos, salidas y árbol. Dato corregido: **135 pruebas** (133 pasan, 2 se omiten), no 109.

## 2. Diferencias entre `main` y `api-frontend` (todas en `bioimagelab/api/` y `tests/test_api.py`)
| | `main` | `api-frontend` |
|---|---|---|
| API | un solo `Esqueleto_Api.py` con todos los endpoints dentro de `crear_app()` | `Esqueleto_Api.py` solo arma la app; endpoints en `routers/` (`Router_Metodos`, `Router_Pipelines`, `Router_Ejecuciones`, `Router_Frontend`) |
| Soporte | — | `Configuracion_Api.py`, `Dependencias_Api.py`, `Utilidades_Api.py` |
| Frontend | `index.html` único (≈600 líneas) | `index.html` + `css/estilos.css` + 8 módulos en `js/` |
| Estilo/UX | — | tema "new wave 2007 / distópico", YAML más grande y adaptable a pantallas chicas, carga diferida (tablas y figuras) |
| Endpoints | los mismos | los mismos (12 rutas) |
| Tests | `test_api.py` con 22 pruebas | `test_api.py` con 26 pruebas |
Todo el resto del código es idéntico. El README unificado describe el estado de `api-frontend`; al fusionarla en `main` no hay que cambiarlo.

## 3. Archivos entregados
| Archivo | Acción |
|---|---|
| `README.md` | **reemplaza** al actual (fusión de `README.md` + `Readme.md`) |
| `Readme.md` | **borrar** |
| `scripts/configurar_entorno.sh` | nuevo — crea/configura el venv una vez (extras de pip + variables de caché de Java en `bin/activate`) |
| `docs/README.md` | nuevo — índice |
| `docs/INSTALACION.md`, `USO_CLI.md`, `USO_WEB.md`, `FORMATO_YAML.md`, `FUNCIONAMIENTO.md` | nuevos |
| `docs/CATALOGO_METODOS.md`, `docs/REFERENCIA_MODULOS.md` | nuevos (generados desde el registro y los docstrings) |
| `docs/ARQUITECTURA.md` | modificado — se agregó la sección "Capa web y CLI" |
| `docs/CAMBIOS_DOCUMENTACION.md` | nuevo — este archivo |
| `docs/tex/bioImageLab.tex` + `docs/tex/capitulos/*.tex` (+ `bioImageLab.pdf`) | nuevos; reemplazan a `documentacion/bioImageLab.tex` (esqueleto de 18 líneas, v0.0.1), que se puede borrar |
| `ESTILOS.md`, `GUIA_COLABORADORES.md`, `MIGRACION.md`, `MULTIESCALA.md`, `SALUD_DEL_CATALOGO.md` | **sin cambios** (siguen vigentes) |
No se modificó ningún archivo de código.

## 4. Hallazgos (no corregidos: son de código o configuración)
1. **`python-multipart` falta en el extra `[web]`** de `pyproject.toml`. Sin él, `uvicorn bioimagelab.api.Esqueleto_Api:app` falla al importar
   (`RuntimeError: Form data requires "python-multipart"`) y los tests de `test_api.py` no corren (al instalarlo, la suite pasa de 107+3 omitidas a 133+2). Se documenta
   `pip install python-multipart` como paso previo; la solución limpia es agregarlo a `web = [...]` (y a `dev` si hace falta).
2. **`requirements.txt` no incluye `fastapi`, `uvicorn` ni `python-multipart`** (ni `httpx`), aunque sí otras opcionales (`hdbscan`, `umap-learn`).
3. `pyproject.toml` declara `version = "0.2.0"`; el LaTeX viejo decía v0.0.1 y el README anterior no daba versión. Si se va a etiquetar v1.0, hay que subirla.
4. `.gitignore` ignora `pruebas/` y `salida/`, pero `pruebas/gusano_*.ics/.ids` están versionados (y `salida/ejemplo_basico/…` lo estuvo hasta uno de los últimos commits).
5. `segmentador/etiquetado/componentes_conectados.py` y `reetiquetado.py` existen **vacíos** (0 bytes); no están en el catálogo.
6. 7 métodos del catálogo no tienen docstring (el catálogo y `bioimagen ayuda` muestran "sin documentación"): `max_norm`, `min_max_norm`, `percentil_norm`, `zscore_norm`, `correccion_fondo_estimada`, `flat_field_estimado`, `rollingBall`.
7. 19 métodos están en el catálogo pero marcados no ejecutables en un pipeline (⛔ en `CATALOGO_METODOS.md`); 29 se omiten en la auditoría (necesitan tablas con columnas específicas, PSF o campos de desplazamiento).
8. Al importar los métodos de `modelado` sin `hdbscan`/`imbalanced-learn` se imprimen `UserWarning` en cada comando del CLI.
9. La API no tiene autenticación ni límite de tamaño de subida; `POST /ejecuciones` es síncrono (bloquea hasta terminar el lote).
10. Falta el DOI y un `CITATION.cff` (la licencia MIT está; no impone citar, así que la petición de citar a autores y laboratorio hoy es solo una cortesía en el README).

## 5. Cómo aplicarlo al repositorio
```bash
git checkout api-frontend
# copiar el contenido de la carpeta entregada encima de la raíz del repo, y luego:
git rm Readme.md documentacion/bioImageLab.tex
git add README.md docs
git commit -m "docs: README unificado (CLI y web), docs/ completo y manual LaTeX"
```
Después, fusionar `api-frontend` en `main` como de costumbre.

## 6. Cómo se verificó
Se clonó el repositorio, se instaló en un entorno limpio (`.[web,dev,multiescala]`), se ejecutó la suite completa (133 pasan, 2 se omiten), se probaron
los comandos documentados del CLI (`metodos`, `ayuda`, `autocompletar`, `validar`, `ejecutar --qc`, `construir`, `estilos exportar`) y el flujo web
(`/`, `/static`, `/metodos`, `/validar`, `/ejecuciones` con par `.ics/.ids`, historial, zip y el error 400 por `.ids` sin `.ics`). Los ejemplos de salida y de `log.txt`
son reales. El manual LaTeX compila (19 páginas); en el entorno de prueba no estaba `babel-spanish` para `pdflatex`, así que el PDF incluido
se generó con `xelatex` y el mismo contenido: con una instalación completa de TeX, `latexmk -pdf` funciona sin cambios.
