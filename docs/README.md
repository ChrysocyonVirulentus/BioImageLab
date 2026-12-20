# Documentación de BioImageLab

Punto de entrada a toda la documentación. El `README.md` de la raíz es la presentación breve (qué es, cómo se instala, árbol real
del repositorio, inicio rápido para **CLI** y **web**); acá está el detalle.

## Para usar el programa
| Documento | Contenido |
|---|---|
| [`INSTALACION.md`](INSTALACION.md) | requisitos, *extras* de pip, script de entorno (`scripts/configurar_entorno.sh`), Java/variables, verificación |
| [`USO_CLI.md`](USO_CLI.md) | todos los comandos de `bioimagen`, opciones, modo tiempo real (REPL) |
| [`USO_WEB.md`](USO_WEB.md) | arranque del servidor, frontend, endpoints de la API, módulos JS |
| [`FORMATO_YAML.md`](FORMATO_YAML.md) | claves del pipeline, pasos, split/merge, gráficos, QC, validaciones |
| [`ESTILOS.md`](ESTILOS.md) | presets de gráficos, flags, estilos propios, exportación a R/gnuplot/web |
| [`MULTIESCALA.md`](MULTIESCALA.md) | wavelets, pirámides y espacio-escala; `ResultadoMultiescala`; reconstrucción |
| [`CATALOGO_METODOS.md`](CATALOGO_METODOS.md) | los 196 métodos por dominio: entradas, salida, parámetros |

## Para entender cómo funciona
| Documento | Contenido |
|---|---|
| [`FUNCIONAMIENTO.md`](FUNCIONAMIENTO.md) | recorrido de una ejecución, tipos, Either, modos, salidas, lectores |
| [`ARQUITECTURA.md`](ARQUITECTURA.md) | capas, por qué esta estructura, capa web/CLI |
| [`REFERENCIA_MODULOS.md`](REFERENCIA_MODULOS.md) | rol y clases/funciones públicas de cada módulo (generado de los docstrings) |
| [`tex/bioImageLab.tex`](tex/bioImageLab.tex) | manual completo en LaTeX (compilar: `cd docs/tex && latexmk -pdf bioImageLab.tex`) |

## Para colaborar
| Documento | Contenido |
|---|---|
| [`GUIA_COLABORADORES.md`](GUIA_COLABORADORES.md) | agregar un método, lector, estrategia, estilo, multiescala; convenciones |
| [`MIGRACION.md`](MIGRACION.md) | de la estructura vieja a la nueva: decisiones y cambios de comportamiento |
| [`SALUD_DEL_CATALOGO.md`](SALUD_DEL_CATALOGO.md) | auditoría automática (`python herramientas/auditar_catalogo.py > docs/SALUD_DEL_CATALOGO.md`) |
| [`CAMBIOS_DOCUMENTACION.md`](CAMBIOS_DOCUMENTACION.md) | qué se actualizó en esta revisión y hallazgos pendientes |

## Qué se regenera y qué se escribe a mano
- **Se regenera** (no editar a mano): `CATALOGO_METODOS.md` (desde `cargar_metodos()`), `REFERENCIA_MODULOS.md` (desde los docstrings),
  `SALUD_DEL_CATALOGO.md` (desde `herramientas/auditar_catalogo.py`). Conviene volver a generarlos al agregar métodos o módulos.
- **Se escribe a mano:** el resto. La fuente de verdad es siempre el código: cada módulo documenta su *ROL* y *SE CONECTA CON* en su cabecera.
