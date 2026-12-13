# BioImageLab (refactorización `bioimagelab/`)

Gestor de **pipelines de procesamiento de bioimágenes** al estilo Snakemake: funciones agnósticas que solo
transforman datos, encadenadas en un **DAG** (con split/merge inferidos), ejecutadas dentro de cajas **Either**
(`Ok`/`Err`), con salidas persistidas como **tablas tsv/csv** y un **log.txt** que dice qué falló, en qué
etapa y qué contrato se rompió.

```
pip install -e .[dev]            # + [svs] para .svs, [bioformatos], [web]
bioimagen metodos fft            # catálogo con prefijo (trie)
bioimagen ayuda "segmentacion/otsu"
bioimagen validar "ejemplos/pipeline_basico.yaml"
bioimagen ejecutar "ejemplos/pipeline_basico.yaml" --imagen "ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids" --modo estricto
bioimagen ejecutar "ejemplos/pipeline_multiescala.yaml" --imagen "ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids" --modo estricto
bioimagen ejecutar "ejemplos/pipeline_basico.yaml" --lista ejemplos/lista_imagenes.txt --modo suave
bioimagen construir --imagen "ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids" --guardar mi_pipeline.yaml   # tiempo real, Tab autocompleta
pytest                           # 109 tests <- Para testear
```

Tres modos: **estricto** (valida todo o no ejecuta nada) · **suave** (ejecuta lo posible e informa) ·
**tiempo real** (paso a paso; el YAML se escribe solo).

Documentación para colaboradores: `docs/ARQUITECTURA.md` (por qué esta estructura) ·
`docs/GUIA_COLABORADORES.md` (cómo agregar un método/lector/estrategia) · `docs/MIGRACION.md`
(viejo → nuevo, decisiones y cambios de comportamiento) · `docs/ESTILOS.md` (estilos de gráficos y exportación) · `docs/MULTIESCALA.md` (descomposiciones y su reconstrucción) ·
`docs/SALUD_DEL_CATALOGO.md` (auditoría automática).
