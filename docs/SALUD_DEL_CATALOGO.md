# Salud del catálogo (auditoría automática)

Total: 196 métodos · ejecutan OK: **167** · fallan: **0** · omitidos: 29

## Fallan con parámetros por defecto sobre datos sintéticos

Ninguno.

## Omitidos (no son fallos)

| método | motivo |
|---|---|
| `cuantificacion/correlaciones` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `cuantificacion/distribuciones` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `cuantificacion/estadisticos_descriptivos` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `graficos/biplot_pca` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `graficos/cluster_map` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `graficos/curva_roc` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `graficos/importancia_features` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `graficos/matriz_confusion` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `graficos/overlay_mascara` | recibe la máscara por constructor (mascara_datos): falta un puerto de entrada para la máscara |
| `graficos/separabilidad_clases` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `graficos/umap_scatter` | entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica) |
| `modelado/dbscan` | no se pudo inferir ningún puerto de entrada |
| `modelado/evaluador_clasificacion` | no se pudo inferir ningún puerto de entrada |
| `modelado/evaluador_clustering` | no se pudo inferir ningún puerto de entrada |
| `modelado/hdbscan` | no se pudo inferir ningún puerto de entrada |
| `modelado/kmeans` | no se pudo inferir ningún puerto de entrada |
| `modelado/logistic_regression` | no se pudo inferir ningún puerto de entrada |
| `modelado/manejador_desbalanceo` | no se pudo inferir ningún puerto de entrada |
| `modelado/pca` | no se pudo inferir ningún puerto de entrada |
| `modelado/random_forest` | no se pudo inferir ningún puerto de entrada |
| `modelado/selector_k` | no se pudo inferir ningún puerto de entrada |
| `modelado/svm` | no se pudo inferir ningún puerto de entrada |
| `modelado/tsne` | no se pudo inferir ningún puerto de entrada |
| `modelado/umap` | no se pudo inferir ningún puerto de entrada |
| `modelado/validador_cruzado` | no se pudo inferir ningún puerto de entrada |
| `realzado/richardson_lucy` | requiere entradas tipo array sin origen en el DAG todavía: ['psf'] |
| `realzado/tikhonov` | requiere entradas tipo array sin origen en el DAG todavía: ['psf'] |
| `realzado/wiener` | requiere entradas tipo array sin origen en el DAG todavía: ['psf'] |
| `transformacion/deformar` | requiere campos de desplazamiento o puntos de control (arrays) sin origen en el DAG todavía |

## Módulos que no se pudieron importar

Ninguno.
