# Arquitectura

## Idea central
Cada función de `metodos/` es **agnóstica**: transforma un dato y nada más (no conoce canales, DAG, Either
ni YAML). Todo lo demás es orquestación y está en capas que dependen **solo hacia adentro**:

```
 cli/ · api/                     clientes finos (terminal / web)
   └─ servicio/                  FACHADA: compilar · ejecutar · batch · sesión tiempo real · log.txt
        ├─ especificacion/       YAML ⇄ PipelineSpec ⇄ Constructor  → GrafoPipeline
        ├─ motor/                Grafo · Validación (¿DAG ejecutable?) · Ejecutor · Aplicador · Estrategias
        ├─ entrada_salida/       Lectores por extensión (.ics/.ids, .svs, .tif, png…) · Escritores (tsv/csv/png)
        └─ nucleo/               Either/Ok/Err · TipoDato/BioImagenData · Registro con metadatos
 metodos/                        las 152 funciones (solo importan nucleo/Registro para decorarse)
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
