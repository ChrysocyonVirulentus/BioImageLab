# Migración: dónde quedó cada cosa y qué cambió

## Mapa viejo → nuevo
| Antes (`bioImageLab/nucleo/…`) | Ahora (`bioimagelab/…`) |
|---|---|
| `preprocesador/ filtrador/ realzador/ segmentador/ transformador/ cuantificador/ modelador/ analizador/` | `metodos/…` (idénticos; solo cambia la línea `from … import registrar_en`) |
| `monadas/Either_Result.py` | `nucleo/Either_Result.py` (corregido) |
| `controlador/Controlador_BioImagen.py` (`BioImagenData`) | `nucleo/Tipos_Dato.py` + `entrada_salida/Lectores.py` |
| `gestorLab/Registro_Metodos.py` | `nucleo/Registro_Metodos.py` (+ metadatos inferidos) |
| `controlador/Controlador_*.py` (8) + `Controlador_Base.py` | `motor/Aplicador.py` (+ `PoliticaDominio`) |
| `controlador/Estrategias_Aplicacion.py` | `motor/Estrategias_Aplicacion.py` |
| `gestorLab/Flujo_Trabajo.py`, `Gestor_Lab.py` | `motor/Grafo_Pipeline.py`, `motor/Ejecutor.py` |
| `gestorLab/Constructor_Flujo_Trabajo.py`, `Validar_Flujo_Trabajo.py` | `especificacion/Constructor.py`, `motor/Validacion.py` |
| `gestorLab/Operacion.py`, `Categoria_Operacion.py`, `Validacion_Operacion.py` | absorbidos por `Nodo`, `TipoDato` y `Validacion` |
| `analizador/plots/QC_Visualizacion.py` | `servicio/Control_Calidad.py` (orquesta, no es una función pura); imports reparados, **aún sin conectar** al nuevo motor |
| `*_backup.py`, `___init__.py`, `__initi__.py`, `output/`, rutas absolutas en `test.yaml` | eliminados / reparados |

## YAML
Compatible: `nombre_pipeline`, `etapas`, bloques, `split`, `merge`, `anchor`, `canal`, `tipo_aplicacion`, `params`.
Nuevo: `modo: estricto|suave|tiempo_real` (el viejo `modo_estricto: bool` se sigue leyendo), `dominio:` opcional,
`nombre:`, `entradas:`. `con_referencia` se acepta y equivale a `por_corte_espaciotemporal`.

## Cambios de comportamiento (revisalos)
1. **dtype**: al reinsertar un canal se promueve el dtype (antes `uint16` truncaba silenciosamente un resultado en [0,1]).
2. **`to_uint8` / `to_uint16`** sobre algunos canales devuelven una imagen con *solo* esos canales (un array 5D no mezcla
   dtypes); con `canal: null` se conservan todos. Los canales tienen nombre (`C3`) y `canal:` acepta nombre o índice.
3. **Máscaras binarias 0/255 → 0/1** al entrar a cuantificadores (varios exigen binaria 0/1; los segmentadores devuelven 0/255).
4. **Métodos con varias salidas** (wavelet, sobel…): el DAG sigue por la primera de igual shape y avisa (WARN) del descarte.
5. **`remuestreo`/`redimensionar`** pasan a "shape libre" (cambiar el tamaño es su objetivo).
6. Los cuantificadores ahora reciben **máscara real** (antes se pasaba por `metadata` y no llegaba al método).
7. Los parámetros de `__call__` (modo, angulo, por_region…) ahora son alcanzables desde `params:`.
8. Un método desconocido o un parámetro mal escrito se detecta **antes** de ejecutar, con sugerencia ("¿quisiste decir…?").

## Pendiente / límites conocidos
- **FIGURA (plots 300 dpi)**: las clases de `analizador/plots` y `exportacion` están copiadas pero **no integradas** como nodos
  del DAG todavía; las TABLA sí se persisten siempre (tsv/csv).
- **modelado** (14 clases con API fit/predict): listadas, marcadas no ejecutables hasta tener adaptador.
- **`.svs`**: lee un nivel reducido de la pirámide (≤4096 px por lado, RGB). Probado solo con una pirámide TIFF sintética;
  falta probar con un `.svs` real. El procesamiento por teselas del nivel 0 es trabajo futuro.
- `.ics/.ids`: lector nativo probado con tus archivos; otros bioformatos vía `bioio` (no probado aquí, requiere Java).
- 19 métodos fallan con parámetros por defecto por bugs/compatibilidad *dentro de las funciones* (imports faltantes,
  kwargs retirados de skimage…): detalle en `docs/SALUD_DEL_CATALOGO.md`. No se tocaron para respetar "conservar las funciones".
- 2 módulos no importan: `analizador/exportacion/bioimagenes.py`, `preprocesador/corrector/iluminacion/sombreado.py`.
- Métodos que exigen una PSF (richardson_lucy, tikhonov, wiener): necesitan una segunda imagen de entrada; sin origen en el DAG aún.
