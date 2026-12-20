# Referencia de módulos

Inventario de cada módulo de infraestructura (todo salvo `metodos/`, que se documenta en [`CATALOGO_METODOS.md`](CATALOGO_METODOS.md)):
su **rol** y sus clases y funciones públicas. Generado a partir de los docstrings del código; cada módulo del proyecto documenta
*ROL* y *SE CONECTA CON* en su propia cabecera — la fuente de verdad es el código.

Convención: `Clase.método` = método público; `función()` = función de módulo. Los nombres con `_` inicial son privados y no se listan.

## `nucleo/`

### `nucleo/Either_Result.py`

Es la única forma en que el pipeline comunica éxito o fallo. Ninguna función de `metodos/` ni del `motor/` lanza excepciones hacia afuera: toda excepción se captura en la frontera y se convierte en un `Err(ErrorPipeline)`.

- **`class ErrorPipeline`** — Error universal del pipeline: todas las capas se convierten a este.
  - `ErrorPipeline.con_contexto(nueva_etapa)` — Antepone una etapa: 'ejecucion -> lectura'. Conserva el rastro de dónde viene.
  - `ErrorPipeline.con_nodo(nodo, metodo)`
- **`class NivelLog`**
- **`class LogEvento`**
  - `LogEvento.to_dict()`
- **`class Either`** — Caja con un éxito de tipo T o un error de tipo E, más una bitácora que viaja con ella.
  - `Either.es_ok()`
  - `Either.es_err()`
  - `Either.map(f)`
  - `Either.bind(f)`
  - `Either.map_err(f)`
  - `Either.unwrap()`
  - `Either.unwrap_or(default)`
  - `Either.unwrap_or_else(f)`
  - `Either.bitacora()`
  - `Either.pipe()` — Aplica una secuencia de funciones puras, cortocircuitando en el primer Err.
  - `Either.log(evento)`
  - `Either.tap(f)` — Efecto secundario sin alterar el flujo (debug, métricas).
- **`class Ok`**
  - `Ok.value()`
  - `Ok.es_ok()`
  - `Ok.es_err()`
  - `Ok.map(f)`
  - `Ok.bind(f)`
  - `Ok.map_err(f)`
  - `Ok.unwrap()`
  - `Ok.unwrap_or(default)`
  - `Ok.unwrap_or_else(f)`
  - `Ok.agregar_log(mensaje, etapa, nivel)`
- **`class Err`**
  - `Err.error()`
  - `Err.es_ok()`
  - `Err.es_err()`
  - `Err.map(f)`
  - `Err.bind(f)`
  - `Err.map_err(f)`
  - `Err.unwrap()`
  - `Err.unwrap_or(default)`
  - `Err.unwrap_or_else(f)`
  - `Err.agregar_log(mensaje, etapa, nivel)`
- **`intentar(f)`** — Envuelve `f` para que nunca lance: devuelve Ok(valor) o Err(ErrorPipeline). Es LA frontera entre el mundo con excepciones (numpy, scipy...) y el mundo Either.
- **`combinar(entradas, f)`** — Combina varias cajas en una (la operación MERGE del DAG).
- **`secuenciar(cajas)`** — [Either a] → Either [a]. Falla en la primera Err (semántica estricta).
- **`particionar(cajas)`** — [Either a] → ([a], [error]). Semántica de BATCH: una imagen que falla no frena a las demás.
- **`result_do(func)`** — Simula la do-notation de Haskell con generadores (cortocircuita en el primer Err).

### `nucleo/Multiescala.py`

Wavelets, pirámide laplaciana, espacio-escala gaussiano (diferencias de gaussianas)... producen una misma cosa: una APROXIMACIÓN gruesa más DETALLES por escala. Cada biblioteca los devuelve a su manera (listas de tuplas, listas de niveles de distinto tamaño...). `ResultadoMultiescala` los unifica para que los pasos que vienen después (filtros, realzadores, transformaciones, cuantificadores) no necesiten saber de qué …

- **`class Descomposicion2D`** — Aproximación (2D) y detalles por escala (de la fina a la gruesa; cada escala = tupla de bandas 2D).
- **`registrar_familia(nombre)`** — Decorador: registra cómo se reconstruye un corte 2D de la familia `nombre` (lo usa `ResultadoMultiescala.reconstruir`).
- **`familias_registradas()`**
- **`class ResultadoMultiescala`** — Descomposición multiescala homologada de un volumen (ver el docstring del módulo para las convenciones).
  - `ResultadoMultiescala.forma()` — (T, Z, C) de la imagen descompuesta.
  - `ResultadoMultiescala.nombres_bandas()`
  - `ResultadoMultiescala.familia()`
  - `ResultadoMultiescala.iterar()` — Recorre todos los coeficientes de detalle como (escala 1..N con 1 = fina, banda, array).
  - `ResultadoMultiescala.banda_de_ruido()` — La banda que mejor estima el ruido: la última (diagonal en wavelets) de la escala más fina.
  - `ResultadoMultiescala.validar_escalas(escalas)` — Traduce `escalas` (1 = fina … N = gruesa; None = todas) a una lista validada.
  - `ResultadoMultiescala.validar_bandas(bandas)`
  - `ResultadoMultiescala.mapear_detalles(f, operacion)` — Aplica `f(banda, escala, nombre_banda)` a cada banda de detalle y devuelve la descomposición resultante.
  - `ResultadoMultiescala.reemplazar(aproximacion, detalles, operacion)` — Copia con la aproximación/detalles cambiados. `operacion` se agrega al `historial` (trazabilidad).
  - `ResultadoMultiescala.desde_cortes(cortes, T, Z, metodo, metadatos)` — Apila las descomposiciones 2D de cada (t, z) en arrays [T,Z,1,h,w] (el eje de canal tiene tamaño 1).
  - `ResultadoMultiescala.apilar_canales(partes, origen, canales)` — Une descomposiciones de varios canales (cada una con C=1) en una con C=len(partes) y guarda el contexto (nombres de cana
  - `ResultadoMultiescala.reconstruir()` — Reconstruye la imagen [T,Z,C,Y,X] (float64) con el reconstructor de la familia. Sin operaciones intermedias la reconstru
  - `ResultadoMultiescala.describir()`
### `nucleo/Registro_Metodos.py`

Reemplaza a gestorLab/Registro_Metodos.py + los 8 controladores por métodos. Cada clase de `metodos/` se registra con `@registrar_en("dominio")` (igual que antes: las funciones NO cambian) y el registro INFIERE por introspección, sin tocar la clase:

- **`class Puerto`**
- **`class ParametroInit`**
  - `ParametroInit.requerido()`
- **`class MetadatosMetodo`**
  - `MetadatosMetodo.clave()`
- **`class ErrorRegistro`** — Método o dominio inexistente / ambiguo (el mensaje incluye sugerencias).
- **`class RegistroMetodos`** — Singleton ligero: dominio → nombre → MetadatosMetodo.
  - `RegistroMetodos.registrar(dominio, clase, puertos, salida, entrada_nativa, no_ejecutable, defaults_provisorios, entradas_distintas, aplicacion_por_defecto)`
  - `RegistroMetodos.dominios()`
  - `RegistroMetodos.listar(dominio)`
  - `RegistroMetodos.todos()`
  - `RegistroMetodos.metadatos(dominio, nombre)`
  - `RegistroMetodos.obtener(dominio, nombre)` — Compatibilidad con la API anterior: devuelve la clase.
  - `RegistroMetodos.resolver(nombre, dominio)` — Busca por nombre; si no se da dominio, exige que el nombre sea único en todo el catálogo.
- **`registrar_en(dominio)`** — Decorador de clase. Uso idéntico al anterior:
- **`cargar_metodos()`** — Importa todos los módulos de `bioimagelab.metodos` para que se auto-registren. Un módulo roto NO tira abajo el catálogo: se anota en `fallos_importacion` y el C

### `nucleo/Tipos_Dato.py`

Define el vocabulario de contratos del pipeline. Cada puerto de entrada y cada salida de un nodo declara un `TipoDato`; el validador (motor/Validacion.py) comprueba que lo que entrega un nodo es compatible con lo que espera el siguiente.

- **`class TipoDato`** — Tipos de dato de las aristas del DAG.
- **`es_compatible(esperado, recibido)`** — ¿Puede un valor de tipo `recibido` entrar a un puerto que espera `esperado`?
- **`class Dimensiones`**
  - `Dimensiones.shape()`
  - `Dimensiones.total_cortes()`
- **`class BioImagenData`** — Estructura unificada para cualquier imagen (estándar, bioformato o histología). `datos` siempre es 5D con orden [T, Z, C, Y, X] (convención heredada del proyect
  - `BioImagenData.desde_array(datos, canales, ruta_origen, rol)` — Construye desde un array 5D [T,Z,C,Y,X] (útil en tests y lectores).
  - `BioImagenData.volumen(canal, nativo)` — Canal [T,Z,Y,X]: lo que ven los métodos (agnósticos del 5D). Por defecto float64; con `nativo=True` conserva el dtype (l
  - `BioImagenData.con_canal(canal, resultado, rol)` — Devuelve una copia con `canal` reemplazado por `resultado` [T,Z,Y,X].
  - `BioImagenData.solo_canal(canal, resultado, rol)` — Salida de un solo canal (típico de una máscara): shape [T,Z,1,Y,X].

## `especificacion/`

### `especificacion/Constructor.py`

Recorre la especificación y arma el DAG. Es donde se INFIEREN los split y merge: cada método declara sus puertos (img, mascara, img_segmentada, ...) y el constructor los cablea con el productor más reciente de ese TIPO en la rama actual (el "entorno"):

- **`class Constructor`**
  - `Constructor.construir(spec)`
### `especificacion/Especificacion_Pipeline.py`

Dataclasses inmutables, sin lógica de ejecución. Son el punto de encuentro de las tres formas de definir un pipeline, que producen exactamente el mismo objeto:

- **`class PasoSpec`** — Una operación pedida por el usuario.
- **`class BloqueSpec`** — Un grupo de pasos con una etiqueta legible (preprocesamiento, filtracion, ...). La etiqueta es además un checkpoint automático: apunta al último nodo del bloque
- **`class SplitSpec`** — Rama paralela que parte del checkpoint `desde`. No avanza la rama principal.
- **`class MergeSpec`** — Declaración EXPLÍCITA de unión imagen + máscara (opcional: los puertos ya la infieren).
- **`class PipelineSpec`**
  - `PipelineSpec.con_paso(paso, etiqueta)` — Agrega un paso al final (en un bloque propio salvo que el último bloque tenga la misma etiqueta).
  - `PipelineSpec.sin_ultimo_paso()`
### `especificacion/Yaml_Pipeline.py`

`leer_yaml` / `desde_dict` : YAML → PipelineSpec (con errores de estructura como Err, no excepciones) `escribir_yaml` / `a_dict` : PipelineSpec → YAML (el que se comparte con otros usuarios)

- **`desde_dict(d)`**
- **`leer_yaml(fuente)`** — `fuente` es una ruta a un .yaml o el texto YAML mismo.
- **`a_dict(spec)`**
- **`escribir_yaml(spec, ruta)`**
## `motor/`

### `motor/Aplicador.py`

Reemplaza a los 8 `Controlador_*` (≈5.200 líneas, ~170 métodos `crear_*` que repetían lo que el registro ya sabe). Dado el metadato de un método (puertos, salida) y sus parámetros, construye un OPERADOR: Mapping[puerto → dato] → Resultado[dato, ErrorPipeline].

- **`class PoliticaDominio`** — Diferencias reales entre dominios, declaradas como datos y no como subclases.
- **`separar_parametros(meta, params)`** — Reparte `params:` entre el constructor y las opciones de llamada. Un nombre desconocido es un error de contrato (lo detecta el validador antes de ejecutar; acá 
- **`crear_operador(meta)`** — Construye el operador de un nodo-método. Se llama UNA vez al compilar; el operador devuelto se ejecuta una vez por imagen (en batch, N veces).

### `motor/Ejecutor.py`

Para cada nodo: junta las cajas de sus padres con `combinar` (si algún padre es Err, el nodo NO se ejecuta y hereda el fallo con la lista de dependencias rotas) y, si todas son Ok, llama al operador del Aplicador. El resultado de CADA nodo queda en `ResultadoEjecucion.cajas[id]`: de ahí salen las tablas a persistir y el log.txt.

- **`class ResultadoEjecucion`** — Todo lo que pasó al ejecutar un pipeline sobre UNA imagen.
  - `ResultadoEjecucion.tablas()` — Los DataFrames producidos (lo más importante: se persisten en csv/tsv).
  - `ResultadoEjecucion.errores()`
  - `ResultadoEjecucion.figuras()` — Las figuras de matplotlib producidas por nodos de gráficos (se persisten con el estilo elegido).
  - `ResultadoEjecucion.ok()`
- **`class Ejecutor`**
  - `Ejecutor.ejecutar(grafo, imagen, modo, cache, estilo)`
### `motor/Estrategias_Aplicacion.py`

Un método agnóstico sabe transformar un bloque (normalmente un corte 2D). La estrategia decide QUÉ bloques se le entregan: todo el volumen, cada plano Z, cada instante T, cada corte (t,z)...

- **`class Aplicacion`**
  - `Aplicacion.desde_texto(texto, por_defecto)`
  - `Aplicacion.bloques(shape)` — Genera los índices (para numpy) de cada bloque de un volumen [T,Z,Y,X].

### `motor/Grafo_Pipeline.py`

Estructura de datos pura (sin ejecución, sin I/O). Un pipeline compilado ES un `GrafoPipeline`.

- **`class TipoNodo`**
- **`class Nodo`** — Una operación del DAG. `puertos` y `salida` son None si el método no pudo resolverse al compilar (modo suave: el nodo existe, queda marcado con `error_compilaci
  - `Nodo.clave_metodo()`
  - `Nodo.definicion()` — Lo que define el resultado del nodo (sin el id): base de la huella para cachear.
- **`class Arista`**
- **`class GrafoPipeline`** — DAG mutable durante la construcción; se trata como inmutable una vez compilado.
  - `GrafoPipeline.agregar_nodo(nodo)`
  - `GrafoPipeline.conectar(origen, destino, puerto)`
  - `GrafoPipeline.entradas_de(id_)`
  - `GrafoPipeline.salidas_de(id_)`
  - `GrafoPipeline.splits()` — Nodos cuya salida alimenta a ≥2 destinos distintos (bifurcaciones).
  - `GrafoPipeline.merges()` — Nodos que reciben datos por ≥2 puertos (uniones).
  - `GrafoPipeline.ancestros(id_)`
  - `GrafoPipeline.orden_topologico()` — Algoritmo de Kahn. Si hay un ciclo, el Err nombra los nodos que lo forman (no es un DAG).
  - `GrafoPipeline.huella(id_, _memo)` — Hash de Merkle del nodo: depende de su definición Y de la huella de sus ancestros directos. Si cambia un parámetro aguas
  - `GrafoPipeline.resumen()` — Texto legible del DAG (para el CLI y la bitácora).

### `motor/Modos.py`

Modos.py — Los tres modos de ejecución (CLI y futura web).

- **`class ModoEjecucion`**
  - `ModoEjecucion.desde_texto(texto)`
### `motor/Validacion.py`

Antes de tocar una sola imagen se comprueba: 1. que el grafo sea acíclico (DAG); 2. que cada método exista y sea ejecutable; 3. que los `params:` sean válidos (nombres conocidos, obligatorios presentes); 4. que cada puerto de cada nodo tenga origen y que el TIPO del origen sea compatible (el "contrato": un cuantificador exige MASCARA, no IMAGEN); 5. avisos: ramas sin salida útil, estrategia de aplicación inválida.

- **`class Severidad`**
- **`class Diagnostico`**
  - `Diagnostico.a_error()`
- **`validar(grafo, registro)`**
## `entrada_salida/`

### `entrada_salida/Escritores.py`

Los DataFrames (TABLA) son lo más importante que produce un pipeline: un .tsv/.csv que el usuario puede volver a graficar en otro software. Las figuras se guardan a 300 dpi (png/svg).

- **`guardar_tabla(df, ruta_sin_extension, formato)`**
- **`guardar_figura(fig, ruta_sin_extension, formatos, dpi)`** — Guarda `fig` en cada formato pedido (png, jpg, svg, pdf) con el `dpi` indicado. Conserva los colores de fondo del estilo con el que se creó la figura. svg y pdf

### `entrada_salida/Lectores.py`

Un lector por familia de formato, registrados por extensión. Agregar un formato nuevo = escribir una clase con `extensiones` y `leer`, y decorarla con `@lector`. Ningún otro archivo cambia.

- **`class Lector`**
  - `Lector.leer(ruta)`
- **`lector(clase)`** — Decorador de clase: instancia y registra el lector para cada una de sus extensiones.
- **`extensiones_soportadas()`**
- **`leer_imagen(ruta)`**
- **`class LectorICS`** — ICS v1 = `.ics` (texto) + `.ids` (binario crudo). ICS v2 = datos dentro del `.ics` tras la línea `end`. Se interpretan: layout.order, layout.sizes, layout.signi
  - `LectorICS.leer(ruta)`
- **`class LectorSVS`**
  - `LectorSVS.leer(ruta)`
- **`class LectorTiff`**
  - `LectorTiff.leer(ruta)`
- **`class LectorEstandar`**
  - `LectorEstandar.leer(ruta)`
- **`class LectorBioIO`** — Fallback para bioformatos (.czi, .lif, .nd2, .oib...) si `bioio` está instalado.
  - `LectorBioIO.leer(ruta)`
### `entrada_salida/Tablas.py`

Las TABLAS que produce un pipeline se guardan como .tsv/.csv. Este módulo las vuelve a leer como DataFrame, de modo que los gráficos puedan pedirse DESPUÉS de ejecutar uno o varios pipelines, sin recalcular nada (CLI: `bioimagen graficar`; web: un endpoint equivalente).

- **`leer_tabla(ruta)`** — Lee un .tsv/.csv como DataFrame. Un archivo inexistente o ilegible es un Err, no una excepción.

## `estetica/`

### `estetica/Estilo_Grafico.py`

Un `EstiloGrafico` describe cómo se ve una figura: colores de fondo/texto/ejes/rejilla, paleta, fuentes (familia y tamaños de título, subtítulo, ejes, ticks, leyenda), layout (tamaño, dpi), líneas, estilo de ejes y colormap de imágenes. Es una estructura de datos pura e inmutable que:

- **`resolver_cmap(nombre)`** — Devuelve un nombre de colormap que matplotlib conoce. Además de los nombres de matplotlib ("viridis", "magma"...), acepta degradés propios escritos como "gradie
- **`class Colores`** — Colores estructurales de la figura (no los de los datos: esos están en PaletaColores).
- **`class PaletaColores`** — Colores de los datos: categóricos y mapas continuos.
  - `PaletaColores.color_etiqueta(idx)`
  - `PaletaColores.ciclo()` — Orden de colores para series: primarios primero, luego los categóricos.
- **`class Fuentes`** — Tipografía. `familia` puede ser genérica (serif, sans-serif, monospace) o un nombre concreto; `alternativas` se prueban en orden si la primera no está instalada
  - `Fuentes.lista_familias()`
- **`class Layout`**
- **`class EstiloLinea`**
- **`class Ejes`**
- **`class ImagenEstilo`**
- **`class EstiloGrafico`**
  - `EstiloGrafico.estilo_mascara_alpha()`
  - `EstiloGrafico.estilo_overlay_linewidth()`
  - `EstiloGrafico.figsize(tipo)`
  - `EstiloGrafico.color(idx, nombre)`
  - `EstiloGrafico.cmap(tipo)`
  - `EstiloGrafico.con_tema(tema)`
  - `EstiloGrafico.con_paleta(paleta)`
  - `EstiloGrafico.con_fuentes(fuentes)`
  - `EstiloGrafico.con_layout(layout)`
  - `EstiloGrafico.aplicar_tema()` — Aplica el estilo a matplotlib de forma global (efecto lateral, como antes).
  - `EstiloGrafico.contexto()` — Context manager de matplotlib: el estilo vale solo dentro del `with` (sin efecto global).
  - `EstiloGrafico.a_dict()`
  - `EstiloGrafico.desde_dict(d)` — Acepta JSON parcial: lo que falte toma el valor por defecto. Una clave desconocida es un error.
  - `EstiloGrafico.a_json()`
  - `EstiloGrafico.guardar_json(ruta)`
  - `EstiloGrafico.cargar_json(ruta)`
  - `EstiloGrafico.con_overrides()` — Devuelve un estilo nuevo con los cambios aplicados. Acepta ALIAS amigables y claves con punto:

### `estetica/Exportadores_Estilo.py`

Un estilo se define UNA vez (JSON) y se usa en:

- **`a_rcparams(e)`**
- **`a_mplstyle(e)`** — Contenido de un archivo .mplstyle (usable con `plt.style.use('ruta.mplstyle')`).
- **`a_seaborn(e)`** — Argumentos de `sns.set_theme(**...)`: paleta categórica + los mismos rcParams.
- **`a_seaborn_py(e)`**
- **`a_ggplot_r(e)`**
- **`a_gnuplot(e, terminal)`** — Preámbulo gnuplot. `terminal`: pngcairo | svg | pdfcairo. El `set output` lo agrega quien lo use.
- **`a_css(e)`**
- **`a_web(e)`** — Temas listos para bibliotecas JS (Plotly, ECharts, Chart.js) + las variables CSS, en un JSON.
- **`a_web_json(e)`**
### `estetica/Registro_Estilos.py`

Resuelve una REFERENCIA a un `EstiloGrafico`. Una referencia puede ser: - el nombre de un preset del paquete ("matrix", "luxury_minimal_neon", "otonal", "iwanttopublish", ...) - el nombre de un estilo guardado por el usuario (carpeta del usuario, ver `carpeta_usuario`) - la ruta a un archivo .json - un dict (p. ej. un bloque `estilo:` incrustado en el YAML del pipeline) o un EstiloGrafico

- **`class InfoEstilo`**
- **`carpeta_usuario()`**
- **`listar_estilos()`**
- **`cargar_estilo(ref)`** — Resuelve una referencia (ver docstring del módulo). Nunca lanza: devuelve Ok/Err.
- **`guardar_estilo(estilo, nombre, ruta)`** — Guarda como JSON: en `ruta` si se da, o en la carpeta del usuario con ese `nombre`.
- **`exportar_estilo(estilo, formato, terminal)`** — Texto del estilo traducido a `formato` (ver FORMATOS_EXPORTACION).

## `servicio/`

### `servicio/Bitacora.py`

Convierte lo que pasó en cada nodo en un texto legible (PC o web) que responde, para cada fallo: QUÉ falló (mensaje) · EN QUÉ etapa/nodo · QUÉ contrato se rompió. La fuente de verdad son los `Err(ErrorPipeline)` y las bitácoras (`LogEvento`) que viajan dentro de cada caja; acá no se re-calcula nada.

- **`redactar(res, nombre_pipeline, ruta_imagen, archivos)`**
- **`redactar_error_lectura(e, nombre_pipeline, ruta_imagen)`**
### `servicio/Control_Calidad.py`

Toma el resultado de ejecutar un pipeline (las cajas Either de cada nodo) y produce:

- **`class ConfigQC`** — activar : si False, no se genera QC. canal : canal a mostrar (índice o nombre). None = el canal del primer paso del pipeline. t, z : instante y plano mostrados 
  - `ConfigQC.desde_dict(d)`
- **`class ResultadoQC`**
- **`generar_qc(res, cfg, estilo)`** — Construye los paneles y la tabla de QC. Un fallo (p. ej. sin pasos ejecutados) es un Err con el motivo.
- **`guardar_qc(qc, destino, formatos, dpi, formato_tabla)`** — Escribe `qc_pasos.tsv` y `qc_pasos_N.<formato>` en `destino`; cierra las figuras.

### `servicio/Servicio_Pipeline.py`

Reúne todo el recorrido en operaciones de alto nivel, devolviendo siempre objetos serializables o Resultados (nunca imprime, nunca llama a sys.exit): por eso sirve igual para una terminal, un notebook o una API HTTP.

- **`class ResultadoImagen`** — Resultado de procesar UNA imagen (serializable con `a_dict`).
  - `ResultadoImagen.a_dict()`
- **`class ServicioPipeline`**
  - `ServicioPipeline.catalogo(dominio)`
  - `ServicioPipeline.documentar(nombre, dominio)`
  - `ServicioPipeline.compilar(spec)`
  - `ServicioPipeline.ejecutar(spec, ruta_imagen, modo, dir_salida, estilo, formatos_figura, dpi, qc)` — `qc`: True / dict / ConfigQC para generar el control de calidad visual (por defecto: lo que diga el YAML).
  - `ServicioPipeline.ejecutar_batch(spec, imagenes, modo, dir_salida)` — Semántica de batch (la mónada List): cada imagen es independiente; se acumulan TODOS los resultados.
  - `ServicioPipeline.graficar(tabla, tipo, params, estilo, formatos, dpi, dir_salida, nombre)` — Grafica una TABLA ya persistida (.tsv/.csv) o un DataFrame con un método del dominio `graficos`, sin re-ejecutar ningún 
  - `ServicioPipeline.leer_lista_imagenes(archivo, base)` — Archivo de texto con una imagen por línea (# comentarios y líneas vacías se ignoran).

### `servicio/Sesion_Interactiva.py`

No se conoce la estructura final: cada `agregar(paso)` (1) añade el paso a la especificación, (2) recompila el DAG, (3) lo valida y (4) ejecuta SOLO lo nuevo (las cajas ya calculadas se reusan por huella de Merkle: si no cambió un nodo ni sus ancestros, no se recalcula).

- **`class SesionInteractiva`**
  - `SesionInteractiva.agregar(paso, etiqueta)` — Devuelve [] si el paso se aceptó; si no, la lista de errores (y el paso se descarta).
  - `SesionInteractiva.deshacer()`
  - `SesionInteractiva.cambiar_param(nodo, clave, valor)` — Modifica un parámetro de un paso ya existente (por id de nodo) y re-ejecuta lo afectado.
  - `SesionInteractiva.yaml()`
  - `SesionInteractiva.guardar(ruta)`
  - `SesionInteractiva.resumen()`
## `cli/`

### `cli/Aplicacion_Cli.py`

Solo traduce argumentos → llamadas al servicio y resultados → texto. No contiene lógica de negocio: la futura web consumirá las mismas funciones del servicio.

- **`formatear_ayuda(m)`**
- **`cmd_metodos(a, srv, out)`**
- **`cmd_ayuda(a, srv, out)`**
- **`cmd_autocompletar(a, srv, out)`**
- **`cmd_validar(a, srv, out)`**
- **`cmd_ejecutar(a, srv, out)`**
- **`cmd_graficar(a, srv, out)`** — Gráficos a partir de tablas YA persistidas: no re-ejecuta ningún pipeline.
- **`cmd_estilos(a, srv, out)`**
- **`cmd_construir(a, srv, out, entrada)`** — REPL de tiempo real: cada línea agrega un paso, lo ejecuta y muestra el resultado.
- **`crear_parser()`**
- **`main(argv, out)`**
### `cli/Trie_Prefijos.py`

Estructura de datos pura y genérica: guarda cadenas (con un valor asociado opcional) y responde en O(L) —L = largo del prefijo— a "¿qué palabras empiezan con...?". No sabe nada de bioimágenes.

- **`class NodoTrie`** — Un carácter del árbol. `hijos` mapea carácter → NodoTrie; `es_fin` marca fin de palabra.
- **`class TriePrefijos`**
  - `TriePrefijos.insertar(palabra, valor)`
  - `TriePrefijos.eliminar(palabra)`
  - `TriePrefijos.buscar(palabra)`
  - `TriePrefijos.con_prefijo(prefijo, limite)`
  - `TriePrefijos.prefijo_comun(prefijo)` — Extiende `prefijo` mientras el camino no se bifurque ni termine una palabra (lo que hace Tab).
- **`class IndiceCatalogo`** — Trie del catálogo: claves `dominio/metodo`, `metodo` (si es único) y `dominio/`.
  - `IndiceCatalogo.completar(prefijo, limite)`
  - `IndiceCatalogo.metodos(prefijo, limite)` — Métodos (sin duplicar el alias corto) cuyo `dominio/metodo` o nombre empieza con `prefijo`.

## `api/`

### `api/Configuracion_Api.py`

Configuracion_Api.py — Las carpetas que usa la API, en un solo lugar.

### `api/Dependencias_Api.py`

Dependencias_Api.py — El servicio y el índice del catálogo, creados UNA sola vez y compartidos por los routers.

- **`obtener_servicio()`**
- **`obtener_indice()`**
### `api/Esqueleto_Api.py`

Arma la app y le suma los routers; no tiene endpoints propios. Cada endpoint es una llamada al servicio + serialización a JSON; por eso el frontend web puede ser estático (HTML/JS) y desplegarse con `uvicorn bioimagelab.api.Esqueleto_Api:app`.

- **`crear_app()`**
### `api/Utilidades_Api.py`

Utilidades_Api.py — Funciones puras que usan los routers (no dependen de FastAPI).

- **`metodo_a_dict(m)`**
- **`ids_sin_ics(nombres)`** — Los .ids que llegaron sin su .ics (mismo nombre): el lector no puede abrirlos sin el encabezado.
- **`ics_sin_ids(nombres)`** — El espejo de ids_sin_ics: los .ics que llegaron sin su .ids (el encabezado sin los píxeles).
- **`elegir_imagen_principal(rutas)`** — De los archivos subidos, cuál se le pasa al lector: el .ics si vino el par .ics/.ids; si no, el primero.
- **`imagenes_principales(rutas)`** — Una ruta por IMAGEN: los .ids no cuentan (son la mitad de datos de su .ics, que el lector encuentra solo, al lado). Así [a.ics, a.ids, b.tif] son 2 imágenes: a.
- **`url_de(ruta, id_ejecucion, carpeta)`** — Ruta en disco → {nombre, url de descarga}, relativa a la carpeta de la ejecución.
- **`resultado_a_dict(res, id_ejecucion, carpeta)`** — `a_dict()` del servicio + URLs de descarga relativas a la carpeta de la ejecución.
- **`combinar_tablas(resultados, destino)`** — Batch: junta las tablas del mismo nombre de todas las imágenes en una sola, con una columna `imagen` adelante. Ej.: 3 imágenes con cuantificacion_area.tsv → un 

### `api/routers/Router_Ejecuciones.py`

Router_Ejecuciones.py — Ejecutar pipelines, historial y descargas.

- **`ejecutar(yaml, archivos)`**
- **`historial()`**
- **`ver_ejecucion(id_ejecucion)`**
- **`borrar_ejecucion(id_ejecucion)`**
- **`descargar(id_ejecucion, ruta)`**
- **`descargar_zip(id_ejecucion)`**
### `api/routers/Router_Frontend.py`

Router_Frontend.py — La página web.

- **`inicio()`**
### `api/routers/Router_Metodos.py`

Router_Metodos.py — El catálogo de métodos.

- **`metodos(prefijo, dominio)`**
- **`metodo(dominio, nombre)`**
### `api/routers/Router_Pipelines.py`

Router_Pipelines.py — Armar y validar pipelines (sin ejecutarlos).

- **`validar(cuerpo)`**
- **`yaml_desde_pasos(cuerpo)`**
- **`ejemplos()`**