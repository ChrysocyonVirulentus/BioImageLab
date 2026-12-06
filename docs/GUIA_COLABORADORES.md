# Guía para colaboradores

## Agregar una función (lo más común)
1. Escribí la clase en `metodos/<dominio>/...` igual que las existentes: `nombre`, `__init__(params)`,
   `__call__(img, ...) -> ndarray` (o DataFrame para cuantificadores). **No importes nada del motor.**
2. Decorala: `@registrar_en("filtracion")` (dominios: normalizacion, correccion, filtracion, realzado, segmentacion,
   transformacion, cuantificacion, modelado, graficos).
3. Listo. El nombre de los parámetros de `__call__` decide los puertos:
   `img/img_procesada/marcador` → IMAGEN · `mascara/img_segmentada/semillas/marcadores` → MASCARA · `datos` → TABLA.
   Lo que no es flujo de datos (modo, sigma, angulo…) se escribe en el YAML bajo `params:`.
4. Comprobá: `bioimagen ayuda dominio/nombre` y `python herramientas/auditar_catalogo.py`.
   Si la inferencia no acierta: `@registrar_en("x", puertos={...}, salida=TipoDato.TABLA)`.
   Si exige uint8/uint16 y no debe castearse a float64: `@registrar_en("x", entrada_nativa=True)`.
   El docstring de la clase (1.ª línea) es lo que ve el usuario en `bioimagen metodos`.

## Agregar un formato de imagen
En `entrada_salida/Lectores.py`: clase con `extensiones` y `leer(ruta) -> BioImagenData` decorada con `@lector`.

## Agregar una estrategia de recorrido
Un miembro nuevo en `Aplicacion` (`motor/Estrategias_Aplicacion.py`) con sus `bloques(shape)`.

## Convenciones
- Docstring de cada módulo/clase/función con **ROL** y **SE CONECTA CON** (como en el resto del código).
- Nada lanza hacia afuera de un nodo: errores como `Err(ErrorPipeline(etapa, mensaje, nodo, contrato))`.
- Una dependencia solo puede apuntar hacia las capas de abajo (ver diagrama en ARQUITECTURA.md).
- `pytest` debe pasar; las pruebas usan imágenes sintéticas (incluso un ICS generado al vuelo).

## Cableado manual (uso avanzado)
Un paso puede fijar a mano de dónde sale un puerto: `entradas: {img: post_norm}` (anchor, bloque o nodo).

## Casos especiales del registro
- Salida que no es una imagen sino una **nube de puntos**: `@registrar_en("realzado", salida=TipoDato.TABLA)` y un atributo de clase
  `columnas_salida = ("x", "y", ...)`; el Aplicador devuelve una fila por punto (ver `LaplacianoCero`).
- Método que no puede correr en un pipeline todavía: `@registrar_en("x", no_ejecutable="motivo")` — queda en el catálogo y el validador
  explica por qué no se puede usar.
- **Gráficos**: clase con `__call__(data, estetica=None) -> Figure` y
  `@registrar_en("graficos", puertos={"data": TipoDato.TABLA}, salida=TipoDato.FIGURA)`. El parámetro `estetica` lo inyecta el motor
  (no se escribe en el YAML). Usá `estetica.paleta`, `estetica.fuentes`, `estetica.cmap("imagen")` en vez de colores fijos.
- **Correcciones** (`corrector/`): dominio `correccion`. Un ajuste de superficie (`ajuste_superficie.py`) solo ESTIMA el mapa; la
  corrección (dividir/restar) vive en `sombreado.py`. Si el método necesita un array por constructor no se puede pedir por YAML:
  ofrecé una variante con parámetros escalares (como `SombreadoPolinomial`).
- Antes de subir: `pytest` y `python herramientas/auditar_catalogo.py` (debe decir "fallan: 0").
