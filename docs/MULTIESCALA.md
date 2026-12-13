# Multiescala

Wavelets, pirámide laplaciana y espacio-escala (diferencias de gaussianas) producen lo mismo: una **aproximación** gruesa más
**detalles por escala**. En lugar de que cada filtro, realzador o cuantificador sepa de qué biblioteca viene, hay UNA clase que
homologa las tres, un tipo de dato propio en el DAG (`TipoDato.MULTIESCALA`) y pasos que operan sobre ella.

```
imagen ──[wavelet | piramide_laplaciana | espacio_escala]──▶ ResultadoMultiescala
                                                               │
        ┌──────────── filtrar / realzar / fusionar / comprimir ┘ (cada paso devuelve otro ResultadoMultiescala)
        │                                                      └──▶ [estadisticos | textura] ──▶ TABLA (tsv/csv)
        ▼
   [reconstruir] ──▶ imagen (vuelve al pipeline como cualquier otra)
```

## `ResultadoMultiescala` (`bioimagelab/nucleo/Multiescala.py`)
| campo | contenido |
|---|---|
| `aproximacion` | `[T,Z,C,ay,ax]` componente de baja frecuencia |
| `detalles` | por escala, una tupla de bandas `[T,Z,C,hy,hx]`. **`detalles[0]` = escala más fina** |
| `escalas` | cantidad de escalas de detalle |
| `metodo` | `wavelet`, `piramide_laplaciana`, `espacio_escala` |
| `metadatos` | familia, parámetros para reconstruir, `forma_original`, `bandas`, `canales`, `historial` de operaciones |

Convenciones comunes a todas las familias: arrays `[T,Z,C,h,w]`; escala 1 = la más fina (altas frecuencias, donde vive el ruido) … N = la
más gruesa; bandas por escala: wavelet `H, V, D`; pirámide `L`; espacio-escala `DoG`. Las bibliotecas devuelven las escalas al revés
(la gruesa primero): la homologación se hace al descomponer y al reconstruir. Los métodos nunca mutan el resultado: cada operación devuelve una copia
y agrega una entrada al `historial` (qué se hizo, con qué parámetros) para tener trazabilidad.

Métodos útiles: `iterar()`, `mapear_detalles(f)`, `reemplazar(...)`, `validar_escalas`, `reconstruir()`, `describir()`.

## Los pasos
| sección (dominio) | método | entra → sale | hace |
|---|---|---|---|
| `multiescala` | `wavelet` | IMAGEN → MULTIESCALA | DWT 2D multinivel (`wavelet`, `niveles`, `modo`) |
| `multiescala` | `piramide_laplaciana` | IMAGEN → MULTIESCALA | pirámide laplaciana (`niveles`) |
| `multiescala` | `espacio_escala` | IMAGEN → MULTIESCALA | bandas DoG con σ = `sigma_inicial`·`factor`^i, sin decimar |
| `multiescala` | `reconstruir` | MULTIESCALA → IMAGEN | reconstruye (cualquier familia) |
| `filtracion` | `denoising_multiescala` | MS → MS | umbraliza coeficientes (`umbral` o universal automático, `modo_umbral` soft/hard, `escalas`, `bandas`, `factor`) |
| `filtracion` | `aislar_escalas` | MS → MS | pasa-banda en escala (`escalas`, `conservar_aproximacion`) |
| `realzado` | `realce_multiescala` | MS → MS | multiplica detalles por `ganancia` (escalar o una por escala) |
| `transformacion` | `fusion_multiescala` | MS + MS → MS | fusión de dos imágenes (`max_abs` / `promedio`); requiere dos descomposiciones distintas |
| `transformacion` | `compresion_multiescala` | MS → MS | conserva la fracción `conservar` de coeficientes más grandes |
| `cuantificacion` | `estadisticos_multiescala` | MS → TABLA | energía, energía relativa, media, desvío, máximo, esparsidad por (corte, escala, banda) |
| `cuantificacion` | `textura_multiescala` | MS → TABLA | firma de textura: energía media por escala/banda, razón fino/grueso, entropía |

## Ejemplos
```yaml
# denoising selectivo + realce de bordes, con estadísticos antes y después (ejemplos/pipeline_multiescala.yaml)
etapas:
  - multiescala:   [{metodo: wavelet, canal: 3, params: {wavelet: db4, niveles: 3}}]
  - cuantificacion:[{metodo: estadisticos_multiescala, nombre: energia_antes}]
  - filtracion:    [{metodo: denoising_multiescala, params: {modo_umbral: hard, escalas: [1, 2]}}]
  - realzado:      [{metodo: realce_multiescala, params: {ganancia: 1.5, escalas: [2, 3]}}]
  - cuantificacion:[{metodo: estadisticos_multiescala, nombre: energia_despues}]
  - multiescala:   [{metodo: reconstruir}]                 # la imagen vuelve al pipeline
```
```yaml
# fusión de dos canales: la segunda descomposición se indica con `entradas:` (si no, el validador avisa que vienen del mismo nodo)
etapas:
  - multiescala:     [{metodo: wavelet, canal: C0, nombre: ms_a}, {metodo: wavelet, canal: C1, nombre: ms_b}]
  - transformacion:  [{metodo: fusion_multiescala, entradas: {ms: ms_a, ms_b: ms_b}}]
  - multiescala:     [{metodo: reconstruir}]
```

## Qué verifica el validador
- Un paso multiescala sin descomposición previa → *"el puerto 'ms' espera MULTIESCALA"* (modo estricto no ejecuta).
- Una descomposición que nadie reconstruye ni mide → **aviso**: su resultado no vuelve al pipeline (el pipeline sigue con la imagen anterior).
- `escalas` fuera de rango → error con el rango válido. `niveles` mayor que el permitido por el tamaño de la imagen → error con el máximo.

## Notas honestas
- El umbral universal automático (Donoho) es **conservador**: en una escena sintética con bordes nítidos ganó solo ~0,2 dB en modo `soft` y ~3,7 dB con `hard` sobre las
  escalas 1–2. Ajuste `modo_umbral`, `escalas` y `factor` mirando el QC. En pirámides y espacio-escala la banda fina contiene señal: indique `umbral`.
- Con `canal` parcial, la reconstrucción devuelve solo los canales descompuestos (con sus nombres), igual que `to_uint8`.
- Pendientes: wavelet estacionaria (SWT), curvelets/shearlets, gráficos de las descomposiciones.

## Agregar una familia nueva
1. En `metodos/multiescala/Descomposiciones.py`: una clase `Descomponedor` con `descomponer_2d(img) -> Descomposicion2D` (aproximación + detalles de la
   escala FINA a la gruesa) decorada con `@registrar_en("multiescala", salida=TipoDato.MULTIESCALA)`.
2. Una función `@registrar_familia("mi_familia")` que reconstruya UN corte 2D a partir de `(aproximacion, detalles, metadatos)`.
3. Los filtros, realzadores, transformadores y cuantificadores existentes ya funcionan con ella; no hay que tocarlos.
