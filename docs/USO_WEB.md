# Uso web: frontend + API HTTP

La versión web es **otra capa fina** sobre el mismo `ServicioPipeline` que usa el CLI. Está formada por:
1. una **API FastAPI** (`bioimagelab/api/`), y
2. un **frontend estático** (HTML + CSS + JS sin paso de compilación) en `bioimagelab/api/web/`, servido por la misma app.

FastAPI es una dependencia **opcional**: sin ella, el resto del paquete (incluido el CLI) funciona igual.

## Arrancar
```bash
pip install -e .[web] python-multipart                          # python-multipart: ver docs/INSTALACION.md
uvicorn bioimagelab.api.Esqueleto_Api:app --reload              # desarrollo, http://127.0.0.1:8000/
uvicorn bioimagelab.api.Esqueleto_Api:app --host 0.0.0.0 --port 8000   # visible en la red local
```
- `/` → la página. `/docs` → documentación interactiva (Swagger) de la API. `/static/...` → CSS y JS.
- Las carpetas `salida_web/{subidas,resultados,zips}` se crean **relativas a la carpeta desde la que se lanza `uvicorn`**
  (y están en `.gitignore`).
- **Seguridad:** la API no tiene autenticación. Está pensada para uso local o dentro de una red del laboratorio. Para
  exponerla a Internet hace falta un proxy inverso con autenticación y límites de tamaño de subida.
- Las rutas de descarga y de borrado sanean el identificador de ejecución (no admiten `../`).

## El frontend
Una sola página con tres secciones:

1. **Pipeline e imagen**
   - *Pipeline de ejemplo*: desplegable con los `.yaml` de `ejemplos/` (`GET /ejemplos`).
   - *Armar mi propio pipeline paso a paso*: buscador de métodos del catálogo (`GET /metodos`), ficha con puertos y
     parámetros, canal y `params`; cada paso agregado regenera el YAML (`POST /yaml/pasos`) y lo valida.
   - Editor de YAML, **Bajar YAML** / **Subir YAML**.
   - Selector de archivos: una o varias imágenes. Para ICS hay que subir **el `.ics` y el `.ids`** de cada imagen.
   - **Validar** (diagnósticos del DAG en pantalla) y **Ejecutar**.
2. **Resultados**: por imagen, errores en lenguaje llano (con el detalle técnico debajo), figuras, tablas y `log.txt`;
   si hubo varias imágenes, **tablas combinadas**; enlace **Descargar todo (.zip)**.
3. **Historial**: ejecuciones anteriores con **Ver**, **Reusar** (recarga el YAML de esa ejecución en el editor) y
   **Borrar** (con confirmación en la fila).

Detalles de comportamiento:
- El trabajo en curso (pasos del armador, YAML) se recuerda entre recargas en el navegador (`localStorage`); no se guarda
  en el servidor.
- Las tablas de cada imagen se descargan recién al abrir su desplegable y las figuras usan `loading="lazy"`: con batches
  grandes la página aparece rápido.
- Los errores técnicos se traducen a frases entendibles (`errores.js`): falta el `.ics`, un paso falló por un paso anterior, etc.
- Estilo visual propio ("new wave 2007 / distópico"), con diseño adaptable a pantallas chicas.
- Modos disponibles: `estricto` y `suave` (los que declare el `modo:` del YAML). El modo `tiempo_real` es del CLI
  (`bioimagen construir`); la web lo reemplaza con el armador paso a paso.

### Módulos JavaScript (`api/web/js/`)
| Archivo | Responsabilidad |
|---|---|
| `main.js` | arranca la página, carga datos iniciales y conecta cada botón con su función |
| `api.js` | **todas** las llamadas al servidor (si un endpoint cambia, se cambia solo acá) |
| `armador.js` | buscador de métodos, ficha, pasos, regeneración y validación del YAML |
| `resultados.js` | muestra una ejecución: tablas combinadas, errores, figuras, tablas, log |
| `historial.js` | lista de ejecuciones: ver / reusar / borrar |
| `errores.js` | traduce errores técnicos a frases claras (funciones puras) |
| `estado.js` | recuerda el trabajo (`localStorage`), baja y sube el YAML |
| `util.js` | utilidades chicas (`$`, `mostrarEstado`, conversión de valores) |

## Endpoints
| Método y ruta | Router | Qué hace |
|---|---|---|
| `GET /metodos?prefijo=&dominio=` | `Router_Metodos` | catálogo (filtrado por prefijo y/o dominio) |
| `GET /metodos/{dominio}/{nombre}` | `Router_Metodos` | ficha: puertos, salida, parámetros, si es ejecutable (404 si no existe) |
| `POST /validar` `{yaml}` | `Router_Pipelines` | `{valido, diagnosticos:[{severidad,nodo,mensaje,contrato}]}`; no ejecuta |
| `POST /yaml/pasos` `{nombre?, pasos:[…]}` | `Router_Pipelines` | genera el YAML desde las opciones elegidas en el armador |
| `GET /ejemplos` | `Router_Pipelines` | `[{nombre, yaml}]` de `ejemplos/*.yaml` |
| `POST /ejecuciones` (form: `yaml`, `archivos`) | `Router_Ejecuciones` | valida y ejecuta el pipeline sobre cada imagen subida (batch) |
| `GET /ejecuciones` | `Router_Ejecuciones` | historial, de la más nueva a la más vieja |
| `GET /ejecuciones/{id}` | `Router_Ejecuciones` | resultado completo de una ejecución anterior (`resumen.json`) |
| `DELETE /ejecuciones/{id}` | `Router_Ejecuciones` | borra resultados, imágenes subidas y zip de esa ejecución |
| `GET /ejecuciones/{id}/archivos/{ruta}` | `Router_Ejecuciones` | descarga una tabla, figura o log |
| `GET /ejecuciones/{id}/zip` | `Router_Ejecuciones` | todo lo de esa ejecución en `bioimagelab_<id>.zip` |
| `GET /` | `Router_Frontend` | la página (`index.html`) |

`POST /ejecuciones` responde:
- `400` si el YAML no se puede leer, o si falta el `.ics` de un `.ids` (o al revés);
- `422` `{mensaje, errores[]}` si el pipeline no es un DAG válido;
- `200` con `{id, fecha, pipeline, yaml, ok, imagenes:[…], combinadas:[…]}`, donde cada imagen trae `tablas`, `figuras`, `qc`
  y `log` como `{nombre, url}`.

Ejemplo con `curl`:
```bash
curl -s -X POST http://127.0.0.1:8000/validar -H 'Content-Type: application/json' \
     -d "$(python -c 'import json,sys;print(json.dumps({"yaml":open("ejemplos/pipeline_basico.yaml").read()}))')"

curl -s -X POST http://127.0.0.1:8000/ejecuciones \
     -F "yaml=<ejemplos/pipeline_basico.yaml" \
     -F "archivos=@ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ics" \
     -F "archivos=@ejemplos/lgg1-daf-2 lgg1A+lgg2 D - 1.ids"
```
En un batch, las tablas del mismo nombre de todas las imágenes se juntan en una sola (`combinado/<tabla>.tsv`) con una
columna `imagen` al principio.

## Código de la API
| Archivo | Rol |
|---|---|
| `Esqueleto_Api.py` | crea la app, incluye los routers y monta `/static`; expone `app` para `uvicorn` |
| `Configuracion_Api.py` | carpetas (`DIR_WEB`, `DIR_EJEMPLOS`, `DIR_SUBIDAS`, `DIR_RESULTADOS`, `DIR_ZIPS`); los routers las leen como `cfg.X` para que los tests las cambien por una carpeta temporal |
| `Dependencias_Api.py` | `obtener_servicio()` y `obtener_indice()` con `lru_cache`: se crean una sola vez |
| `Utilidades_Api.py` | funciones puras: `metodo_a_dict`, `ids_sin_ics`, `ics_sin_ids`, `imagenes_principales`, `url_de`, `resultado_a_dict`, `combinar_tablas` |
| `routers/…` | un archivo por grupo de endpoints (tabla de arriba) |

## Pendiente en la web
Sesión interactiva (tiempo real), gráficos a posteriori y ejecución en segundo plano (hoy `POST /ejecuciones` espera
a que terminen todas las imágenes) figuran como "siguientes pasos" en `Esqueleto_Api.py`.
