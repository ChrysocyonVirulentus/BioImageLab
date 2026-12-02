"""
auditar_catalogo.py — Ejecuta CADA método del catálogo sobre datos sintéticos y escribe un informe.

Uso:  python herramientas/auditar_catalogo.py > docs/SALUD_DEL_CATALOGO.md

Sirve para detectar métodos rotos (imports faltantes, APIs de librerías cambiadas) sin tocar un pipeline.
Los métodos con parámetros obligatorios se omiten (no es un fallo: el validador pide esos parámetros).
"""
import collections
import numpy as np

from bioimagelab.motor.Aplicador import crear_operador
from bioimagelab.nucleo.Registro_Metodos import cargar_metodos, registro_metodos as R
from bioimagelab.nucleo.Tipos_Dato import BioImagenData, TipoDato

cargar_metodos()
rng = np.random.default_rng(0)
yy, xx = np.mgrid[:48, :48]
base = (((yy - 24) ** 2 + (xx - 24) ** 2 < 150) * 3000 + rng.integers(0, 300, (48, 48))).astype(np.uint16)
img = BioImagenData.desde_array(np.stack([base, base], 0)[None, :, None])
u8 = crear_operador(R.metadatos("normalizacion", "to_uint8"), nodo="u", canal=None, aplicacion="global")({"img": img}).value
mask = crear_operador(R.metadatos("segmentacion", "otsu"), nodo="m", canal=0)({"img": u8}).value
SUPLENTES = {"angulo": 15, "factor": 1.5}

cuenta, ok, fallos, omitidos = collections.Counter(), [], [], []
for m in R.todos():
    if not m.ejecutable:
        omitidos.append((m.clave, m.motivo_no_ejecutable)); continue
    if any(p.tipo is TipoDato.TABLA for p in m.puertos):
        omitidos.append((m.clave, "entrada TABLA: requiere una tabla previa")); continue
    req = [o.nombre for o in (*m.parametros, *m.opciones_llamada) if o.requerido and o.nombre not in SUPLENTES]
    if req:
        omitidos.append((m.clave, f"parámetros obligatorios: {req}")); continue
    ent = {}
    for p in m.puertos:
        if p.tipo is TipoDato.MASCARA and p.requerido or (p.tipo is TipoDato.MASCARA and not p.requerido):
            ent[p.nombre] = mask
        elif p.requerido:
            ent[p.nombre] = u8 if (m.dominio == "segmentacion" or m.entrada_nativa) else img
    r = crear_operador(m, nodo="x", params={k: v for k, v in SUPLENTES.items() if any(o.nombre == k for o in m.opciones_llamada)},
                       canal=0)(ent)
    (ok if r.es_ok() else fallos).append((m.clave, "" if r.es_ok() else r.error.mensaje.splitlines()[0][:140]))

print("# Salud del catálogo (auditoría automática)\n")
print(f"Total: {len(R.todos())} métodos · ejecutan OK: **{len(ok)}** · fallan: **{len(fallos)}** · omitidos: {len(omitidos)}\n")
print("## Fallan con parámetros por defecto sobre datos sintéticos\n\n| método | error |\n|---|---|")
for k, e in fallos:
    print(f"| `{k}` | {e.replace('|', '/')} |")
print("\n## Omitidos (no son fallos)\n\n| método | motivo |\n|---|---|")
for k, e in omitidos:
    print(f"| `{k}` | {e[:120].replace('|', '/')} |")
print("\n## Módulos que no se pudieron importar\n")
for k, v in R.fallos_importacion.items():
    print(f"- `{k}`: {v[:160]}")
