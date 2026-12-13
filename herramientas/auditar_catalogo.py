"""
auditar_catalogo.py — Ejecuta CADA método del catálogo sobre datos sintéticos y escribe un informe.

Uso:   python herramientas/auditar_catalogo.py > docs/SALUD_DEL_CATALOGO.md
       from herramientas.auditar_catalogo import auditar     (lo usa tests/test_catalogo.py)

Sirve para detectar métodos rotos (imports faltantes, APIs de librerías cambiadas) sin armar un pipeline.
Los métodos con parámetros obligatorios o entradas que el DAG todavía no puede dar (PSF, campos de
deformación, tablas con columnas específicas) se OMITEN: no es un fallo.
"""
import numpy as np
import pandas as pd

from bioimagelab.motor.Aplicador import crear_operador
from bioimagelab.nucleo.Registro_Metodos import cargar_metodos, registro_metodos as R
from bioimagelab.nucleo.Tipos_Dato import BioImagenData, TipoDato

SUPLENTES = {"angulo": 15, "factor": 1.5}

# Parámetros necesarios para que el método devuelva algo encadenable / para nombrar columnas de las tablas.
PARAMS = {
    "transformacion/gabor": {"salida": "magnitud_max"},
    "multiescala/wavelet": {"niveles": 2},
    # registro y deriva alinean cuadros: la imagen sintética tiene T=1 y Z=3, así que se alinea a lo largo de z
    **{f"correccion/{n}": {"eje": "z"} for n in ("rigida", "afin", "demons", "elastica", "b_splines")},
    "cuantificacion/deriva": {"eje": "z"},          # la imagen sintética (48×48) admite 2 niveles con db4
    "graficos/histograma_intensidad": {"columna": "area"},
    "graficos/boxplot_canales": {"columnas": ["area", "media"]},
    "graficos/scatter_features": {"x": "area", "y": "media"},
    "graficos/heatmap_correlacion": {},
    "graficos/violin_distribucion": {"columna_x": "canal", "columna_y": "area"},
}
APLICACION = {"correccion/sombreado_mediana_stack": "global"}
PARAMS["correccion/sombreado_mediana_stack"] = {"eje": "z"}      # la imagen sintética tiene Z=3 (y T=1)


def _datos_sinteticos():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:48, :48]
    base = (((yy - 24) ** 2 + (xx - 24) ** 2 < 150) * 3000 + rng.integers(0, 300, (48, 48))).astype(np.uint16)
    img = BioImagenData.desde_array(np.stack([base, base, base], 0)[None, :, None])           # T=1, Z=3, C=1
    u8 = crear_operador(R.metadatos("normalizacion", "to_uint8"), nodo="u", canal=None, aplicacion="global")({"img": img}).value
    mask = crear_operador(R.metadatos("segmentacion", "otsu"), nodo="m", canal=0)({"img": u8}).value
    tabla = pd.DataFrame({"t": 0, "z": np.tile([0, 1, 2, 3], 10), "canal": ["C0", "C1"] * 20,
                          "area": rng.random(40) * 100, "media": rng.random(40) * 10})
    ms = crear_operador(R.metadatos("multiescala", "wavelet"), nodo="w", canal=0, params={"niveles": 2})({"img": img}).value
    return img, u8, mask, tabla, ms


def auditar():
    """Devuelve (ok, fallos, omitidos): listas de (clave, detalle)."""
    cargar_metodos()
    img, u8, mask, tabla, ms = _datos_sinteticos()
    ok, fallos, omitidos = [], [], []
    for m in R.todos():
        if not m.ejecutable:
            omitidos.append((m.clave, m.motivo_no_ejecutable)); continue
        if any(p.tipo is TipoDato.TABLA for p in m.puertos) and m.clave not in PARAMS:
            omitidos.append((m.clave, "entrada TABLA: requiere columnas específicas (no auditable con una tabla genérica)")); continue
        req = [o.nombre for o in (*m.parametros, *m.opciones_llamada) if o.requerido and o.nombre not in SUPLENTES and o.nombre not in m.defaults_provisorios]
        if req and m.clave not in PARAMS:
            omitidos.append((m.clave, f"parámetros obligatorios: {req}")); continue
        entradas = {}
        for p in m.puertos:
            if p.tipo is TipoDato.MASCARA:
                entradas[p.nombre] = mask
            elif p.tipo is TipoDato.TABLA:
                entradas[p.nombre] = tabla
            elif p.tipo is TipoDato.MULTIESCALA:
                entradas[p.nombre] = ms
            elif p.tipo is TipoDato.IMAGEN:      # también los opcionales: sin ninguna imagen no hay qué procesar
                entradas[p.nombre] = u8 if (m.dominio == "segmentacion" or m.entrada_nativa) else img
        params = {k: v for k, v in SUPLENTES.items() if any(o.nombre == k for o in m.opciones_llamada)}
        params.update(PARAMS.get(m.clave, {}))
        r = crear_operador(m, nodo="x", params=params, canal=0, aplicacion=APLICACION.get(m.clave))(entradas)
        if r.es_ok():
            ok.append((m.clave, ""))
            if hasattr(r.value, "savefig"):          # figuras: se cierran para no acumular memoria
                import matplotlib.pyplot as plt
                plt.close(r.value)
        else:
            fallos.append((m.clave, r.error.mensaje.splitlines()[0][:140]))
    return ok, fallos, omitidos


def main():
    import matplotlib
    matplotlib.use("Agg")
    ok, fallos, omitidos = auditar()
    print("# Salud del catálogo (auditoría automática)\n")
    print(f"Total: {len(R.todos())} métodos · ejecutan OK: **{len(ok)}** · fallan: **{len(fallos)}** · omitidos: {len(omitidos)}\n")
    print("## Fallan con parámetros por defecto sobre datos sintéticos\n")
    if fallos:
        print("| método | error |\n|---|---|")
        for k, e in fallos:
            print(f"| `{k}` | {e.replace('|', '/')} |")
    else:
        print("Ninguno.")
    print("\n## Omitidos (no son fallos)\n\n| método | motivo |\n|---|---|")
    for k, e in omitidos:
        print(f"| `{k}` | {e[:130].replace('|', '/')} |")
    print("\n## Módulos que no se pudieron importar\n")
    if R.fallos_importacion:
        for k, v in R.fallos_importacion.items():
            print(f"- `{k}`: {v[:160]}")
    else:
        print("Ninguno.")


if __name__ == "__main__":
    main()
