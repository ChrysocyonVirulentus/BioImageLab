"""
Utilidades_Api.py — Funciones puras que usan los routers (no dependen de FastAPI).

    metodo_a_dict            ficha de un método → JSON
    ids_sin_ics / ics_sin_ids  pares .ics/.ids incompletos
    elegir_imagen_principal  qué archivo se le pasa al lector
    imagenes_principales     una ruta por imagen (los .ids no cuentan)
    url_de / resultado_a_dict  rutas en disco → URLs de descarga
    combinar_tablas          batch: junta las tablas de todas las imágenes
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from bioimagelab.nucleo.Registro_Metodos import MetadatosMetodo


def metodo_a_dict(m: MetadatosMetodo) -> dict:
    return {"dominio": m.dominio, "nombre": m.nombre, "resumen": m.resumen, "salida": m.salida.value,
            "ejecutable": m.ejecutable, "motivo": m.motivo_no_ejecutable,
            "puertos": [{"nombre": p.nombre, "tipo": p.tipo.value, "requerido": p.requerido} for p in m.puertos],
            "parametros": [{"nombre": p.nombre, "requerido": p.requerido,
                            "default": None if p.requerido else repr(p.default)}
                           for p in (*m.parametros, *m.opciones_llamada)]}


def ids_sin_ics(nombres: List[str]) -> List[str]:
    """Los .ids que llegaron sin su .ics (mismo nombre): el lector no puede abrirlos sin el encabezado."""
    tallos_ics = {Path(n).stem for n in nombres if Path(n).suffix.lower() == ".ics"}
    return [n for n in nombres if Path(n).suffix.lower() == ".ids" and Path(n).stem not in tallos_ics]


def ics_sin_ids(nombres: List[str]) -> List[str]:
    """El espejo de ids_sin_ics: los .ics que llegaron sin su .ids (el encabezado sin los píxeles)."""
    tallos_ids = {Path(n).stem for n in nombres if Path(n).suffix.lower() == ".ids"}
    return [n for n in nombres if Path(n).suffix.lower() == ".ics" and Path(n).stem not in tallos_ids]


def elegir_imagen_principal(rutas: List[Path]) -> Path:
    """De los archivos subidos, cuál se le pasa al lector: el .ics si vino el par .ics/.ids; si no, el primero."""
    for r in rutas:
        if r.suffix.lower() == ".ics":
            return r
    return next((r for r in rutas if r.suffix.lower() != ".ids"), rutas[0])


def imagenes_principales(rutas: List[Path]) -> List[Path]:
    """
    Una ruta por IMAGEN: los .ids no cuentan (son la mitad de datos de su .ics, que el lector encuentra
    solo, al lado). Así [a.ics, a.ids, b.tif] son 2 imágenes: a.ics y b.tif.
    """
    return [r for r in rutas if r.suffix.lower() != ".ids"]


def url_de(ruta: str | Path, id_ejecucion: str, carpeta: Path) -> dict:
    """Ruta en disco → {nombre, url de descarga}, relativa a la carpeta de la ejecución."""
    rel = Path(ruta).resolve().relative_to(carpeta.resolve()).as_posix()
    return {"nombre": Path(ruta).name, "url": f"/ejecuciones/{id_ejecucion}/archivos/{rel}"}


def resultado_a_dict(res, id_ejecucion: str, carpeta: Path) -> dict:
    """`a_dict()` del servicio + URLs de descarga relativas a la carpeta de la ejecución."""
    d = res.a_dict()
    d["imagen"] = Path(d["imagen"]).name
    for clave in ("tablas", "figuras", "qc"):
        d[clave] = [url_de(r, id_ejecucion, carpeta) for r in d[clave]]
    d["log"] = url_de(d["log"], id_ejecucion, carpeta) if d["log"] else None
    return d


def combinar_tablas(resultados, destino: Path) -> List[Path]:
    """
    Batch: junta las tablas del mismo nombre de todas las imágenes en una sola, con una columna `imagen`
    adelante. Ej.: 3 imágenes con cuantificacion_area.tsv → un cuantificacion_area.tsv con las filas de las 3.
    """
    import pandas as pd
    por_nombre: dict = {}
    for res in resultados:
        for tabla in res.tablas:
            sep = "," if Path(tabla).suffix == ".csv" else "\t"
            df = pd.read_csv(tabla, sep=sep)
            df.insert(0, "imagen", Path(res.ruta).name)
            por_nombre.setdefault(Path(tabla).stem, []).append(df)
    destino.mkdir(parents=True, exist_ok=True)
    salidas = []
    for nombre, partes in por_nombre.items():
        ruta = destino / f"{nombre}.tsv"
        pd.concat(partes, ignore_index=True).to_csv(ruta, sep="\t", index=False)
        salidas.append(ruta)
    return salidas