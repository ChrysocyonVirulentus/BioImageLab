"""
Esqueleto_Api.py — Frontera HTTP para un frontend web sencillo (FastAPI, dependencia OPCIONAL).

ROL
    Expone, sin lógica propia, las operaciones de servicio/Servicio_Pipeline.py. Cada endpoint es una
    llamada al servicio + serialización a JSON; por eso el frontend web puede ser estático (HTML/JS) y
    desplegarse con `uvicorn bioimagelab.api.Esqueleto_Api:app`.

        GET  /metodos?prefijo=&dominio=   catálogo (el frontend puede autocompletar con el mismo trie)
        GET  /metodos/{dominio}/{nombre}  documentación, puertos y parámetros (formulario dinámico)
        POST /validar                     {yaml}  → diagnósticos del DAG
        POST /yaml/pasos                  {pasos:[...]} → YAML generado desde las opciones elegidas
        GET  /ejemplos                    pipelines de ejemplo (carpeta ejemplos/) para precargar el editor
        POST /ejecuciones                 form: yaml + archivos (una o VARIAS imágenes; cada .ics junto a su .ids)
                                          → un resultado por imagen + tablas combinadas de todas (batch)
        GET  /ejecuciones                 historial: las ejecuciones anteriores, de la más nueva a la más vieja
        GET  /ejecuciones/{id}            el resultado completo de una ejecución anterior
        DELETE /ejecuciones/{id}          borra esa ejecución: resultados, imágenes subidas y zip
        GET  /ejecuciones/{id}/archivos/{ruta}   descarga de una tabla, figura o log de esa ejecución
        GET  /ejecuciones/{id}/zip        todos los resultados de esa ejecución en un .zip
        GET  /                            el frontend (api/web/index.html)
    (sesión interactiva, gráficos a posteriori y ejecución en segundo plano: siguientes pasos.)

SE CONECTA CON
    - servicio/Servicio_Pipeline.py y cli/Trie_Prefijos.py.
"""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List

from bioimagelab.cli.Trie_Prefijos import IndiceCatalogo
from bioimagelab.especificacion.Especificacion_Pipeline import BloqueSpec, PasoSpec, PipelineSpec
from bioimagelab.especificacion.Yaml_Pipeline import escribir_yaml, leer_yaml
from bioimagelab.nucleo.Registro_Metodos import ErrorRegistro, MetadatosMetodo
from bioimagelab.servicio.Servicio_Pipeline import ServicioPipeline

try:      # FastAPI es opcional. Se importa acá (y no dentro de crear_app) porque FastAPI necesita ver
          # `UploadFile` a nivel de módulo para entender las anotaciones de los endpoints.
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse
except ImportError:
    FastAPI = None


def metodo_a_dict(m: MetadatosMetodo) -> dict:
    return {"dominio": m.dominio, "nombre": m.nombre, "resumen": m.resumen, "salida": m.salida.value,
            "ejecutable": m.ejecutable, "motivo": m.motivo_no_ejecutable,
            "puertos": [{"nombre": p.nombre, "tipo": p.tipo.value, "requerido": p.requerido} for p in m.puertos],
            "parametros": [{"nombre": p.nombre, "requerido": p.requerido,
                            "default": None if p.requerido else repr(p.default)}
                           for p in (*m.parametros, *m.opciones_llamada)]}


DIR_WEB = Path(__file__).parent / "web"                 # el frontend estático
DIR_EJEMPLOS = Path(__file__).resolve().parents[2] / "ejemplos"
DIR_SUBIDAS = Path("salida_web") / "subidas"             # imágenes recibidas, una carpeta por ejecución
DIR_RESULTADOS = Path("salida_web") / "resultados"       # lo que escribe el servicio, una carpeta por ejecución
DIR_ZIPS = Path("salida_web") / "zips"                   # los .zip de descarga, se generan a pedido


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


def crear_app():
    if FastAPI is None:
        raise ImportError("instalá las dependencias web: pip install -e .[web]")
    app = FastAPI(title="BioImageLab")
    srv = ServicioPipeline()
    idx = IndiceCatalogo(srv.registro)

    @app.get("/metodos")
    def metodos(prefijo: str = "", dominio: str | None = None):
        ms = [m for m in idx.metodos(prefijo) if not dominio or m.dominio == dominio]
        return [metodo_a_dict(m) for m in ms]

    @app.get("/metodos/{dominio}/{nombre}")
    def metodo(dominio: str, nombre: str):
        try:
            return metodo_a_dict(srv.documentar(nombre, dominio))
        except ErrorRegistro as e:
            raise HTTPException(404, str(e))

    @app.post("/validar")
    def validar(cuerpo: dict):
        r = leer_yaml(cuerpo["yaml"])
        if r.es_err():
            return {"valido": False, "errores": [r.error.mensaje]}          # type: ignore[attr-defined]
        _, diags = srv.compilar(r.unwrap())
        return {"valido": not any(d.severidad.value == "error" for d in diags),
                "diagnosticos": [{"severidad": d.severidad.value, "nodo": d.nodo, "mensaje": d.mensaje,
                                  "contrato": d.contrato} for d in diags]}

    @app.post("/yaml/pasos")
    def yaml_desde_pasos(cuerpo: dict):
        pasos = tuple(PasoSpec(**p) for p in cuerpo["pasos"])
        return {"yaml": escribir_yaml(PipelineSpec(cuerpo.get("nombre", "web"), etapas=(BloqueSpec("pipeline", pasos),)))}

    # ---- frontend -------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def inicio():
        return FileResponse(DIR_WEB / "index.html")

    @app.get("/ejemplos")
    def ejemplos():
        return [{"nombre": p.stem, "yaml": p.read_text(encoding="utf-8")}
                for p in sorted(DIR_EJEMPLOS.glob("*.yaml"))]

    # ---- ejecución ------------------------------------------------------
    @app.post("/ejecuciones")
    def ejecutar(yaml: str = Form(...), archivos: List[UploadFile] = File(...)):
        r = leer_yaml(yaml)
        if r.es_err():
            raise HTTPException(400, r.error.mensaje)                       # type: ignore[attr-defined]
        spec = r.unwrap()
        _, diags = srv.compilar(spec)
        errores = [d.mensaje for d in diags if d.severidad.value == "error"]
        if errores:
            raise HTTPException(422, {"mensaje": "el pipeline no es válido", "errores": errores})

        faltan = ids_sin_ics([a.filename or "" for a in archivos])
        if faltan:
            raise HTTPException(400, f"falta el .ics de: {', '.join(faltan)}. Subí el .ics junto con su .ids")
        faltan = ics_sin_ids([a.filename or "" for a in archivos])
        if faltan:
            raise HTTPException(400, f"falta el .ids de: {', '.join(faltan)}. Subí el .ids junto con su .ics")

        id_ejecucion = uuid.uuid4().hex[:12]
        subidas = DIR_SUBIDAS / id_ejecucion
        subidas.mkdir(parents=True, exist_ok=True)
        rutas: List[Path] = []
        for a in archivos:
            destino = subidas / Path(a.filename or "imagen").name        # .name: evita rutas tipo ../../
            with destino.open("wb") as f:
                shutil.copyfileobj(a.file, f)
            rutas.append(destino)

        carpeta = DIR_RESULTADOS / id_ejecucion
        resultados = srv.ejecutar_batch(spec, imagenes_principales(rutas), dir_salida=carpeta)
        combinadas = combinar_tablas(resultados, carpeta / "combinado") if len(resultados) > 1 else []

        respuesta = {
            "id": id_ejecucion,
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "pipeline": spec.nombre,
            "ok": all(r.ok for r in resultados),
            "imagenes": [resultado_a_dict(r, id_ejecucion, carpeta) for r in resultados],
            "combinadas": [url_de(t, id_ejecucion, carpeta) for t in combinadas],
        }
        (carpeta / "resumen.json").write_text(json.dumps(respuesta, ensure_ascii=False, indent=2), encoding="utf-8")
        return respuesta

    # ---- historial ------------------------------------------------------
    @app.get("/ejecuciones")
    def historial():
        resumenes = []
        for archivo in DIR_RESULTADOS.glob("*/resumen.json"):
            d = json.loads(archivo.read_text(encoding="utf-8"))
            resumenes.append({"id": d["id"], "fecha": d["fecha"], "pipeline": d["pipeline"],
                              "imagenes": len(d["imagenes"]), "ok": d["ok"]})
        return sorted(resumenes, key=lambda r: r["fecha"], reverse=True)

    @app.get("/ejecuciones/{id_ejecucion}")
    def ver_ejecucion(id_ejecucion: str):
        archivo = DIR_RESULTADOS / Path(id_ejecucion).name / "resumen.json"
        if not archivo.is_file():
            raise HTTPException(404, "ejecución no encontrada")
        return json.loads(archivo.read_text(encoding="utf-8"))

    @app.delete("/ejecuciones/{id_ejecucion}")
    def borrar_ejecucion(id_ejecucion: str):
        id_seguro = Path(id_ejecucion).name                   # .name: el id no puede ser una ruta (../..)
        carpeta = DIR_RESULTADOS / id_seguro
        if not carpeta.is_dir():
            raise HTTPException(404, "ejecución no encontrada")
        shutil.rmtree(carpeta)                                # resultados (tablas, figuras, log, resumen)
        shutil.rmtree(DIR_SUBIDAS / id_seguro, ignore_errors=True)   # las imágenes que se subieron
        (DIR_ZIPS / f"{id_seguro}.zip").unlink(missing_ok=True)      # el zip, si se había generado
        return {"borrada": id_seguro}

    @app.get("/ejecuciones/{id_ejecucion}/archivos/{ruta:path}")
    def descargar(id_ejecucion: str, ruta: str):
        carpeta = (DIR_RESULTADOS / id_ejecucion).resolve()
        archivo = (carpeta / ruta).resolve()
        if carpeta not in archivo.parents or not archivo.is_file():         # nada fuera de esa ejecución
            raise HTTPException(404, "archivo no encontrado")
        return FileResponse(archivo)

    @app.get("/ejecuciones/{id_ejecucion}/zip")
    def descargar_zip(id_ejecucion: str):
        carpeta = (DIR_RESULTADOS / Path(id_ejecucion).name).resolve()   # .name: el id no puede ser una ruta
        if not carpeta.is_dir():
            raise HTTPException(404, "ejecución no encontrada")
        DIR_ZIPS.mkdir(parents=True, exist_ok=True)
        base = DIR_ZIPS / carpeta.name
        zip_ = shutil.make_archive(str(base), "zip", root_dir=carpeta)     # crea zips/<id>.zip
        return FileResponse(zip_, filename=f"bioimagelab_{carpeta.name}.zip")

    return app


try:                      # `uvicorn bioimagelab.api.Esqueleto_Api:app`
    app = crear_app()
except ImportError:       # fastapi no instalado: el resto del paquete sigue funcionando
    app = None