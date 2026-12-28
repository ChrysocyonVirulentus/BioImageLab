"""
Router_Ejecuciones.py — Ejecutar pipelines, historial y descargas.

    POST   /ejecuciones                       form: yaml + archivos (una o VARIAS imágenes; cada .ics junto a su .ids)
                                              → un resultado por imagen + tablas combinadas de todas (batch)
    GET    /ejecuciones                       historial, de la más nueva a la más vieja
    GET    /ejecuciones/{id}                  el resultado completo de una ejecución anterior
    DELETE /ejecuciones/{id}                  borra esa ejecución: resultados, imágenes subidas y zip
    GET    /ejecuciones/{id}/archivos/{ruta}  descarga de una tabla, figura o log de esa ejecución
    GET    /ejecuciones/{id}/zip              todos los resultados de esa ejecución en un .zip
"""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from bioimagelab.api import Configuracion_Api as cfg
from bioimagelab.api.Dependencias_Api import obtener_servicio
from bioimagelab.api.Utilidades_Api import (combinar_tablas, ics_sin_ids, ids_sin_ics, imagenes_principales,
                                            resultado_a_dict, url_de)
from bioimagelab.especificacion.Yaml_Pipeline import leer_yaml
from bioimagelab.servicio.Batch_Paralelo import procesos_recomendados

router = APIRouter(prefix="/ejecuciones", tags=["ejecuciones"])


# ---- ejecutar --------------------------------------------------------------
@router.post("")
def ejecutar(yaml: str = Form(...), archivos: List[UploadFile] = File(...)):
    srv = obtener_servicio()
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
    subidas = cfg.DIR_SUBIDAS / id_ejecucion
    subidas.mkdir(parents=True, exist_ok=True)
    rutas: List[Path] = []
    for a in archivos:
        destino = subidas / Path(a.filename or "imagen").name        # .name: evita rutas tipo ../../
        with destino.open("wb") as f:
            shutil.copyfileobj(a.file, f)
        rutas.append(destino)

    carpeta = cfg.DIR_RESULTADOS / id_ejecucion
    resultados = srv.ejecutar_batch(spec, imagenes_principales(rutas), dir_salida=carpeta,
                                    procesos=procesos_recomendados())      # varias imágenes a la vez
    combinadas = combinar_tablas(resultados, carpeta / "combinado") if len(resultados) > 1 else []

    respuesta = {
        "id": id_ejecucion,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "pipeline": spec.nombre,
        "yaml": yaml,                       # el pipeline tal cual, para poder "Reusar" esta ejecución
        "ok": all(r.ok for r in resultados),
        "imagenes": [resultado_a_dict(r, id_ejecucion, carpeta) for r in resultados],
        "combinadas": [url_de(t, id_ejecucion, carpeta) for t in combinadas],
    }
    (carpeta / "resumen.json").write_text(json.dumps(respuesta, ensure_ascii=False, indent=2), encoding="utf-8")
    return respuesta


# ---- historial -------------------------------------------------------------
@router.get("")
def historial():
    resumenes = []
    for archivo in cfg.DIR_RESULTADOS.glob("*/resumen.json"):
        d = json.loads(archivo.read_text(encoding="utf-8"))
        resumenes.append({"id": d["id"], "fecha": d["fecha"], "pipeline": d["pipeline"],
                          "imagenes": len(d["imagenes"]), "ok": d["ok"]})
    return sorted(resumenes, key=lambda r: r["fecha"], reverse=True)


@router.get("/{id_ejecucion}")
def ver_ejecucion(id_ejecucion: str):
    archivo = cfg.DIR_RESULTADOS / Path(id_ejecucion).name / "resumen.json"
    if not archivo.is_file():
        raise HTTPException(404, "ejecución no encontrada")
    return json.loads(archivo.read_text(encoding="utf-8"))


@router.delete("/{id_ejecucion}")
def borrar_ejecucion(id_ejecucion: str):
    id_seguro = Path(id_ejecucion).name                   # .name: el id no puede ser una ruta (../..)
    carpeta = cfg.DIR_RESULTADOS / id_seguro
    if not carpeta.is_dir():
        raise HTTPException(404, "ejecución no encontrada")
    shutil.rmtree(carpeta)                                        # resultados (tablas, figuras, log, resumen)
    shutil.rmtree(cfg.DIR_SUBIDAS / id_seguro, ignore_errors=True)  # las imágenes que se subieron
    (cfg.DIR_ZIPS / f"{id_seguro}.zip").unlink(missing_ok=True)     # el zip, si se había generado
    return {"borrada": id_seguro}


# ---- descargas -------------------------------------------------------------
@router.get("/{id_ejecucion}/archivos/{ruta:path}")
def descargar(id_ejecucion: str, ruta: str):
    carpeta = (cfg.DIR_RESULTADOS / id_ejecucion).resolve()
    archivo = (carpeta / ruta).resolve()
    if carpeta not in archivo.parents or not archivo.is_file():         # nada fuera de esa ejecución
        raise HTTPException(404, "archivo no encontrado")
    return FileResponse(archivo)


@router.get("/{id_ejecucion}/zip")
def descargar_zip(id_ejecucion: str):
    carpeta = (cfg.DIR_RESULTADOS / Path(id_ejecucion).name).resolve()   # .name: el id no puede ser una ruta
    if not carpeta.is_dir():
        raise HTTPException(404, "ejecución no encontrada")
    cfg.DIR_ZIPS.mkdir(parents=True, exist_ok=True)
    base = cfg.DIR_ZIPS / carpeta.name
    zip_ = shutil.make_archive(str(base), "zip", root_dir=carpeta)     # crea zips/<id>.zip
    return FileResponse(zip_, filename=f"bioimagelab_{carpeta.name}.zip")