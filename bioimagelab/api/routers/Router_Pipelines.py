"""
Router_Pipelines.py — Armar y validar pipelines (sin ejecutarlos).

    POST /validar       {yaml}  → diagnósticos del DAG
    POST /yaml/pasos    {pasos:[...]} → YAML generado desde las opciones elegidas
    GET  /ejemplos      pipelines de ejemplo (carpeta ejemplos/) para precargar el editor
"""
from __future__ import annotations

from fastapi import APIRouter

from bioimagelab.api import Configuracion_Api as cfg
from bioimagelab.api.Dependencias_Api import obtener_servicio
from bioimagelab.especificacion.Especificacion_Pipeline import BloqueSpec, PasoSpec, PipelineSpec
from bioimagelab.especificacion.Yaml_Pipeline import escribir_yaml, leer_yaml

router = APIRouter(tags=["pipelines"])


@router.post("/validar")
def validar(cuerpo: dict):
    r = leer_yaml(cuerpo["yaml"])
    if r.es_err():
        return {"valido": False, "errores": [r.error.mensaje]}          # type: ignore[attr-defined]
    _, diags = obtener_servicio().compilar(r.unwrap())
    return {"valido": not any(d.severidad.value == "error" for d in diags),
            "diagnosticos": [{"severidad": d.severidad.value, "nodo": d.nodo, "mensaje": d.mensaje,
                              "contrato": d.contrato} for d in diags]}


@router.post("/yaml/pasos")
def yaml_desde_pasos(cuerpo: dict):
    pasos = tuple(PasoSpec(**p) for p in cuerpo["pasos"])
    return {"yaml": escribir_yaml(PipelineSpec(cuerpo.get("nombre", "web"), etapas=(BloqueSpec("pipeline", pasos),)))}


@router.get("/ejemplos")
def ejemplos():
    return [{"nombre": p.stem, "yaml": p.read_text(encoding="utf-8")}
            for p in sorted(cfg.DIR_EJEMPLOS.glob("*.yaml"))]