"""
Yaml_Pipeline.py — Lectura y escritura del YAML de pipelines (compatible con el formato anterior).

ROL
    `leer_yaml` / `desde_dict`  : YAML → PipelineSpec   (con errores de estructura como Err, no excepciones)
    `escribir_yaml` / `a_dict`  : PipelineSpec → YAML   (el que se comparte con otros usuarios)

    Formato (se mantienen las claves del YAML anterior):

        nombre_pipeline: mi_pipeline
        modo: suave                       # estricto | suave | tiempo_real   (antes: modo_estricto: bool)
        ruta_imagen: datos/img.ids        # opcional; también se puede pasar por CLI
        etapas:
          - preprocesamiento:             # etiqueta del bloque (libre); sus pasos van en lista
              - metodo: max_norm
                canal: 0
                tipo_aplicacion: global
                anchor: post_norm
          - split:    {nombre, desde, etapas: [...]}
          - merge:    {nombre, imagen, mascara}        # opcional: se infiere de los puertos
          - cuantificacion:
              - metodo: media_intensidad

    `dominio:` es opcional en cada paso (si el nombre del método es único en el catálogo).

SE CONECTA CON
    - especificacion/Especificacion_Pipeline.py (los tipos), motor/Modos.py (modo).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping

import yaml

from bioimagelab.especificacion.Especificacion_Pipeline import (BloqueSpec, ElementoSpec, MergeSpec, PasoSpec,
                                                                  PipelineSpec, SplitSpec)
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.nucleo.Either_Result import Err, ErrorPipeline, Ok, Resultado

_CLAVES_PASO = {"metodo", "dominio", "canal", "tipo_aplicacion", "params", "anchor", "nombre", "entradas"}
_CLAVES_CONOCIDAS = {"nombre_pipeline", "modo", "modo_estricto", "etapas"}


def _error(msg: str, donde: str = "") -> Err:
    return Err(ErrorPipeline(etapa="yaml", mensaje=f"{msg}" + (f" (en {donde})" if donde else ""),
                             contrato="el YAML debe seguir el formato de especificación de pipeline"))


def _paso(d: Mapping[str, Any], donde: str) -> PasoSpec:
    if not isinstance(d, Mapping) or "metodo" not in d:
        raise ValueError(f"cada paso necesita 'metodo' (en {donde})")
    extra = set(d) - _CLAVES_PASO
    if extra:
        raise ValueError(f"claves desconocidas {sorted(extra)} en el paso '{d.get('metodo')}' ({donde}); "
                         f"válidas: {sorted(_CLAVES_PASO)}")
    canal = d.get("canal", 0)
    if isinstance(canal, list):
        canal = tuple(canal)
    return PasoSpec(metodo=str(d["metodo"]), dominio=d.get("dominio"), canal=canal,
                    tipo_aplicacion=d.get("tipo_aplicacion"), params=dict(d.get("params") or {}),
                    anchor=d.get("anchor"), nombre=d.get("nombre"), entradas=dict(d.get("entradas") or {}))


def _elementos(etapas: List[Mapping[str, Any]], donde: str) -> tuple:
    out: List[ElementoSpec] = []
    for i, etapa in enumerate(etapas or []):
        if not isinstance(etapa, Mapping) or len(etapa) != 1:
            raise ValueError(f"cada etapa debe ser un mapa con UNA clave (bloque/split/merge) (en {donde}[{i}])")
        (clave, contenido), = etapa.items()
        ubic = f"{donde}[{i}].{clave}"
        if clave == "split":
            if "nombre" not in contenido:
                raise ValueError(f"split sin 'nombre' (en {ubic})")
            out.append(SplitSpec(contenido["nombre"], contenido.get("desde"), _elementos(contenido.get("etapas"), ubic + ".etapas")))
        elif clave == "merge":
            for k in ("nombre", "imagen", "mascara"):
                if k not in contenido:
                    raise ValueError(f"merge sin '{k}' (en {ubic})")
            out.append(MergeSpec(contenido["nombre"], contenido["imagen"], contenido["mascara"],
                                 contenido.get("estrategia", "imagen_mascara")))
        else:
            if not isinstance(contenido, list):
                raise ValueError(f"el bloque '{clave}' debe ser una lista de pasos (en {ubic})")
            out.append(BloqueSpec(clave, tuple(_paso(p, f"{ubic}[{j}]") for j, p in enumerate(contenido))))
    return tuple(out)


def desde_dict(d: Mapping[str, Any]) -> Resultado[PipelineSpec, ErrorPipeline]:
    try:
        if not isinstance(d, Mapping):
            return _error("el YAML debe ser un mapa en la raíz")
        if "modo" in d:
            modo = ModoEjecucion.desde_texto(d["modo"])
        else:   # compatibilidad: modo_estricto: true|false
            modo = ModoEjecucion.ESTRICTO if d.get("modo_estricto") else ModoEjecucion.SUAVE
        extras = {k: v for k, v in d.items() if k not in _CLAVES_CONOCIDAS}
        return Ok(PipelineSpec(nombre=str(d.get("nombre_pipeline", "pipeline")), modo=modo,
                               etapas=_elementos(d.get("etapas", []), "etapas"), extras=extras))
    except (ValueError, TypeError) as e:
        return _error(str(e))


def leer_yaml(fuente: str | Path) -> Resultado[PipelineSpec, ErrorPipeline]:
    """`fuente` es una ruta a un .yaml o el texto YAML mismo."""
    try:
        texto = Path(fuente).read_text(encoding="utf-8") if _es_ruta(fuente) else str(fuente)
        return desde_dict(yaml.safe_load(texto))
    except (OSError, yaml.YAMLError) as e:
        return _error(f"no se pudo leer el YAML: {e}", str(fuente)[:80])


def _es_ruta(x: Any) -> bool:
    if isinstance(x, Path):
        return True
    return isinstance(x, str) and "\n" not in x and len(x) < 1024 and Path(x).suffix.lower() in (".yaml", ".yml")


# ---------------------------------------------------------------------
def _paso_a_dict(p: PasoSpec) -> Dict[str, Any]:
    d: Dict[str, Any] = {"metodo": p.metodo}
    if p.dominio:         d["dominio"] = p.dominio
    d["canal"] = list(p.canal) if isinstance(p.canal, tuple) else p.canal
    if p.tipo_aplicacion: d["tipo_aplicacion"] = p.tipo_aplicacion
    if p.params:          d["params"] = dict(p.params)
    if p.anchor:          d["anchor"] = p.anchor
    if p.nombre:          d["nombre"] = p.nombre
    if p.entradas:        d["entradas"] = dict(p.entradas)
    return d


def _elem_a_dict(e: ElementoSpec) -> Dict[str, Any]:
    if isinstance(e, BloqueSpec):
        return {e.etiqueta: [_paso_a_dict(p) for p in e.pasos]}
    if isinstance(e, SplitSpec):
        d: Dict[str, Any] = {"nombre": e.nombre}
        if e.desde: d["desde"] = e.desde
        d["etapas"] = [_elem_a_dict(x) for x in e.etapas]
        return {"split": d}
    return {"merge": {"nombre": e.nombre, "estrategia": e.estrategia, "imagen": e.imagen, "mascara": e.mascara}}


def a_dict(spec: PipelineSpec) -> Dict[str, Any]:
    return {"nombre_pipeline": spec.nombre, "modo": spec.modo.value, **spec.extras,
            "etapas": [_elem_a_dict(e) for e in spec.etapas]}


def escribir_yaml(spec: PipelineSpec, ruta: str | Path | None = None) -> str:
    texto = yaml.safe_dump(a_dict(spec), allow_unicode=True, sort_keys=False, default_flow_style=False)
    if ruta is not None:
        Path(ruta).write_text(texto, encoding="utf-8")
    return texto
