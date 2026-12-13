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
    (ejecución y sesión tiempo real: siguiente paso; el servicio ya las ofrece.)

SE CONECTA CON
    - servicio/Servicio_Pipeline.py y cli/Trie_Prefijos.py.
"""
from __future__ import annotations

from bioimagelab.cli.Trie_Prefijos import IndiceCatalogo
from bioimagelab.especificacion.Especificacion_Pipeline import BloqueSpec, PasoSpec, PipelineSpec
from bioimagelab.especificacion.Yaml_Pipeline import escribir_yaml, leer_yaml
from bioimagelab.nucleo.Registro_Metodos import ErrorRegistro, MetadatosMetodo
from bioimagelab.servicio.Servicio_Pipeline import ServicioPipeline


def metodo_a_dict(m: MetadatosMetodo) -> dict:
    return {"dominio": m.dominio, "nombre": m.nombre, "resumen": m.resumen, "salida": m.salida.value,
            "ejecutable": m.ejecutable, "motivo": m.motivo_no_ejecutable,
            "puertos": [{"nombre": p.nombre, "tipo": p.tipo.value, "requerido": p.requerido} for p in m.puertos],
            "parametros": [{"nombre": p.nombre, "requerido": p.requerido,
                            "default": None if p.requerido else repr(p.default),
                            "valor_provisorio": repr(m.defaults_provisorios[p.nombre]) if p.nombre in m.defaults_provisorios else None}
                           for p in (*m.parametros, *m.opciones_llamada)]}


def crear_app():
    from fastapi import FastAPI, HTTPException      # import perezoso: la dependencia es opcional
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

    return app


try:                      # `uvicorn bioimagelab.api.Esqueleto_Api:app`
    app = crear_app()
except ImportError:       # fastapi no instalado: el resto del paquete sigue funcionando
    app = None
