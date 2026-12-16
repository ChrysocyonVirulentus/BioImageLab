"""
Esqueleto_Api.py — Frontera HTTP para un frontend web sencillo (FastAPI, dependencia OPCIONAL).

ROL
    Arma la app y le suma los routers; no tiene endpoints propios. Cada endpoint es una llamada al
    servicio + serialización a JSON; por eso el frontend web puede ser estático (HTML/JS) y desplegarse con
    `uvicorn bioimagelab.api.Esqueleto_Api:app`.

DÓNDE ESTÁ CADA COSA
    routers/Router_Metodos.py      GET  /metodos, /metodos/{dominio}/{nombre}
    routers/Router_Pipelines.py    POST /validar, /yaml/pasos · GET /ejemplos
    routers/Router_Ejecuciones.py  POST/GET/DELETE /ejecuciones, archivos y zip
    routers/Router_Frontend.py     GET  /  (+ /static con el css y el js de api/web/)
    Configuracion_Api.py           las carpetas (salida_web/, ejemplos/, web/)
    Dependencias_Api.py            el ServicioPipeline y el índice del catálogo, creados una sola vez
    Utilidades_Api.py              funciones puras (pares .ics/.ids, URLs, tablas combinadas…)
    (sesión interactiva, gráficos a posteriori y ejecución en segundo plano: siguientes pasos.)

SE CONECTA CON
    - servicio/Servicio_Pipeline.py y cli/Trie_Prefijos.py (a través de Dependencias_Api.py).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from bioimagelab.api import Configuracion_Api as cfg

try:      # FastAPI es opcional: si no está instalado, el resto del paquete sigue funcionando.
    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles

    from bioimagelab.api.routers import Router_Ejecuciones, Router_Frontend, Router_Metodos, Router_Pipelines
except ImportError:
    FastAPI = None


def crear_app():
    if FastAPI is None:
        raise ImportError("instalá las dependencias web: pip install -e .[web]")
    app = FastAPI(title="BioImageLab")
    app.include_router(Router_Metodos.router)
    app.include_router(Router_Pipelines.router)
    app.include_router(Router_Ejecuciones.router)
    app.include_router(Router_Frontend.router)
    app.mount("/static", StaticFiles(directory=cfg.DIR_WEB), name="static")
    return app


try:                      # `uvicorn bioimagelab.api.Esqueleto_Api:app`
    app = crear_app()
except ImportError:       # fastapi no instalado: el resto del paquete sigue funcionando
    app = None