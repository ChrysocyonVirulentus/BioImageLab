"""
Router_Frontend.py — La página web.

    GET /            el frontend (api/web/index.html)
    /static/...      css, js e imágenes de api/web/ (se monta en Esqueleto_Api.crear_app)
"""
from fastapi import APIRouter
from fastapi.responses import FileResponse

from bioimagelab.api import Configuracion_Api as cfg

router = APIRouter(include_in_schema=False)


@router.get("/")
def inicio():
    return FileResponse(cfg.DIR_WEB / "index.html")