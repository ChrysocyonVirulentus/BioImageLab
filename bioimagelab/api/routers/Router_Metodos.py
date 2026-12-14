"""
Router_Metodos.py — El catálogo de métodos.

    GET /metodos?prefijo=&dominio=   catálogo (el frontend puede autocompletar con el mismo trie)
    GET /metodos/{dominio}/{nombre}  documentación, puertos y parámetros (formulario dinámico)
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from bioimagelab.api.Dependencias_Api import obtener_indice, obtener_servicio
from bioimagelab.api.Utilidades_Api import metodo_a_dict
from bioimagelab.nucleo.Registro_Metodos import ErrorRegistro

router = APIRouter(tags=["métodos"])


@router.get("/metodos")
def metodos(prefijo: str = "", dominio: str | None = None):
    ms = [m for m in obtener_indice().metodos(prefijo) if not dominio or m.dominio == dominio]
    return [metodo_a_dict(m) for m in ms]


@router.get("/metodos/{dominio}/{nombre}")
def metodo(dominio: str, nombre: str):
    try:
        return metodo_a_dict(obtener_servicio().documentar(nombre, dominio))
    except ErrorRegistro as e:
        raise HTTPException(404, str(e))