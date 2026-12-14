"""
Dependencias_Api.py — El servicio y el índice del catálogo, creados UNA sola vez y compartidos por los routers.

`lru_cache` hace que la primera llamada cree el objeto y las siguientes devuelvan el mismo.
"""
from functools import lru_cache

from bioimagelab.cli.Trie_Prefijos import IndiceCatalogo
from bioimagelab.servicio.Servicio_Pipeline import ServicioPipeline


@lru_cache
def obtener_servicio() -> ServicioPipeline:
    return ServicioPipeline()


@lru_cache
def obtener_indice() -> IndiceCatalogo:
    return IndiceCatalogo(obtener_servicio().registro)