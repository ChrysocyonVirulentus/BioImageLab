"""
Escritores.py — Persistencia de los productos del pipeline.

ROL
    Los DataFrames (TABLA) son lo más importante que produce un pipeline: un .tsv/.csv que el usuario
    puede volver a graficar en otro software. Las figuras se guardan a 300 dpi (png/svg).

SE CONECTA CON
    - servicio/Servicio_Pipeline.py → escribe toda TABLA producida y la bitácora de cada imagen.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pandas as pd

FORMATOS_TABLA = ("tsv", "csv")


def guardar_tabla(df: pd.DataFrame, ruta_sin_extension: str | Path, formato: str = "tsv") -> Path:
    if formato not in FORMATOS_TABLA:
        raise ValueError(f"formato de tabla '{formato}' inválido; opciones: {FORMATOS_TABLA}")
    ruta = Path(f"{ruta_sin_extension}.{formato}")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, sep="\t" if formato == "tsv" else ",", index=False)
    return ruta


FORMATOS_FIGURA = ("png", "jpg", "svg", "pdf")


def guardar_figura(fig, ruta_sin_extension: str | Path, formatos: Iterable[str] = ("png",), dpi: int = 300) -> List[Path]:
    """
    Guarda `fig` en cada formato pedido (png, jpg, svg, pdf) con el `dpi` indicado. Conserva los colores
    de fondo del estilo con el que se creó la figura. svg y pdf son vectoriales: el dpi solo afecta a lo rasterizado.
    """
    base = Path(ruta_sin_extension)
    base.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for f in formatos:
        f = f.lower().lstrip(".")
        f = "jpg" if f == "jpeg" else f
        if f not in FORMATOS_FIGURA:
            raise ValueError(f"formato de figura '{f}' inválido; opciones: {FORMATOS_FIGURA}")
        ruta = Path(f"{base}.{f}")
        extra = {"pil_kwargs": {"quality": 95}} if f == "jpg" else {}
        fig.savefig(ruta, dpi=dpi, bbox_inches="tight", **extra)
        out.append(ruta)
    return out
