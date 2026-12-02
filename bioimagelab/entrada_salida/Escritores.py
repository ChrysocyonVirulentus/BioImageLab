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


def guardar_figura(fig, ruta_sin_extension: str | Path, formatos: Iterable[str] = ("png",), dpi: int = 300) -> List[Path]:
    base = Path(ruta_sin_extension)
    base.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for f in formatos:
        ruta = Path(f"{base}.{f}")
        fig.savefig(ruta, dpi=dpi, bbox_inches="tight")
        out.append(ruta)
    return out
