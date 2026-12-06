"""
Tablas.py — Lectura de las tablas persistidas (.tsv / .csv) para graficarlas a posteriori.

ROL
    Las TABLAS que produce un pipeline se guardan como .tsv/.csv. Este módulo las vuelve a leer
    como DataFrame, de modo que los gráficos puedan pedirse DESPUÉS de ejecutar uno o varios pipelines,
    sin recalcular nada (CLI: `bioimagen graficar`; web: un endpoint equivalente).

SE CONECTA CON
    - servicio/Servicio_Pipeline.py → `graficar` lee la tabla y llama a un método del dominio `graficos`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from bioimagelab.nucleo.Either_Result import ErrorPipeline, Resultado, intentar


def _leer(ruta: Path) -> pd.DataFrame:
    sufijo = ruta.suffix.lower()
    if sufijo == ".tsv":
        df = pd.read_csv(ruta, sep="\t")
    elif sufijo == ".csv":
        df = pd.read_csv(ruta)
    else:                                  # extensión desconocida: se detecta el separador
        df = pd.read_csv(ruta, sep=None, engine="python")
    if df.empty:
        raise ValueError("la tabla está vacía")
    return df


def leer_tabla(ruta: str | Path) -> Resultado[pd.DataFrame, ErrorPipeline]:
    """Lee un .tsv/.csv como DataFrame. Un archivo inexistente o ilegible es un Err, no una excepción."""
    ruta = Path(ruta)
    if not ruta.exists():
        return intentar(lambda: (_ for _ in ()).throw(FileNotFoundError(f"no existe la tabla: {ruta}")),
                        etapa="lectura de tabla", ruta=ruta)()
    return intentar(_leer, etapa="lectura de tabla", ruta=ruta)(ruta)
