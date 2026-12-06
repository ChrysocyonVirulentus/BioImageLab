"""
Registro_Estilos.py — Dónde viven los estilos y cómo se piden.

ROL
    Resuelve una REFERENCIA a un `EstiloGrafico`. Una referencia puede ser:
        - el nombre de un preset del paquete          ("matrix", "luxury_minimal_neon", "otonal", "iwanttopublish", ...)
        - el nombre de un estilo guardado por el usuario (carpeta del usuario, ver `carpeta_usuario`)
        - la ruta a un archivo .json
        - un dict (p. ej. un bloque `estilo:` incrustado en el YAML del pipeline) o un EstiloGrafico

    y permite luego ajustarlo con overrides (los flags del CLI) y guardarlo como estilo propio.

    Carpeta de estilos del usuario: variable de entorno BIOIMAGEN_ESTILOS o ~/.bioimagen/estilos

SE CONECTA CON
    - estetica/Estilo_Grafico.py (el tipo), estetica/Exportadores_Estilo.py (exportar a otras herramientas).
    - servicio/Servicio_Pipeline.py y cli/Aplicacion_Cli.py (graficar, estilos).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Mapping, Optional, Union

from bioimagelab.estetica import Exportadores_Estilo as X
from bioimagelab.estetica.Estilo_Grafico import EstiloGrafico
from bioimagelab.nucleo.Either_Result import Err, ErrorPipeline, Ok, Resultado

_DIR_PRESETS = Path(__file__).parent / "presets"
FORMATOS_EXPORTACION = ("json", "matplotlib", "seaborn", "ggplot", "gnuplot", "css", "web")

Referencia = Union[str, Path, Mapping[str, Any], EstiloGrafico, None]


@dataclass(frozen=True)
class InfoEstilo:
    nombre:      str
    origen:      str            # "preset" | "usuario"
    descripcion: str
    ruta:        Path


def carpeta_usuario() -> Path:
    return Path(os.environ.get("BIOIMAGEN_ESTILOS") or Path.home() / ".bioimagen" / "estilos")


def listar_estilos() -> List[InfoEstilo]:
    out: List[InfoEstilo] = []
    for origen, carpeta in (("preset", _DIR_PRESETS), ("usuario", carpeta_usuario())):
        for ruta in sorted(carpeta.glob("*.json")) if carpeta.exists() else []:
            try:
                desc = json.loads(ruta.read_text(encoding="utf-8")).get("descripcion", "")
            except (OSError, ValueError):
                desc = "(JSON ilegible)"
            out.append(InfoEstilo(ruta.stem, origen, desc, ruta))
    return out


def cargar_estilo(ref: Referencia = "base") -> Resultado[EstiloGrafico, ErrorPipeline]:
    """Resuelve una referencia (ver docstring del módulo). Nunca lanza: devuelve Ok/Err."""
    def _err(msg: str) -> Err:
        return Err(ErrorPipeline(etapa="estilo", mensaje=msg, contrato="el estilo debe ser un preset, un .json o un dict válido"))
    try:
        if ref is None:
            ref = "base"
        if isinstance(ref, EstiloGrafico):
            return Ok(ref)
        if isinstance(ref, Mapping):
            if "base" in ref:          # {base: matrix, fuente: "Courier New", tamano_titulo: 16}  (como los flags del CLI)
                resto = {k: v for k, v in ref.items() if k != "base"}
                return cargar_estilo(ref["base"]).map(lambda e: e.con_overrides(**resto))
            return Ok(EstiloGrafico.desde_dict(ref))
        texto = str(ref)
        if texto.lower().endswith(".json") or os.sep in texto:
            ruta = Path(texto)
            if not ruta.exists():
                return _err(f"no existe el archivo de estilo: {ruta}")
            return Ok(EstiloGrafico.cargar_json(ruta))
        for info in listar_estilos()[::-1]:          # un estilo del usuario con el mismo nombre pisa al preset
            if info.nombre == texto:
                return Ok(EstiloGrafico.cargar_json(info.ruta))
        import difflib
        sug = difflib.get_close_matches(texto, [i.nombre for i in listar_estilos()], n=3)
        return _err(f"estilo '{texto}' inexistente. Disponibles: {[i.nombre for i in listar_estilos()]}"
                    + (f" ¿Quisiste decir {sug}?" if sug else ""))
    except (ValueError, TypeError, OSError) as e:
        return _err(str(e))


def guardar_estilo(estilo: EstiloGrafico, nombre: Optional[str] = None, ruta: str | Path | None = None) -> Path:
    """Guarda como JSON: en `ruta` si se da, o en la carpeta del usuario con ese `nombre`."""
    if nombre:
        estilo = estilo.con_overrides(nombre=nombre)       # el JSON lleva el nombre nuevo, no el del preset base
    if ruta is None:
        ruta = carpeta_usuario() / f"{estilo.nombre}.json"
    return estilo.guardar_json(ruta)


def exportar_estilo(estilo: EstiloGrafico, formato: str, terminal: str = "pngcairo") -> str:
    """Texto del estilo traducido a `formato` (ver FORMATOS_EXPORTACION)."""
    if formato == "json":       return estilo.a_json()
    if formato == "matplotlib": return X.a_mplstyle(estilo)
    if formato == "seaborn":    return X.a_seaborn_py(estilo)
    if formato == "ggplot":     return X.a_ggplot_r(estilo)
    if formato == "gnuplot":    return X.a_gnuplot(estilo, terminal)
    if formato == "css":        return X.a_css(estilo)
    if formato == "web":        return X.a_web_json(estilo)
    raise ValueError(f"formato '{formato}' inválido; opciones: {FORMATOS_EXPORTACION}")


EXTENSION_EXPORTACION = {"json": "json", "matplotlib": "mplstyle", "seaborn": "py", "ggplot": "R",
                         "gnuplot": "gp", "css": "css", "web": "json"}
