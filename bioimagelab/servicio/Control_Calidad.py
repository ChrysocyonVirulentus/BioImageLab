"""
Control_Calidad.py — QC visual de un pipeline: qué hizo cada paso con la imagen.

ROL
    Toma el resultado de ejecutar un pipeline (las cajas Either de cada nodo) y produce:

        1. PANELES (metodos/analizador/exportacion/bioimagenes.py): una imagen por paso del DAG, en orden
           topológico, con su histograma y estadísticos — para VER que los pasos del .yaml se ejecutaron.
        2. UNA TABLA (`qc_pasos.tsv`) que lo DEMUESTRA con números, una fila por paso:
               valores_modificados : ¿los valores difieren de los de su entrada directa? (False = el paso no cambió nada)
               cambio_estructural  : diferencia media entre la imagen del paso y la ORIGINAL, ambas normalizadas a
                                     [0,1] (captura filtrado/segmentación; una normalización pura da ~0, pero sí
                                     marca valores_modificados=True)
               min, max, media, desvío, dtype, shape

    Se activa con `qc:` en el YAML, con `--qc` en el CLI, o llamando a `generar_qc` directamente.

SE CONECTA CON
    - motor/Ejecutor.py (ResultadoEjecucion: cajas, orden, grafo) y nucleo/Tipos_Dato.py (BioImagenData).
    - metodos/analizador/exportacion/bioimagenes.py (panel_transformaciones) y estetica/ (el estilo de los paneles).
    - servicio/Servicio_Pipeline.py → escribe qc_pasos_N.png|svg y qc_pasos.tsv junto al log.txt.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from bioimagelab.entrada_salida.Escritores import guardar_figura, guardar_tabla
from bioimagelab.motor.Ejecutor import ResultadoEjecucion
from bioimagelab.motor.Grafo_Pipeline import TipoNodo
from bioimagelab.nucleo.Either_Result import ErrorPipeline, Resultado, intentar
from bioimagelab.nucleo.Tipos_Dato import BioImagenData


@dataclass(frozen=True)
class ConfigQC:
    """
        activar          : si False, no se genera QC.
        canal            : canal a mostrar (índice o nombre). None = el canal del primer paso del pipeline.
        t, z             : instante y plano mostrados (se acotan al rango de cada imagen).
        pasos_por_figura : cuántos pasos entran en cada figura (el panel es una fila de N imágenes).
        umbral_cambio    : cambio estructural mínimo para decir que un paso "cambió la imagen".
    """
    activar:          bool = True
    canal:            Any = None
    t:                int = 0
    z:                int = 0
    pasos_por_figura: int = 5
    umbral_cambio:    float = 1e-6

    @classmethod
    def desde_dict(cls, d: Mapping[str, Any] | bool | None) -> "ConfigQC":
        if d is None or d is False:
            return cls(activar=False)
        if d is True:
            return cls()
        validos = set(cls.__dataclass_fields__)
        raros = set(d) - validos
        if raros:
            raise ValueError(f"claves desconocidas en `qc:` {sorted(raros)}; válidas: {sorted(validos)}")
        return cls(**d)


@dataclass
class ResultadoQC:
    figuras: List[Any] = field(default_factory=list)      # matplotlib Figure (una por tramo de pasos)
    tabla:   pd.DataFrame = field(default_factory=pd.DataFrame)


# ---------------------------------------------------------------------
def _indice_canal(bio: BioImagenData, canal: Any) -> int:
    if isinstance(canal, str) and canal in bio.canales:
        return bio.canales.index(canal)
    if isinstance(canal, int) and 0 <= canal < bio.dims.C:
        return canal
    return 0                                   # p. ej. una máscara de un solo canal


def _corte(bio: BioImagenData, canal: Any, t: int, z: int) -> np.ndarray:
    t, z = min(max(t, 0), bio.dims.T - 1), min(max(z, 0), bio.dims.Z - 1)
    return bio.datos[t, z, _indice_canal(bio, canal)].astype(np.float64)


def _normalizar(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return np.zeros_like(a) if hi == lo else (a - lo) / (hi - lo)


def _canal_de_referencia(res: ResultadoEjecucion, cfg: ConfigQC) -> Any:
    if cfg.canal is not None:
        return cfg.canal
    for id_ in res.orden:
        nodo = res.grafo.nodos[id_]
        if nodo.tipo is TipoNodo.METODO and nodo.canal is not None:
            c = nodo.canal
            return c[0] if isinstance(c, (list, tuple)) else c
    return 0


def _padre_imagen(res: ResultadoEjecucion, id_: str) -> Optional[str]:
    """El nodo del que el paso recibió su imagen (primer puerto cuyo origen produce una imagen)."""
    for a in res.grafo.entradas_de(id_):
        caja = res.cajas.get(a.origen)
        if caja is not None and caja.es_ok() and isinstance(caja.unwrap(), BioImagenData):
            return a.origen
    return None


# ---------------------------------------------------------------------
def generar_qc(res: ResultadoEjecucion, cfg: ConfigQC = ConfigQC(), estilo: Any = None) -> Resultado[ResultadoQC, ErrorPipeline]:
    """Construye los paneles y la tabla de QC. Un fallo (p. ej. sin pasos ejecutados) es un Err con el motivo."""
    from bioimagelab.estetica.Registro_Estilos import cargar_estilo
    from bioimagelab.metodos.analizador.exportacion.bioimagenes import panel_transformaciones

    def _construir() -> ResultadoQC:
        est = cargar_estilo(estilo).unwrap()
        canal = _canal_de_referencia(res, cfg)
        pasos: List[Tuple[str, BioImagenData]] = [
            (id_, res.cajas[id_].unwrap()) for id_ in res.orden
            if id_ in res.cajas and res.cajas[id_].es_ok() and isinstance(res.cajas[id_].unwrap(), BioImagenData)]
        if len(pasos) < 1:
            raise ValueError("no hay ningún paso con imagen para mostrar (¿falló todo el pipeline?)")

        original = _corte(pasos[0][1], canal, cfg.t, cfg.z)
        cortes, etiquetas, filas = [], [], []
        for i, (id_, bio) in enumerate(pasos):
            c = _corte(bio, canal, cfg.t, cfg.z)
            padre = _padre_imagen(res, id_)
            nodo = res.grafo.nodos[id_]
            if padre is None:                                       # el nodo de entrada
                valores_mod, cambio_ref = False, 0.0
            else:
                c_padre = _corte(res.cajas[padre].unwrap(), canal, cfg.t, cfg.z)
                valores_mod = (c.shape != c_padre.shape) or (not np.array_equal(c, c_padre)) or \
                              (bio.datos.dtype != res.cajas[padre].unwrap().datos.dtype)
                cambio_ref = float(np.abs(_normalizar(c) - _normalizar(original)).mean()) \
                    if c.shape == original.shape else float("nan")
            cortes.append(c)
            etiquetas.append("entrada (original)" if padre is None and nodo.tipo is TipoNodo.ENTRADA
                             else f"{nodo.metodo}\n[{bio.rol.value}]")
            filas.append({"orden": i, "nodo": id_, "metodo": nodo.clave_metodo if nodo.metodo else "entrada",
                          "rol": bio.rol.value, "canal_mostrado": bio.canales[_indice_canal(bio, canal)],
                          "valores_modificados": bool(valores_mod),
                          "cambio_estructural": cambio_ref,
                          "cambio_la_imagen": bool(cambio_ref > cfg.umbral_cambio) if padre is not None else False,
                          "min": float(c.min()), "max": float(c.max()), "media": float(c.mean()), "desvio": float(c.std()),
                          "dtype": str(bio.datos.dtype), "shape": "x".join(map(str, bio.datos.shape))})
        n = max(1, cfg.pasos_por_figura)
        tramos = [slice(i, i + n) for i in range(0, len(cortes), n)]
        figuras = []
        for k, sl in enumerate(tramos, start=1):
            fig, _ = panel_transformaciones(
                cortes[sl], etiquetas[sl], estetica=est, mostrar=False, cmap=est.cmap("imagen"),
                titulo_general=f"QC — {res.grafo.nombre} — canal {canal}, t={cfg.t}, z={cfg.z}"
                               + (f"  ({k}/{len(tramos)})" if len(tramos) > 1 else ""))
            figuras.append(fig)
        return ResultadoQC(figuras, pd.DataFrame(filas))

    return intentar(_construir, etapa="control de calidad")()


def guardar_qc(qc: ResultadoQC, destino: Path, formatos=("png",), dpi: Optional[int] = None,
               formato_tabla: str = "tsv") -> List[Path]:
    """Escribe `qc_pasos.tsv` y `qc_pasos_N.<formato>` en `destino`; cierra las figuras."""
    import matplotlib.pyplot as plt
    archivos = [guardar_tabla(qc.tabla, destino / "qc_pasos", formato_tabla)]
    for k, fig in enumerate(qc.figuras, start=1):
        archivos += guardar_figura(fig, destino / f"qc_pasos_{k}", formatos, dpi or 150)
        plt.close(fig)
    return archivos
