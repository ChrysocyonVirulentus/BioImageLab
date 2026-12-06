"""
Estetica.py — Compatibilidad: la estética de los plots ahora vive en `bioimagelab.estetica`.

ROL
    Los plots (Plots_Estadisticos, Plots_Imagen, Plots_Modelos) reciben un objeto "estética". Antes era
    una dataclass fija en este archivo; ahora es un `EstiloGrafico` (JSON, presets, exportable a
    ggplot/gnuplot/web). Este módulo conserva los nombres históricos para no tocar los plots:

        Estetica               = EstiloGrafico
        estetica_publicacion() = preset "iwanttopublish"
        estetica_oscuro()      = preset "oscuro"

    Para elegir otro estilo:  cargar_estilo("matrix").unwrap()  (ver bioimagelab/estetica/Registro_Estilos.py)
"""
from bioimagelab.estetica.Estilo_Grafico import (Colores, Ejes, EstiloGrafico, EstiloLinea, Fuentes, ImagenEstilo,  # noqa: F401
                                                  Layout, PaletaColores)
from bioimagelab.estetica.Registro_Estilos import cargar_estilo

Estetica = EstiloGrafico


def estetica_publicacion() -> EstiloGrafico:
    """Estética lista para publicación científica (preset `iwanttopublish`)."""
    return cargar_estilo("iwanttopublish").unwrap()


def estetica_oscuro() -> EstiloGrafico:
    """Estética con fondo oscuro para presentaciones (preset `oscuro`)."""
    return cargar_estilo("oscuro").unwrap()
