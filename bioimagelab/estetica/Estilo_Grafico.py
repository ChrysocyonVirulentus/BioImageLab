"""
Estilo_Grafico.py — El ESTILO de un gráfico como dato (serializable a JSON).

ROL
    Un `EstiloGrafico` describe cómo se ve una figura: colores de fondo/texto/ejes/rejilla, paleta,
    fuentes (familia y tamaños de título, subtítulo, ejes, ticks, leyenda), layout (tamaño, dpi), líneas,
    estilo de ejes y colormap de imágenes. Es una estructura de datos pura e inmutable que:

        - se pide por flags en el CLI / formulario web (`con_overrides`),
        - se elige entre presets (matrix, luxury_minimal_neon, otonal, iwanttopublish, ...),
        - se guarda y se comparte como JSON (`guardar_json` / `cargar_json`),
        - se traduce a cada herramienta de graficación (estetica/Exportadores_Estilo.py):
              matplotlib + seaborn · ggplot2 (R) · gnuplot · CSS/JS para una web interactiva.

    Reemplaza a la antigua `Estetica` (y a la `EsteticaGrafico` de bioimagenes.py, que ya no existía).
    Los nombres de los campos que usaban los plots (`paleta.primario`, `fuentes.tamano_titulo`,
    `layout.dpi`, `figsize()`, `color()`, `cmap()`, `aplicar_tema()`...) se conservan, de modo que
    `metodos/analizador/plots/*` funciona sin cambios con cualquier estilo.

SE CONECTA CON
    - estetica/Registro_Estilos.py   → presets JSON, estilos del usuario, overrides desde flags.
    - estetica/Exportadores_Estilo.py → ggplot/gnuplot/CSS/JS.
    - metodos/analizador/plots/*, metodos/analizador/exportacion/bioimagenes.py → reciben un EstiloGrafico.
    - servicio/Servicio_Pipeline.py y cli/Aplicacion_Cli.py → eligen el estilo de las figuras del pipeline.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

VERSION_ESQUEMA = 1


# =====================================================================
# Colormaps propios:  "gradient:#000000,#00FF41"  → degradé entre esos colores
# =====================================================================
def resolver_cmap(nombre: str) -> str:
    """
    Devuelve un nombre de colormap que matplotlib conoce. Además de los nombres de matplotlib
    ("viridis", "magma"...), acepta degradés propios escritos como  "gradient:#RRGGBB,#RRGGBB[,...]"
    (los registra al vuelo). Así un preset puede pedir "negro → verde neón" en un JSON.
    """
    if not nombre.startswith("gradient:"):
        return nombre
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap
    colores = [c.strip() for c in nombre[len("gradient:"):].split(",") if c.strip()]
    if len(colores) < 2:
        raise ValueError(f"un degradé necesita al menos 2 colores: '{nombre}'")
    clave = "bil_" + "_".join(c.lstrip("#").lower() for c in colores)
    if clave not in matplotlib.colormaps:
        matplotlib.colormaps.register(LinearSegmentedColormap.from_list(clave, colores), name=clave)
    return clave


# =====================================================================
# COMPONENTES
# =====================================================================
@dataclass(frozen=True)
class Colores:
    """Colores estructurales de la figura (no los de los datos: esos están en PaletaColores)."""
    fondo:       str = "#FFFFFF"   # fondo de la figura
    fondo_ejes:  str = "#FFFFFF"   # fondo del área de ploteo
    texto:       str = "#000000"   # títulos, etiquetas, ticks, leyenda
    ejes:        str = "#000000"   # líneas de los ejes
    rejilla:     str = "#E0E0E0"   # líneas de la rejilla


@dataclass(frozen=True)
class PaletaColores:
    """Colores de los datos: categóricos y mapas continuos."""
    primario:    str = "#2E86AB"
    secundario:  str = "#A23B72"
    terciario:   str = "#F18F01"
    cuaternario: str = "#C73E1D"
    quinario:    str = "#3B1F2B"

    continuo:   str = "viridis"     # colormap matplotlib para magnitudes
    divergente: str = "RdBu_r"      # para datos con centro (correlaciones, diferencias)
    secuencial: str = "plasma"

    categorico: Tuple[str, ...] = (
        "#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33",
        "#A65628", "#F781BF", "#999999", "#66C2A5", "#FC8D62", "#8DA0CB",
    )

    def color_etiqueta(self, idx: int) -> str:
        return self.categorico[idx % len(self.categorico)]

    def ciclo(self) -> List[str]:
        """Orden de colores para series: primarios primero, luego los categóricos."""
        return [self.primario, self.secundario, self.terciario, self.cuaternario, self.quinario, *self.categorico]


@dataclass(frozen=True)
class Fuentes:
    """Tipografía. `familia` puede ser genérica (serif, sans-serif, monospace) o un nombre concreto;
    `alternativas` se prueban en orden si la primera no está instalada."""
    familia:         str = "sans-serif"
    alternativas:    Tuple[str, ...] = ()
    familia_titulo:  Optional[str] = None
    tamano_titulo:   int = 14
    tamano_subtitulo: int = 12
    tamano_etiqueta: int = 10      # etiquetas de ejes
    tamano_tick:     int = 9
    tamano_leyenda:  int = 9
    tamano_anotacion: int = 8
    peso_titulo:     str = "bold"
    peso_subtitulo:  str = "normal"

    def lista_familias(self) -> List[str]:
        return [self.familia, *self.alternativas]


@dataclass(frozen=True)
class Layout:
    figsize_default:  Tuple[float, float] = (8, 6)
    figsize_ancho:    Tuple[float, float] = (12, 5)
    figsize_alto:     Tuple[float, float] = (6, 10)
    figsize_cuadrado: Tuple[float, float] = (7, 7)
    dpi:              int = 150
    padding:          float = 0.3
    tight_layout:     bool = True


@dataclass(frozen=True)
class EstiloLinea:
    ancho:           float = 1.5
    estilo:          str = "-"
    marcador:        Optional[str] = None
    tamano_marcador: float = 6.0
    alpha:           float = 0.9


@dataclass(frozen=True)
class Ejes:
    rejilla:            bool = False
    rejilla_estilo:     str = "-"
    rejilla_alpha:      float = 0.6
    spines_superior_derecho: bool = True     # False = estilo "minimal" (solo ejes izquierdo e inferior)
    grosor:             float = 0.8


@dataclass(frozen=True)
class ImagenEstilo:
    cmap:               str = "gray"         # colormap para imágenes de microscopía (QC, paneles)
    mascara_alpha:      float = 0.35
    overlay_linewidth:  float = 1.0


# =====================================================================
# ESTILO COMPLETO
# =====================================================================
@dataclass(frozen=True)
class EstiloGrafico:
    nombre:      str = "base"
    descripcion: str = "Estilo base: fondo blanco, paleta azul/magenta."
    colores:     Colores = field(default_factory=Colores)
    paleta:      PaletaColores = field(default_factory=PaletaColores)
    fuentes:     Fuentes = field(default_factory=Fuentes)
    layout:      Layout = field(default_factory=Layout)
    linea:       EstiloLinea = field(default_factory=EstiloLinea)
    ejes:        Ejes = field(default_factory=Ejes)
    imagen:      ImagenEstilo = field(default_factory=ImagenEstilo)
    tema:        str = "default"            # estilo base de matplotlib ("dark_background", "ggplot"...)

    # ---- compatibilidad con la antigua `Estetica` --------------------------------
    @property
    def estilo_mascara_alpha(self) -> float:
        return self.imagen.mascara_alpha

    @property
    def estilo_overlay_linewidth(self) -> float:
        return self.imagen.overlay_linewidth

    def figsize(self, tipo: str = "default") -> Tuple[float, float]:
        return {"default": self.layout.figsize_default, "ancho": self.layout.figsize_ancho,
                "alto": self.layout.figsize_alto, "cuadrado": self.layout.figsize_cuadrado
                }.get(tipo, self.layout.figsize_default)

    def color(self, idx: int = 0, nombre: Optional[str] = None) -> str:
        if nombre:
            return getattr(self.paleta, nombre, self.paleta.primario)
        return self.paleta.color_etiqueta(idx)

    def cmap(self, tipo: str = "continuo") -> str:
        return resolver_cmap({"continuo": self.paleta.continuo, "divergente": self.paleta.divergente,
                              "secuencial": self.paleta.secuencial, "imagen": self.imagen.cmap
                              }.get(tipo, self.paleta.continuo))

    def con_tema(self, tema: str) -> "EstiloGrafico":
        return replace(self, tema=tema)

    def con_paleta(self, paleta: PaletaColores) -> "EstiloGrafico":
        return replace(self, paleta=paleta)

    def con_fuentes(self, fuentes: Fuentes) -> "EstiloGrafico":
        return replace(self, fuentes=fuentes)

    def con_layout(self, layout: Layout) -> "EstiloGrafico":
        return replace(self, layout=layout)

    # ---- matplotlib -----------------------------------------------------------------
    def aplicar_tema(self) -> None:
        """Aplica el estilo a matplotlib de forma global (efecto lateral, como antes)."""
        import matplotlib
        import matplotlib.style
        if self.tema != "default":
            try:
                matplotlib.style.use(self.tema)
            except (OSError, ValueError):
                pass
        from bioimagelab.estetica.Exportadores_Estilo import a_rcparams
        matplotlib.rcParams.update(a_rcparams(self))

    def contexto(self):
        """Context manager de matplotlib: el estilo vale solo dentro del `with` (sin efecto global)."""
        import matplotlib as mpl
        from bioimagelab.estetica.Exportadores_Estilo import a_rcparams
        return mpl.rc_context(rc=a_rcparams(self))

    # ---- serialización --------------------------------------------------------------
    def a_dict(self) -> Dict[str, Any]:
        d = _a_json(asdict(self))
        return {"version": VERSION_ESQUEMA, **d}

    @classmethod
    def desde_dict(cls, d: Mapping[str, Any]) -> "EstiloGrafico":
        """Acepta JSON parcial: lo que falte toma el valor por defecto. Una clave desconocida es un error."""
        d = dict(d)
        version = d.pop("version", VERSION_ESQUEMA)
        if version != VERSION_ESQUEMA:
            raise ValueError(f"versión de esquema de estilo {version} no soportada (esperada {VERSION_ESQUEMA})")
        return _construir(cls, d, "estilo")

    def a_json(self) -> str:
        return json.dumps(self.a_dict(), ensure_ascii=False, indent=2)

    def guardar_json(self, ruta: str | Path) -> Path:
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(self.a_json(), encoding="utf-8")
        return ruta

    @classmethod
    def cargar_json(cls, ruta: str | Path) -> "EstiloGrafico":
        return cls.desde_dict(json.loads(Path(ruta).read_text(encoding="utf-8")))

    # ---- overrides (flags del CLI / formulario web) ----------------------------------
    def con_overrides(self, **cambios: Any) -> "EstiloGrafico":
        """
        Devuelve un estilo nuevo con los cambios aplicados. Acepta ALIAS amigables y claves con punto:

            fuente="Courier New"      → fuentes.familia            tamano_titulo=18  → fuentes.tamano_titulo
            tamano_subtitulo=12       → fuentes.tamano_subtitulo   tamano_ejes=11    → fuentes.tamano_etiqueta
            tamano_ticks=9            → fuentes.tamano_tick        tamano_leyenda=9  → fuentes.tamano_leyenda
            paleta="#f00,#0f0,#00f"   → paleta.categorico (y primarios) · también lista
            fondo, texto, ejes_color, rejilla_color → colores.*    cmap → imagen.cmap
            dpi=300                   → layout.dpi                 figsize="8x6"     → layout.figsize_default
            grosor_linea=2            → linea.ancho                rejilla=True      → ejes.rejilla
            "fuentes.peso_titulo"="normal" (cualquier ruta seccion.campo)
        Valores None se ignoran (un flag no dado no pisa el preset).
        """
        est = self
        for clave, valor in cambios.items():
            if valor is None:
                continue
            est = _aplicar_override(est, clave, valor)
        return est


# =====================================================================
# Internos: (de)serialización genérica y overrides
# =====================================================================
def _a_json(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _a_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_a_json(v) for v in x]
    return x


def _construir(cls, d: Mapping[str, Any], donde: str):
    """dict → dataclass (recursivo). Valida claves y convierte listas en tuplas donde el campo es tupla."""
    validos = {f.name: f for f in fields(cls)}
    desconocidas = set(d) - set(validos)
    if desconocidas:
        raise ValueError(f"claves desconocidas en '{donde}': {sorted(desconocidas)}. Válidas: {sorted(validos)}")
    kwargs = {}
    for nombre, valor in d.items():
        tipo = validos[nombre].type
        tipo_str = tipo if isinstance(tipo, str) else getattr(tipo, "__name__", str(tipo))
        clase_hija = _CLASES.get(tipo_str)
        if clase_hija is not None and isinstance(valor, Mapping):
            kwargs[nombre] = _construir(clase_hija, valor, f"{donde}.{nombre}")
        elif isinstance(valor, list):
            kwargs[nombre] = tuple(valor)
        else:
            kwargs[nombre] = valor
    return cls(**kwargs)


_CLASES = {"Colores": Colores, "PaletaColores": PaletaColores, "Fuentes": Fuentes, "Layout": Layout,
           "EstiloLinea": EstiloLinea, "Ejes": Ejes, "ImagenEstilo": ImagenEstilo}

_ALIAS = {
    "fuente": "fuentes.familia", "familia": "fuentes.familia", "fuente_titulo": "fuentes.familia_titulo",
    "tamano_titulo": "fuentes.tamano_titulo", "tamano_subtitulo": "fuentes.tamano_subtitulo",
    "tamano_ejes": "fuentes.tamano_etiqueta", "tamano_etiqueta": "fuentes.tamano_etiqueta",
    "tamano_ticks": "fuentes.tamano_tick", "tamano_tick": "fuentes.tamano_tick",
    "tamano_leyenda": "fuentes.tamano_leyenda", "tamano_anotacion": "fuentes.tamano_anotacion",
    "peso_titulo": "fuentes.peso_titulo",
    "fondo": "colores.fondo", "fondo_ejes": "colores.fondo_ejes", "texto": "colores.texto",
    "ejes_color": "colores.ejes", "rejilla_color": "colores.rejilla",
    "cmap": "imagen.cmap", "cmap_continuo": "paleta.continuo", "cmap_divergente": "paleta.divergente",
    "dpi": "layout.dpi", "grosor_linea": "linea.ancho", "rejilla": "ejes.rejilla",
    "tema": "tema", "nombre": "nombre",
}


def _aplicar_override(est: EstiloGrafico, clave: str, valor: Any) -> EstiloGrafico:
    if clave == "paleta":
        colores = _a_lista_colores(valor)
        p = est.paleta
        primarios = {n: c for n, c in zip(("primario", "secundario", "terciario", "cuaternario", "quinario"), colores)}
        return replace(est, paleta=replace(p, categorico=tuple(colores), **primarios))
    if clave == "figsize":
        ancho, alto = (float(v) for v in (valor.lower().split("x") if isinstance(valor, str) else valor))
        return replace(est, layout=replace(est.layout, figsize_default=(ancho, alto)))
    ruta = _ALIAS.get(clave, clave)
    partes = ruta.split(".")
    if len(partes) == 1:
        if partes[0] not in {f.name for f in fields(est)}:
            raise ValueError(f"override desconocido '{clave}'. Alias: {sorted(_ALIAS)} o `seccion.campo`")
        return replace(est, **{partes[0]: valor})
    if len(partes) != 2 or partes[0] not in {f.name for f in fields(est) if is_dataclass(getattr(est, f.name))}:
        raise ValueError(f"override desconocido '{clave}'. Alias: {sorted(_ALIAS)} o `seccion.campo`")
    seccion = getattr(est, partes[0])
    if partes[1] not in {f.name for f in fields(seccion)}:
        raise ValueError(f"'{partes[0]}' no tiene el campo '{partes[1]}'. Campos: {[f.name for f in fields(seccion)]}")
    actual = getattr(seccion, partes[1])
    return replace(est, **{partes[0]: replace(seccion, **{partes[1]: _convertir_como(actual, valor)})})


def _convertir_como(actual: Any, nuevo: Any) -> Any:
    """Convierte el valor (típicamente texto de un flag) al tipo del campo que reemplaza."""
    if isinstance(actual, bool):
        return nuevo if isinstance(nuevo, bool) else str(nuevo).lower() in ("1", "true", "si", "sí", "yes", "on")
    if isinstance(actual, int) and not isinstance(actual, bool):
        return int(float(nuevo))
    if isinstance(actual, float):
        return float(nuevo)
    if isinstance(actual, tuple):
        return tuple(_a_lista_colores(nuevo)) if isinstance(nuevo, str) else tuple(nuevo)
    return nuevo


def _a_lista_colores(valor: Any) -> List[str]:
    colores = [c.strip() for c in valor.split(",")] if isinstance(valor, str) else list(valor)
    colores = [c for c in colores if c]
    if not colores:
        raise ValueError("la paleta no puede estar vacía")
    return colores
