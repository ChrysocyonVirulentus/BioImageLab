"""
Exportadores_Estilo.py — Traduce un EstiloGrafico a cada herramienta de graficación.

ROL
    Un estilo se define UNA vez (JSON) y se usa en:

        a_rcparams / a_mplstyle  → matplotlib            (lo que usan los plots del proyecto)
        a_seaborn / a_seaborn_py → seaborn               (set_theme con la misma paleta y rcParams)
        a_ggplot_r               → ggplot2 en R          (theme + escalas de color; script .R)
        a_gnuplot                → gnuplot               (preámbulo .gp: terminal, colores, linetypes, paleta)
        a_css / a_web            → web interactiva       (variables CSS + temas Plotly/ECharts/Chart.js en JSON)

    Todos son funciones PURAS (estilo → texto/dict): no escriben nada ni importan las herramientas de
    destino (salvo matplotlib para resolver fuentes instaladas y muestrear colormaps).

SE CONECTA CON
    - estetica/Estilo_Grafico.py → EstiloGrafico.aplicar_tema() usa a_rcparams().
    - estetica/Registro_Estilos.py → `exportar_estilo` elige el exportador por formato.
    - cli/Aplicacion_Cli.py → `bioimagen estilos exportar <estilo> --a gnuplot|ggplot|css|web|seaborn|matplotlib`.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from bioimagelab.estetica.Estilo_Grafico import EstiloGrafico

_GENERICAS = {"serif", "sans-serif", "monospace", "cursive", "fantasy"}


# =====================================================================
# Utilidades
# =====================================================================
def _familias_disponibles(lista: List[str]) -> List[str]:
    """Familias de `lista` que matplotlib realmente tiene (o genéricas); evita warnings por fuentes ausentes."""
    from matplotlib import font_manager as fm
    instaladas = {f.name for f in fm.fontManager.ttflist}
    ok = [f for f in lista if f in instaladas or f in _GENERICAS]
    return ok or ["sans-serif"]


def _muestrear_cmap(nombre: str, n: int = 6) -> List[str]:
    import matplotlib
    from matplotlib.colors import to_hex
    from bioimagelab.estetica.Estilo_Grafico import resolver_cmap
    cm = matplotlib.colormaps[resolver_cmap(nombre)]
    return [to_hex(cm(i / (n - 1))) for i in range(n)]


def _ancho_alto_px(estilo: EstiloGrafico) -> tuple:
    w, h = estilo.layout.figsize_default
    return int(round(w * estilo.layout.dpi)), int(round(h * estilo.layout.dpi))


# =====================================================================
# matplotlib
# =====================================================================
def a_rcparams(e: EstiloGrafico) -> Dict[str, Any]:
    from cycler import cycler
    c, f = e.colores, e.fuentes
    rc: Dict[str, Any] = {
        "figure.facecolor": c.fondo, "figure.edgecolor": c.fondo,
        "savefig.facecolor": c.fondo, "savefig.edgecolor": c.fondo, "savefig.dpi": e.layout.dpi,
        "axes.facecolor": c.fondo_ejes, "axes.edgecolor": c.ejes, "axes.labelcolor": c.texto,
        "axes.titlecolor": c.texto, "axes.linewidth": e.ejes.grosor,
        "axes.spines.top": e.ejes.spines_superior_derecho, "axes.spines.right": e.ejes.spines_superior_derecho,
        "axes.grid": e.ejes.rejilla, "grid.color": c.rejilla, "grid.linestyle": e.ejes.rejilla_estilo,
        "grid.alpha": e.ejes.rejilla_alpha,
        "axes.prop_cycle": cycler(color=e.paleta.ciclo()),
        "text.color": c.texto, "xtick.color": c.ejes, "ytick.color": c.ejes,
        "xtick.labelcolor": c.texto, "ytick.labelcolor": c.texto,
        "font.family": _familias_disponibles(f.lista_familias()),
        "axes.titlesize": f.tamano_titulo, "axes.titleweight": f.peso_titulo,
        "axes.labelsize": f.tamano_etiqueta, "xtick.labelsize": f.tamano_tick, "ytick.labelsize": f.tamano_tick,
        "legend.fontsize": f.tamano_leyenda, "legend.facecolor": c.fondo_ejes, "legend.edgecolor": c.rejilla,
        "legend.labelcolor": c.texto,
        "figure.titlesize": f.tamano_titulo, "figure.titleweight": f.peso_titulo,
        "lines.linewidth": e.linea.ancho, "image.cmap": e.cmap("imagen"),
    }
    return rc


def a_mplstyle(e: EstiloGrafico) -> str:
    """Contenido de un archivo .mplstyle (usable con `plt.style.use('ruta.mplstyle')`)."""
    lineas = [f"# Estilo '{e.nombre}' — generado por bioimagen"]
    for k, v in a_rcparams(e).items():
        if k == "axes.prop_cycle":
            v = "cycler('color', [" + ", ".join(f"'{x}'" for x in e.paleta.ciclo()) + "])"
        elif k == "font.family":
            v = ", ".join(v)
        elif isinstance(v, bool):
            v = str(v)
        elif isinstance(v, str) and v.startswith("#"):
            v = v.lstrip("#")          # .mplstyle interpreta '#' como comentario
        lineas.append(f"{k} : {v}")
    return "\n".join(lineas) + "\n"


# =====================================================================
# seaborn
# =====================================================================
def a_seaborn(e: EstiloGrafico) -> Dict[str, Any]:
    """Argumentos de `sns.set_theme(**...)`: paleta categórica + los mismos rcParams."""
    rc = {k: v for k, v in a_rcparams(e).items() if k != "axes.prop_cycle"}
    return {"style": "whitegrid" if e.ejes.rejilla else "white", "palette": e.paleta.ciclo(), "rc": rc}


def a_seaborn_py(e: EstiloGrafico) -> str:
    args = a_seaborn(e)
    return ("# Estilo '%s' — generado por bioimagen\nimport seaborn as sns\n\nsns.set_theme(\n    style=%r,\n    palette=%r,\n    rc=%s,\n)\n"
            % (e.nombre, args["style"], args["palette"], json.dumps(args["rc"], indent=4, ensure_ascii=False)))


# =====================================================================
# ggplot2 (R)
# =====================================================================
_FAMILIA_R = {"serif": "serif", "sans-serif": "sans", "monospace": "mono"}


def a_ggplot_r(e: EstiloGrafico) -> str:
    c, f, p = e.colores, e.fuentes, e.paleta
    fam = _FAMILIA_R.get(f.familia, f.familia)
    fam_titulo = _FAMILIA_R.get(f.familia_titulo, f.familia_titulo) if f.familia_titulo else fam
    cols = ", ".join(f'"{x}"' for x in p.ciclo())
    cont = ", ".join(f'"{x}"' for x in _muestrear_cmap(p.continuo))
    cara = {"bold": "bold", "normal": "plain"}.get(f.peso_titulo, "plain")
    spines = "" if e.ejes.spines_superior_derecho else '    panel.border = element_blank(),\n'
    rejilla = (f'element_line(colour = "{c.rejilla}", linewidth = 0.3)' if e.ejes.rejilla else "element_blank()")
    return f'''# Estilo "{e.nombre}" — generado por bioimagen (BioImageLab)
# {e.descripcion}
# Uso:   source("{e.nombre}.R");  ggplot(df, aes(x, y, colour = grupo)) + geom_point() + tema_bioimagen() + scale_colour_bioimagen()
# Guardar a la resolución del estilo:   ggsave("fig.png", dpi = {e.layout.dpi}, width = {e.layout.figsize_default[0]}, height = {e.layout.figsize_default[1]})
# Nota: si la fuente "{fam}" no está instalada, R usa la fuente por defecto del dispositivo.
library(ggplot2)

paleta_bioimagen <- c({cols})
cmap_continuo_bioimagen <- c({cont})

tema_bioimagen <- function() {{
  theme_minimal(base_size = {f.tamano_etiqueta}, base_family = "{fam}") +
  theme(
    text             = element_text(colour = "{c.texto}", family = "{fam}"),
    plot.background  = element_rect(fill = "{c.fondo}", colour = NA),
    panel.background = element_rect(fill = "{c.fondo_ejes}", colour = NA),
    panel.grid.major = {rejilla},
    panel.grid.minor = element_blank(),
{spines}    axis.line        = element_line(colour = "{c.ejes}", linewidth = {e.ejes.grosor}),
    axis.ticks       = element_line(colour = "{c.ejes}"),
    axis.text        = element_text(colour = "{c.texto}", size = {f.tamano_tick}),
    axis.title       = element_text(colour = "{c.texto}", size = {f.tamano_etiqueta}),
    plot.title       = element_text(colour = "{c.texto}", size = {f.tamano_titulo}, face = "{cara}", family = "{fam_titulo}"),
    plot.subtitle    = element_text(colour = "{c.texto}", size = {f.tamano_subtitulo}),
    legend.background = element_rect(fill = "{c.fondo_ejes}", colour = "{c.rejilla}"),
    legend.text      = element_text(colour = "{c.texto}", size = {f.tamano_leyenda}),
    legend.title     = element_text(colour = "{c.texto}", size = {f.tamano_leyenda})
  )
}}

scale_colour_bioimagen <- function(...) scale_colour_manual(values = paleta_bioimagen, ...)
scale_fill_bioimagen   <- function(...) scale_fill_manual(values = paleta_bioimagen, ...)
scale_colour_continuo_bioimagen <- function(...) scale_colour_gradientn(colours = cmap_continuo_bioimagen, ...)
scale_fill_continuo_bioimagen   <- function(...) scale_fill_gradientn(colours = cmap_continuo_bioimagen, ...)
'''


# =====================================================================
# gnuplot
# =====================================================================
def a_gnuplot(e: EstiloGrafico, terminal: str = "pngcairo") -> str:
    """Preámbulo gnuplot. `terminal`: pngcairo | svg | pdfcairo. El `set output` lo agrega quien lo use."""
    c, f, p = e.colores, e.fuentes, e.paleta
    w, h = _ancho_alto_px(e)
    fam = f.familia if f.familia not in _GENERICAS else {"serif": "Serif", "sans-serif": "Sans", "monospace": "Monospace"}.get(f.familia, f.familia)
    if terminal == "pdfcairo":
        term = f'set terminal pdfcairo size {e.layout.figsize_default[0]}in,{e.layout.figsize_default[1]}in enhanced font "{fam},{f.tamano_etiqueta}"'
    elif terminal == "svg":
        term = f'set terminal svg size {w},{h} enhanced font "{fam},{f.tamano_etiqueta}" background rgb "{c.fondo}"'
    else:
        term = f'set terminal pngcairo size {w},{h} enhanced font "{fam},{f.tamano_etiqueta}" background rgb "{c.fondo}"'
    L = [f'# Estilo "{e.nombre}" — generado por bioimagen (BioImageLab)', f"# {e.descripcion}",
         "# Uso:  load 'estilo.gp'  → luego  set output 'fig.png'; plot 'datos.tsv' using 1:2 with lines linetype 1",
         "# (las tablas del pipeline son .tsv: agregá  set datafile separator '\\t'  y  set key autotitle columnhead)",
         term, ""]
    L += [f'set obj 1 rectangle from graph 0,0 to graph 1,1 behind fc rgb "{c.fondo_ejes}" fs solid 1.0 noborder',
          f'set border linecolor rgb "{c.ejes}" linewidth {e.ejes.grosor}',
          f'set tics textcolor rgb "{c.texto}" font ",{f.tamano_tick}"',
          f'set xlabel textcolor rgb "{c.texto}" font ",{f.tamano_etiqueta}"',
          f'set ylabel textcolor rgb "{c.texto}" font ",{f.tamano_etiqueta}"',
          f'set title textcolor rgb "{c.texto}" font ",{f.tamano_titulo}"',
          f'set key textcolor rgb "{c.texto}" font ",{f.tamano_leyenda}"']
    if e.ejes.rejilla:
        tipo = {":": 0, "--": 2, "-": 1}.get(e.ejes.rejilla_estilo, 1)
        L.append(f'set grid linecolor rgb "{c.rejilla}" linetype {tipo} linewidth 0.6')
    else:
        L.append("unset grid")
    if not e.ejes.spines_superior_derecho:
        L += ["set border 3", "set xtics nomirror", "set ytics nomirror"]
    for i, col in enumerate(p.ciclo()[:12], start=1):
        L.append(f'set linetype {i} linecolor rgb "{col}" linewidth {e.linea.ancho} pointtype 7 pointsize 1.0')
    L.append("set linetype cycle 12")
    pal = " ,".join(f'{i / 5:.2f} "{col}"' for i, col in enumerate(_muestrear_cmap(p.continuo)))
    L.append(f"set palette defined ({pal})")
    return "\n".join(L) + "\n"


# =====================================================================
# Web (CSS + temas JS)
# =====================================================================
def a_css(e: EstiloGrafico) -> str:
    c, f, p = e.colores, e.fuentes, e.paleta
    fam = ", ".join(f'"{x}"' if " " in x else x for x in f.lista_familias())
    vars_ = [f"  --bil-fondo: {c.fondo};", f"  --bil-fondo-ejes: {c.fondo_ejes};", f"  --bil-texto: {c.texto};",
             f"  --bil-ejes: {c.ejes};", f"  --bil-rejilla: {c.rejilla};", f"  --bil-fuente: {fam};",
             f"  --bil-tam-titulo: {f.tamano_titulo}px;", f"  --bil-tam-subtitulo: {f.tamano_subtitulo}px;",
             f"  --bil-tam-ejes: {f.tamano_etiqueta}px;", f"  --bil-tam-ticks: {f.tamano_tick}px;",
             f"  --bil-tam-leyenda: {f.tamano_leyenda}px;", f"  --bil-peso-titulo: {f.peso_titulo};"]
    vars_ += [f"  --bil-color-{i}: {col};" for i, col in enumerate(p.ciclo(), start=1)]
    return (f"/* Estilo '{e.nombre}' — generado por bioimagen */\n:root {{\n" + "\n".join(vars_) + "\n}\n\n"
            ".bil-figura {\n  background: var(--bil-fondo);\n  color: var(--bil-texto);\n  font-family: var(--bil-fuente);\n}\n"
            ".bil-figura h1, .bil-figura h2 { font-size: var(--bil-tam-titulo); font-weight: var(--bil-peso-titulo); }\n")


def a_web(e: EstiloGrafico) -> Dict[str, Any]:
    """Temas listos para bibliotecas JS (Plotly, ECharts, Chart.js) + las variables CSS, en un JSON."""
    c, f, p = e.colores, e.fuentes, e.paleta
    fam = ", ".join(f.lista_familias())
    eje_plotly = {"gridcolor": c.rejilla, "linecolor": c.ejes, "zerolinecolor": c.rejilla, "showgrid": e.ejes.rejilla,
                  "tickfont": {"color": c.texto, "size": f.tamano_tick}, "title": {"font": {"color": c.texto, "size": f.tamano_etiqueta}}}
    return {
        "estilo": e.nombre,
        "plotly": {"layout": {"paper_bgcolor": c.fondo, "plot_bgcolor": c.fondo_ejes, "colorway": p.ciclo(),
                              "font": {"family": fam, "color": c.texto, "size": f.tamano_etiqueta},
                              "title": {"font": {"size": f.tamano_titulo, "color": c.texto}},
                              "xaxis": eje_plotly, "yaxis": eje_plotly,
                              "legend": {"font": {"size": f.tamano_leyenda, "color": c.texto}, "bgcolor": c.fondo_ejes}}},
        "echarts": {"color": p.ciclo(), "backgroundColor": c.fondo,
                    "textStyle": {"color": c.texto, "fontFamily": fam, "fontSize": f.tamano_etiqueta},
                    "title": {"textStyle": {"color": c.texto, "fontSize": f.tamano_titulo, "fontWeight": f.peso_titulo}},
                    "categoryAxis": {"axisLine": {"lineStyle": {"color": c.ejes}}, "splitLine": {"show": e.ejes.rejilla, "lineStyle": {"color": c.rejilla}}},
                    "valueAxis": {"axisLine": {"lineStyle": {"color": c.ejes}}, "splitLine": {"show": e.ejes.rejilla, "lineStyle": {"color": c.rejilla}}}},
        "chartjs": {"color": c.texto, "borderColor": c.rejilla, "backgroundColor": p.ciclo(),
                    "font": {"family": fam, "size": f.tamano_etiqueta}},
        "paleta": p.ciclo(), "continuo": _muestrear_cmap(p.continuo, 9), "css": a_css(e),
    }


def a_web_json(e: EstiloGrafico) -> str:
    return json.dumps(a_web(e), ensure_ascii=False, indent=2)
