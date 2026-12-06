"""Estilos de gráficos: presets JSON, overrides (flags), exportación a matplotlib/seaborn/ggplot/gnuplot/web."""
import json
import shutil
import subprocess

import matplotlib
import pytest

from bioimagelab.estetica import Exportadores_Estilo as X
from bioimagelab.estetica.Estilo_Grafico import EstiloGrafico, resolver_cmap
from bioimagelab.estetica.Registro_Estilos import (FORMATOS_EXPORTACION, cargar_estilo, exportar_estilo,
                                                    guardar_estilo, listar_estilos)

PRESETS = ["base", "iwanttopublish", "luxury_minimal_neon", "matrix", "oscuro", "otonal"]


def test_los_presets_pedidos_existen_y_cargan():
    nombres = {i.nombre for i in listar_estilos()}
    assert {"matrix", "luxury_minimal_neon", "otonal", "iwanttopublish"} <= nombres
    for n in PRESETS:
        assert cargar_estilo(n).unwrap().nombre == n


def test_json_ida_y_vuelta_sin_perdida(tmp_path):
    for n in PRESETS:
        e = cargar_estilo(n).unwrap()
        assert EstiloGrafico.desde_dict(e.a_dict()) == e
        assert EstiloGrafico.cargar_json(e.guardar_json(tmp_path / f"{n}.json")) == e


def test_overrides_como_los_flags_del_cli():
    e = cargar_estilo("matrix").unwrap().con_overrides(
        fuente="DejaVu Sans Mono", tamano_titulo="18", tamano_subtitulo=13, tamano_ejes=11, paleta="#ff0000,#00ff00",
        dpi=300, figsize="9x6", rejilla="false", **{"fuentes.peso_titulo": "normal"})
    assert (e.fuentes.familia, e.fuentes.tamano_titulo, e.fuentes.tamano_subtitulo, e.fuentes.tamano_etiqueta) == ("DejaVu Sans Mono", 18, 13, 11)
    assert e.paleta.primario == "#ff0000" and e.paleta.categorico == ("#ff0000", "#00ff00")
    assert e.layout.dpi == 300 and e.layout.figsize_default == (9.0, 6.0) and e.ejes.rejilla is False
    assert e.fuentes.peso_titulo == "normal"


def test_override_desconocido_es_un_error_claro():
    with pytest.raises(ValueError, match="desconocido"):
        cargar_estilo("base").unwrap().con_overrides(colr_fondo="#000")
    assert cargar_estilo("matrxi").es_err()
    assert "matrix" in cargar_estilo("matrxi").error.mensaje
    assert cargar_estilo({"fondo": "x"}).es_err()                        # clave desconocida en un dict de estilo


def test_dict_con_base_se_comporta_como_preset_mas_flags():
    e = cargar_estilo({"base": "matrix", "tamano_titulo": 20}).unwrap()
    assert e.nombre == "matrix" and e.fuentes.tamano_titulo == 20


def test_estilo_propio_se_guarda_y_se_carga_por_nombre(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOIMAGEN_ESTILOS", str(tmp_path))
    e = cargar_estilo("otonal").unwrap().con_overrides(tamano_titulo=22)
    ruta = guardar_estilo(e, nombre="mi_otonal")
    assert ruta.parent == tmp_path and json.loads(ruta.read_text())["nombre"] == "mi_otonal"
    assert cargar_estilo("mi_otonal").unwrap().fuentes.tamano_titulo == 22
    assert any(i.nombre == "mi_otonal" and i.origen == "usuario" for i in listar_estilos())


def test_degrade_propio_como_colormap():
    nombre = resolver_cmap("gradient:#000000,#00FF41")
    assert nombre in matplotlib.colormaps and matplotlib.colormaps[nombre](0.0)[:3] == (0.0, 0.0, 0.0)


def test_aplicar_estilo_pinta_el_fondo_sin_efectos_globales():
    import matplotlib.pyplot as plt
    antes = matplotlib.rcParams["figure.facecolor"]
    with cargar_estilo("matrix").unwrap().contexto():
        fig = plt.figure()
        assert matplotlib.colors.to_hex(fig.get_facecolor()) == "#000000"
    plt.close(fig)
    assert matplotlib.rcParams["figure.facecolor"] == antes


def test_todos_los_exportadores_producen_texto_con_los_colores_del_estilo():
    e = cargar_estilo("luxury_minimal_neon").unwrap()
    for f in FORMATOS_EXPORTACION:
        assert e.colores.fondo.lower() in exportar_estilo(e, f).lower() or f in ("matplotlib",), f
    assert "theme(" in X.a_ggplot_r(e) and "scale_colour_bioimagen" in X.a_ggplot_r(e)
    assert "set linetype 1" in X.a_gnuplot(e) and "set terminal svg" in X.a_gnuplot(e, "svg")
    web = X.a_web(e)
    assert web["plotly"]["layout"]["paper_bgcolor"] == e.colores.fondo and web["echarts"]["color"][0] == e.paleta.primario
    assert "--bil-fondo" in X.a_css(e)


@pytest.mark.skipif(shutil.which("gnuplot") is None, reason="gnuplot no instalado")
def test_gnuplot_renderiza_con_el_estilo_exportado(tmp_path):
    (tmp_path / "d.tsv").write_text("x\ty\n0\t1\n1\t3\n2\t2\n")
    (tmp_path / "estilo.gp").write_text(X.a_gnuplot(cargar_estilo("matrix").unwrap()))
    (tmp_path / "p.gp").write_text(f"load '{tmp_path}/estilo.gp'\nset output '{tmp_path}/f.png'\n"
                                   f"set datafile separator '\\t'\nset key autotitle columnhead\nplot '{tmp_path}/d.tsv' u 1:2 w lp lt 1\n")
    r = subprocess.run(["gnuplot", str(tmp_path / "p.gp")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "f.png").stat().st_size > 1000


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R no instalado")
def test_ggplot_renderiza_con_el_estilo_exportado(tmp_path):
    (tmp_path / "e.R").write_text(X.a_ggplot_r(cargar_estilo("iwanttopublish").unwrap()))
    (tmp_path / "d.csv").write_text("x,y\n0,1\n1,3\n2,2\n")
    (tmp_path / "p.R").write_text(f'suppressMessages(library(ggplot2)); source("{tmp_path}/e.R"); df<-read.csv("{tmp_path}/d.csv")\n'
                                  f'p<-ggplot(df,aes(x,y))+geom_line()+tema_bioimagen(); ggsave("{tmp_path}/f.png",p,dpi=72,width=3,height=2)\n')
    r = subprocess.run(["Rscript", str(tmp_path / "p.R")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "f.png").exists()
