"""Gráficos (en el DAG y a posteriori sobre tablas persistidas) y control de calidad visual."""
import io
import textwrap

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from bioimagelab.cli.Aplicacion_Cli import main as cli
from bioimagelab.especificacion.Yaml_Pipeline import leer_yaml
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.servicio.Servicio_Pipeline import ServicioPipeline
from tests.test_servicio_io import _escribir_ics

YAML = textwrap.dedent("""
nombre_pipeline: qc
modo: estricto
estilo: {base: matrix, tamano_titulo: 16}
figuras: {formatos: [png, svg], dpi: 120}
qc: {activar: true, canal: 0}
etapas:
  - a: [{metodo: max_norm, canal: 0, tipo_aplicacion: global, anchor: pn}]
  - b: [{metodo: fft_pasabajo, canal: 0, params: {radio: 3}, anchor: pf}]
  - split:
      nombre: rama
      desde: pn
      etapas:
        - c: [{metodo: to_uint8, canal: 0, tipo_aplicacion: global}]
        - d: [{metodo: otsu, canal: C0}]
  - merge: {nombre: fusion, imagen: pf, mascara: rama}
  - e: [{metodo: media_intensidad, canal: 0}, {metodo: area, canal: 0}]
  - g:
      - metodo: histograma_intensidad
        params: {columna: area, bins: 8}
        entradas: {data: cuantificacion_area}
""")


def test_registro_de_graficos(registro):
    nombres = {m.nombre for m in registro.listar("graficos")}
    assert {"histograma_intensidad", "boxplot_canales", "scatter_features", "mip_proyeccion"} <= nombres
    assert "estetica" not in {o.nombre for o in registro.metadatos("graficos", "histograma_intensidad").opciones_llamada}


def test_pipeline_con_grafico_qc_y_estilo_desde_el_yaml(tmp_path):
    _escribir_ics(tmp_path, C=2, Y=32, X=32)
    srv = ServicioPipeline(dir_salida=tmp_path / "out")
    r = srv.ejecutar(leer_yaml(YAML).unwrap(), tmp_path / "sint.ids")
    assert r.ok, [e.mensaje for e in r.errores]
    nombres = {p.name for p in [*r.figuras, *r.qc, *r.tablas]}
    assert {"graficos_histograma_intensidad.png", "graficos_histograma_intensidad.svg", "qc_pasos_1.png",
            "qc_pasos.tsv", "cuantificacion_area.tsv"} <= nombres
    assert "qc_pasos" in (tmp_path / "out" / "qc" / "sint" / "log.txt").read_text()


def test_qc_demuestra_que_cada_paso_modifico_la_imagen(tmp_path):
    _escribir_ics(tmp_path, C=2, Y=32, X=32)
    original = (tmp_path / "sint.ids").read_bytes()
    r = ServicioPipeline(dir_salida=tmp_path / "out").ejecutar(leer_yaml(YAML).unwrap(), tmp_path / "sint.ids")
    qc = pd.read_csv([p for p in r.qc if p.suffix == ".tsv"][0], sep="\t").set_index("metodo")
    assert qc.loc["entrada", "valores_modificados"] == False                       # noqa: E712  (la entrada no es un paso)
    for paso in ("normalizacion/max_norm", "filtracion/fft_pasabajo", "normalizacion/to_uint8", "segmentacion/otsu"):
        assert qc.loc[paso, "valores_modificados"], f"{paso} no modificó los valores"
    assert qc.loc["filtracion/fft_pasabajo", "cambio_la_imagen"] and qc.loc["segmentacion/otsu", "cambio_la_imagen"]
    assert (tmp_path / "sint.ids").read_bytes() == original                         # la imagen original no se toca


def test_qc_detecta_un_paso_que_no_cambia_nada(tmp_path, registro):
    from bioimagelab.motor.Ejecutor import Ejecutor
    from bioimagelab.especificacion.Constructor import Constructor
    from bioimagelab.servicio.Control_Calidad import ConfigQC, generar_qc
    from bioimagelab.entrada_salida.Lectores import leer_imagen
    _escribir_ics(tmp_path, C=1, Y=32, X=32)
    img = leer_imagen(tmp_path / "sint.ids").unwrap()
    y = "nombre_pipeline: z\netapas:\n  - a: [{metodo: rotacion, canal: 0, params: {angulo: 0}}]\n"
    g = Constructor(registro).construir(leer_yaml(y).unwrap())
    res = Ejecutor(registro).ejecutar(g, img, ModoEjecucion.ESTRICTO)
    qc = generar_qc(res, ConfigQC(canal=0)).unwrap().tabla.set_index("metodo")
    assert not qc.loc["transformacion/rotacion", "cambio_la_imagen"]


def test_graficar_a_posteriori_desde_tsv_en_varios_formatos(tmp_path):
    pd.DataFrame({"t": 0, "z": range(20), "canal": "C0", "area": np.arange(20.0)}).to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    srv = ServicioPipeline()
    r = srv.graficar(tmp_path / "t.tsv", "histograma_intensidad", {"columna": "area"}, "luxury_minimal_neon",
                     ["png", "svg", "jpg"], 150, tmp_path / "f")
    assert r.es_ok() and {p.suffix for p in r.unwrap()} == {".png", ".svg", ".jpg"}
    assert srv.graficar(tmp_path / "t.tsv", "no_existe").es_err()
    assert srv.graficar(tmp_path / "falta.tsv", "histograma_intensidad").es_err()
    assert "imágenes" in srv.graficar(tmp_path / "t.tsv", "mip_proyeccion").error.mensaje


def test_dpi_y_formato_se_respetan(tmp_path):
    from PIL import Image
    pd.DataFrame({"area": np.arange(10.0)}).to_csv(tmp_path / "t.csv", index=False)
    r = ServicioPipeline().graficar(tmp_path / "t.csv", "histograma_intensidad", {"columna": "area"}, "base", ["png"], 100, tmp_path)
    ancho_100 = Image.open(r.unwrap()[0]).width
    r = ServicioPipeline().graficar(tmp_path / "t.csv", "histograma_intensidad", {"columna": "area"}, "base", ["png"], 300, tmp_path)
    assert Image.open(r.unwrap()[0]).width > 2 * ancho_100


def test_cli_graficar_estilos_y_exportar(tmp_path):
    pd.DataFrame({"area": np.arange(10.0)}).to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    out = io.StringIO()
    assert cli(["graficar", str(tmp_path / "t.tsv"), "--tipo", "histograma_intensidad", "--param", "columna=area",
                "--estilo", "matrix", "--tamano-titulo", "20", "--fuente", "DejaVu Sans Mono", "--formato", "png,svg",
                "--dpi", "120", "--salida", str(tmp_path / "g")], out) == 0, out.getvalue()
    assert (tmp_path / "g" / "t__histograma_intensidad.svg").exists()
    out = io.StringIO()
    assert cli(["estilos"], out) == 0 and "luxury_minimal_neon" in out.getvalue()
    for destino in ("gnuplot", "ggplot", "css", "web", "seaborn", "matplotlib", "json"):
        out = io.StringIO()
        assert cli(["estilos", "exportar", "matrix", "--a", destino, "--tamano-titulo", "19"], out) == 0 and out.getvalue().strip()
    out = io.StringIO()
    assert cli(["graficar", str(tmp_path / "t.tsv"), "--tipo", "no_hay"], out) == 1 and "[ERR]" in out.getvalue()


def test_cli_ejecutar_con_qc_y_estilo(tmp_path):
    _escribir_ics(tmp_path, C=2, Y=32, X=32)
    p = tmp_path / "p.yaml"
    p.write_text("nombre_pipeline: c\netapas:\n  - a: [{metodo: to_uint8, canal: null, tipo_aplicacion: global}]\n  - b: [{metodo: otsu, canal: 0}]\n  - c: [{metodo: area, canal: 0}]\n")
    out = io.StringIO()
    assert cli(["ejecutar", str(p), "--imagen", str(tmp_path / "sint.ids"), "--salida", str(tmp_path / "o"), "--qc",
                "--estilo", "otonal", "--formato-figura", "png,jpg", "--dpi", "100"], out) == 0, out.getvalue()
    assert (tmp_path / "o" / "c" / "sint" / "qc_pasos_1.jpg").exists()
