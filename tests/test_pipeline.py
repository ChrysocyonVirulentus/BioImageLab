import textwrap
import pandas as pd
from bioimagelab.especificacion.Constructor import Constructor
from bioimagelab.especificacion.Yaml_Pipeline import escribir_yaml, leer_yaml
from bioimagelab.motor.Ejecutor import Ejecutor
from bioimagelab.motor.Modos import ModoEjecucion

OK = textwrap.dedent("""
nombre_pipeline: t
etapas:
  - pre:
      - {metodo: max_norm, canal: 0, tipo_aplicacion: global, anchor: pn}
  - split:
      nombre: rama
      desde: pn
      etapas:
        - pre: [{metodo: to_uint8, canal: 0, tipo_aplicacion: global}]
        - seg: [{metodo: otsu, canal: 0}]
  - merge: {nombre: f, imagen: pn, mascara: rama}
  - q: [{metodo: media_intensidad, canal: 0}, {metodo: area, canal: 0}]
""")

ROTO = "nombre_pipeline: r\netapas:\n  - q: [{metodo: media_intensidad, canal: 0}]\n"


def _run(registro, yaml_txt, imagen, modo):
    spec = leer_yaml(yaml_txt).unwrap()
    g = Constructor(registro).construir(spec)
    return g, Ejecutor(registro).ejecutar(g, imagen, modo)


def test_yaml_roundtrip():
    spec = leer_yaml(OK).unwrap()
    assert leer_yaml(escribir_yaml(spec)).unwrap() == spec


def test_yaml_legado_modo_estricto_bool():
    assert leer_yaml("modo_estricto: true\netapas: []").unwrap().modo is ModoEjecucion.ESTRICTO


def test_dag_valido_genera_tablas_y_detecta_split_merge(registro, imagen):
    g, res = _run(registro, OK, imagen, ModoEjecucion.ESTRICTO)
    assert res.ok() and set(res.tablas()) == {"cuantificacion_media_intensidad", "cuantificacion_area"}
    assert all(isinstance(t, pd.DataFrame) for t in res.tablas().values())
    assert "normalizacion_max_norm" in g.splits() and "cuantificacion_media_intensidad" in g.merges()


def test_estricto_no_ejecuta_si_se_rompe_un_contrato(registro, imagen):
    _, res = _run(registro, ROTO, imagen, ModoEjecucion.ESTRICTO)
    assert not res.ejecutado and not res.ok()
    assert any("MASCARA" in e.contrato for e in res.errores())


def test_suave_ejecuta_y_reporta(registro, imagen):
    _, res = _run(registro, ROTO, imagen, ModoEjecucion.SUAVE)
    assert res.ejecutado and not res.ok() and not res.tablas()


def test_suave_el_error_se_propaga_a_los_descendientes(registro, imagen):
    y = "nombre_pipeline: x\netapas:\n  - a: [{metodo: metodo_que_no_existe}]\n  - b: [{metodo: max_norm, tipo_aplicacion: global}]\n"
    _, res = _run(registro, y, imagen, ModoEjecucion.SUAVE)
    assert res.cajas["metodo_que_no_existe"].es_err()
    assert "dependencias fallidas" in res.cajas["normalizacion_max_norm"].error.mensaje   # hereda el fallo, no se ejecuta


def test_suave_las_ramas_independientes_siguen(registro, imagen):
    y = ("nombre_pipeline: x\netapas:\n"
         "  - split: {nombre: rota, desde: entrada, etapas: [{a: [{metodo: metodo_que_no_existe}]}]}\n"
         "  - b: [{metodo: max_norm, tipo_aplicacion: global}]\n")
    _, res = _run(registro, y, imagen, ModoEjecucion.SUAVE)
    assert res.cajas["metodo_que_no_existe"].es_err()
    assert res.cajas["normalizacion_max_norm"].es_ok()          # la rama principal no depende de la rota


def test_ciclo_no_es_dag(registro):
    from bioimagelab.motor.Grafo_Pipeline import GrafoPipeline, Nodo, TipoNodo
    g = GrafoPipeline(); g.agregar_nodo(Nodo("a", TipoNodo.ENTRADA)); g.agregar_nodo(Nodo("b", TipoNodo.METODO))
    g.conectar("a", "b", "img"); g.conectar("b", "a", "img")
    assert g.orden_topologico().es_err()


def test_param_desconocido_y_obligatorio(registro, imagen):
    y = "nombre_pipeline: p\netapas:\n  - f: [{metodo: fft_pasabajo, params: {radioo: 3}}]\n"
    _, res = _run(registro, y, imagen, ModoEjecucion.ESTRICTO)
    assert any("radioo" in e.mensaje for e in res.errores())
