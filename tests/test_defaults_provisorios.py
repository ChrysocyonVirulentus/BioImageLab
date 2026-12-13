"""Parámetros obligatorios con valor PROVISORIO: corren en cualquier DAG y avisan en el log."""
import numpy as np
import pytest

from bioimagelab.especificacion.Constructor import Constructor
from bioimagelab.especificacion.Yaml_Pipeline import leer_yaml
from bioimagelab.motor.Ejecutor import Ejecutor
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.servicio import Bitacora
from bioimagelab.nucleo.Tipos_Dato import BioImagenData

CLAVES = ["filtracion/filtrado_notch", "filtracion/gaussiano", "realzado/convolucion_frecuencia", "realzado/correccion_bordes",
          "realzado/kernel_personalizado", "realzado/kernel_separable", "transformacion/integral_de_linea"]


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return BioImagenData.desde_array((rng.random((1, 1, 1, 48, 48)) * 1000).astype(np.uint16))


@pytest.mark.parametrize("clave", CLAVES)
def test_corre_sin_parametros_en_modo_estricto_con_aviso(registro, img, clave):
    dom, nom = clave.split("/")
    g = Constructor(registro).construir(leer_yaml(f"nombre_pipeline: p\netapas:\n  - a: [{{metodo: {nom}, dominio: {dom}, canal: 0}}]\n").unwrap())
    res = Ejecutor(registro).ejecutar(g, img, ModoEjecucion.ESTRICTO)
    assert res.ejecutado and res.ok(), [e.mensaje for e in res.errores()]
    assert any(d.severidad.value == "warn" and "PROVISORIO" in d.mensaje for d in res.diagnosticos)       # aviso al compilar
    texto = Bitacora.redactar(res, "p", "x.ids")
    assert "PROVISORIO" in texto and "Ajústelo" in texto and "RESULTADO: OK" in texto                    # aviso en el log.txt


def test_si_el_usuario_indica_el_parametro_no_hay_aviso(registro, img):
    y = "nombre_pipeline: p\netapas:\n  - a: [{metodo: gaussiano, canal: 0, params: {sigma: 3}}]\n"
    res = Ejecutor(registro).ejecutar(Constructor(registro).construir(leer_yaml(y).unwrap()), img, ModoEjecucion.ESTRICTO)
    assert res.ok() and not [d for d in res.diagnosticos if "PROVISORIO" in d.mensaje]
    assert "PROVISORIO" not in Bitacora.redactar(res, "p", "x.ids")


def test_los_kernels_se_pueden_escribir_en_el_yaml(registro, img):
    y = ("nombre_pipeline: p\netapas:\n  - a: [{metodo: kernel_personalizado, canal: 0, params: "
         "{kernel: [[1, 1, 1], [1, 1, 1], [1, 1, 1]], normalizar: true}}]\n")
    res = Ejecutor(registro).ejecutar(Constructor(registro).construir(leer_yaml(y).unwrap()), img, ModoEjecucion.ESTRICTO)
    assert res.ok() and not [d for d in res.diagnosticos if "PROVISORIO" in d.mensaje]
    medio = res.cajas["realzado_kernel_personalizado"].unwrap().datos[0, 0, 0]
    assert medio.std() < img.datos[0, 0, 0].std()                       # un kernel de promedio suaviza


def test_integral_de_linea_devuelve_una_tabla(registro, img):
    y = "nombre_pipeline: p\netapas:\n  - a: [{metodo: integral_de_linea, canal: 0}]\n"
    res = Ejecutor(registro).ejecutar(Constructor(registro).construir(leer_yaml(y).unwrap()), img, ModoEjecucion.ESTRICTO)
    assert res.ok() and "transformacion_integral_de_linea" in res.tablas()


def test_la_ayuda_del_cli_muestra_el_valor_provisorio(registro):
    import io
    from bioimagelab.cli.Aplicacion_Cli import main
    out = io.StringIO()
    assert main(["ayuda", "filtracion/gaussiano"], out) == 0
    assert "provisorio" in out.getvalue().lower() and "1.0" in out.getvalue()
