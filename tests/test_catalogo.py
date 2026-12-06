"""Salud del catálogo: cada método ejecutable corre sobre datos sintéticos + regresiones de las funciones corregidas."""
import numpy as np
import pytest

from bioimagelab.motor.Aplicador import crear_operador
from bioimagelab.nucleo.Tipos_Dato import BioImagenData, TipoDato
from herramientas.auditar_catalogo import _datos_sinteticos, auditar


def test_ningun_metodo_del_catalogo_falla_con_parametros_por_defecto(registro):
    ok, fallos, _ = auditar()
    # un paquete opcional sin instalar (bm3d, PyWavelets, PyAbel) no es un bug del método
    reales = [(k, e) for k, e in fallos if "Se requiere" not in e and "pip install" not in e]
    assert not reales, reales
    assert len(ok) >= 120


def test_todos_los_modulos_de_metodos_importan(registro):
    assert registro.fallos_importacion == {}


@pytest.fixture(scope="module")
def datos(registro):
    return _datos_sinteticos()


def _op(registro, dom, nom, **k):
    return crear_operador(registro.metadatos(dom, nom), nodo="x", canal=0, **k)


def test_haralick_usa_la_clase_glcm_correcta(registro, datos):
    img, _, mask, _ = datos
    r = _op(registro, "cuantificacion", "haralick")({"img_segmentada": mask, "img_procesada": img})
    assert r.es_ok(), r.error.mensaje
    assert r.value.shape[0] == 3 and r.value.shape[1] > 10


def test_metricas_esqueleticas_acepta_conectividad_8(registro, datos):
    _, _, mask, _ = datos
    assert _op(registro, "cuantificacion", "metricas_esqueleticas")({"img_segmentada": mask}).es_ok()


@pytest.mark.parametrize("nombre,dominio", [("bilateral", "filtracion"), ("mediana", "filtracion")])
def test_filtros_opencv_aceptan_cualquier_dtype(registro, datos, nombre, dominio):
    img, *_ = datos
    for dtype in (np.uint8, np.uint16, np.float64):
        vol = BioImagenData.desde_array(img.datos.astype(dtype))
        params = {"diam": 5} if nombre == "bilateral" else {"mascara": 7}
        r = _op(registro, dominio, nombre, params=params, aplicacion="por_corte_espaciotemporal")({"img": vol})
        assert r.es_ok(), (dtype, r.error.mensaje)


def test_laplaciano_cero_devuelve_una_tabla_de_puntos(registro, datos):
    img, *_ = datos
    r = _op(registro, "realzado", "laplaciano_cero")({"img": img})
    assert r.es_ok(), r.error.mensaje
    assert {"t", "z", "canal", "x", "y", "orientacion"} <= set(r.value.columns) and len(r.value) > 0


def test_gabor_modo_de_salida(registro, datos):
    img, *_ = datos
    m = registro.metadatos("transformacion", "gabor")
    assert _op(registro, "transformacion", "gabor", params={"salida": "magnitud_max"})({"img": img}).es_ok()
    r = _op(registro, "transformacion", "gabor")({"img": img})                       # banco (3D): error explicativo
    assert r.es_err() and "salida" in r.error.mensaje


def test_los_metodos_no_ejecutables_lo_dicen_en_el_catalogo(registro):
    for clave in ("transformacion/deformar", "transformacion/wavelet", "filtracion/wavelet"):
        dom, nom = clave.split("/")
        m = registro.metadatos(dom, nom)
        assert not m.ejecutable and m.motivo_no_ejecutable
