"""Correcciones de iluminación: ajuste_superficie.py + sombreado.py (dominio `correccion`)."""
import numpy as np
import pytest

from bioimagelab.metodos.corrector.iluminacion.ajuste_superficie import AjusteMediana, AjustePlano, AjustePolinomial
from bioimagelab.metodos.corrector.iluminacion.sombreado import (SombreadoLowPass, SombreadoMedianaStack,
                                                                  SombreadoPlano, SombreadoPolinomial)
from bioimagelab.motor.Aplicador import crear_operador
from bioimagelab.nucleo.Tipos_Dato import BioImagenData


def _campo(alto=64, ancho=64, cuadratico=False):
    yy, xx = np.mgrid[:alto, :ancho]
    x, y = xx / (ancho - 1), yy / (alto - 1)
    luz = 100 + 60 * x + 40 * y + (80 * (x - .5) ** 2 if cuadratico else 0)
    return luz, x, y


def test_ajuste_plano_recupera_un_gradiente_lineal_exacto():
    luz, *_ = _campo()
    est = AjustePlano(robusto=False)(luz)
    assert est.shape == luz.shape and np.allclose(est, luz, atol=1e-6)


def test_ajuste_polinomial_grado2_recupera_una_cuenca():
    luz, *_ = _campo(cuadratico=True)
    assert np.allclose(AjustePolinomial(grado=2, robusto=False)(luz), luz, atol=1e-6)


def test_modo_robusto_ignora_objetos_brillantes():
    luz, *_ = _campo()
    img = luz.copy()
    img[20:30, 20:30] += 800                                   # un objeto brillante grande
    err_robusto = np.abs(AjustePlano(robusto=True)(img) - luz).mean()
    err_ingenuo = np.abs(AjustePlano(robusto=False)(img) - luz).mean()
    assert err_robusto < err_ingenuo / 3


def test_ajuste_mediana_y_validaciones():
    stack = np.stack([np.full((8, 8), v) for v in (10, 12, 100, 11, 13)], axis=0)
    assert np.allclose(AjusteMediana(stack)(np.zeros((8, 8))), 12)           # el outlier 100 no cuenta
    with pytest.raises(ValueError, match="no coincide"):
        AjusteMediana(stack)(np.zeros((9, 9)))
    with pytest.raises(ValueError, match="3D"):
        AjusteMediana(np.zeros((8, 8)))
    with pytest.raises(ValueError, match="grado"):
        AjustePolinomial(grado=-1)


def test_sombreado_plano_aplana_el_fondo():
    luz, *_ = _campo()
    img = (luz * 10).astype(np.uint16)
    out = SombreadoPlano()(img)
    assert out.dtype == img.dtype
    assert out.std() < img.std() / 20                          # el gradiente desaparece (queda ruido de cuantización)


def test_sombreado_polinomial_y_lowpass_conservan_dtype_y_forma():
    luz, *_ = _campo(cuadratico=True)
    img = (luz * 10).astype(np.uint16)
    assert SombreadoPolinomial(grado=2)(img).shape == img.shape
    assert SombreadoLowPass(sigma=10)(img).dtype == img.dtype


def test_mediana_stack_en_el_dag_corrige_cada_corte(registro):
    luz, *_ = _campo(32, 32)
    rng = np.random.default_rng(0)
    vol = np.stack([luz * (1 + 0.01 * rng.random(luz.shape)) for _ in range(5)])      # T=5
    img = BioImagenData.desde_array((vol[:, None, None] * 10).astype(np.uint16))        # [T,Z=1,C=1,Y,X]
    op = crear_operador(registro.metadatos("correccion", "sombreado_mediana_stack"), nodo="n",
                        params={"eje": "t"}, canal=0, aplicacion="global")
    r = op({"img": img})
    assert r.es_ok(), r.error.mensaje
    assert r.value.datos.shape == img.datos.shape


def test_el_dominio_correccion_esta_registrado(registro):
    nombres = {m.nombre for m in registro.listar("correccion")}
    assert {"sombreado_polinomial", "sombreado_plano", "sombreado_lowpass", "rollingBall"} <= nombres
    assert not registro.fallos_importacion.get("bioimagelab.metodos.corrector.iluminacion.sombreado")


def test_el_piso_evita_superficies_no_positivas_y_correcciones_explosivas():
    """Regresión: el QC mostró valores de ~1e12 porque el polinomio extrapolado cruzaba el cero en los bordes."""
    yy, xx = np.mgrid[:64, :64]
    img = (1 + 3000 * (xx / 63) ** 4).astype(np.float64)
    assert AjustePolinomial(grado=2, robusto=False, piso_relativo=0)(img).min() <= 0           # sin piso: el problema
    assert AjustePolinomial(grado=2, robusto=False)(img).min() > 0                              # con piso: superficie válida
    corregida = SombreadoPolinomial(grado=2, robusto=False)(img)
    assert np.isfinite(corregida).all() and corregida.max() < 100 * img.max()
