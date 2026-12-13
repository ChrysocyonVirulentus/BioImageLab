"""Correctores de artefactos y de deformación (registro), y medición de deriva."""
import cv2
import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

from bioimagelab.especificacion.Constructor import Constructor
from bioimagelab.especificacion.Yaml_Pipeline import leer_yaml
from bioimagelab.metodos.corrector.artefactos.dead_pixels import DeadPixels
from bioimagelab.metodos.corrector.artefactos.hot_pixels import HotPixels
from bioimagelab.metodos.corrector.artefactos.striping import Striping
from bioimagelab.metodos.corrector.deformaciones.afin import RegistroAfin
from bioimagelab.metodos.corrector.deformaciones.b_splines import RegistroBSplines
from bioimagelab.metodos.corrector.deformaciones.demons import RegistroDemons
from bioimagelab.metodos.corrector.deformaciones.elastica import RegistroElastico
from bioimagelab.metodos.corrector.deformaciones.rigida import RegistroRigido
from bioimagelab.metodos.transformador.geometricos.Transformadores_Geometricos import TransformacionAfin, Traslacion
from bioimagelab.motor.Ejecutor import Ejecutor
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.nucleo.Tipos_Dato import BioImagenData

mse = lambda a, b: float(np.mean((a - b) ** 2))


@pytest.fixture(scope="module")
def textura():
    rng = np.random.default_rng(1)
    base = ndimage.gaussian_filter(rng.random((128, 128)), 4)
    return (base - base.min()) / (base.max() - base.min()) * 1000


def _vol(cuadros):
    return np.stack(cuadros)[:, None]                                    # [T, 1, Y, X]


@pytest.fixture(scope="module")
def fondo():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:64, :64]
    return 500 + 300 * np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2) / 200) + rng.normal(0, 10, (64, 64))


# ---------------------------------------------------------------- píxeles anómalos
def test_hot_pixels_se_corrigen_y_el_resto_queda_intacto(fondo):
    pts = [(5, 7), (20, 40), (50, 10)]
    img = fondo.copy()
    for p in pts:
        img[p] += 5000
    out = HotPixels()(img)
    assert all(abs(out[p] - fondo[p]) < 60 for p in pts)
    resto = np.ones(img.shape, bool)
    for p in pts:
        resto[p] = False
    assert np.array_equal(out[resto], img[resto])
    assert out.dtype == img.dtype


def test_hot_pixels_modo_temporal_corrige_solo_los_defectos_estables(fondo):
    rng = np.random.default_rng(3)
    vol = np.stack([fondo + rng.normal(0, 10, fondo.shape) for _ in range(6)])[:, None]
    vol[:, :, 10, 10] += 4000                                            # defecto estable
    vol[2, 0, 30, 30] += 4000                                            # espurio de un solo cuadro
    out = HotPixels(modo='temporal')(vol)
    assert out[:, :, 10, 10].max() < 1500 and out[2, 0, 30, 30] > 4000


def test_dead_pixels_con_valor_muerto(fondo):
    img = fondo.copy()
    img[10, 10] = 0
    img[40, 40] = 100                                                    # oscuro pero no es el valor muerto
    out = DeadPixels(valor_muerto=0)(img)
    assert abs(out[10, 10] - fondo[10, 10]) < 60 and out[40, 40] == 100


def test_demasiados_pixeles_anomalos_se_rechaza_en_vez_de_borrar_senal(fondo):
    ruidosa = fondo + np.random.default_rng(5).normal(0, 200, fondo.shape)
    with pytest.raises(ValueError, match="umbral es demasiado bajo"):
        HotPixels(umbral_sigma=0.5)(ruidosa)
    with pytest.raises(ValueError, match="impar"):
        HotPixels(tamano_ventana=4)


def test_striping_elimina_el_rayado_sin_tocar_la_iluminacion(fondo):
    rayas = np.random.default_rng(2).normal(0, 30, 64)
    sucia = fondo + rayas[:, None]
    alta_frecuencia = lambda im: float((im.mean(1) - ndimage.gaussian_filter1d(im.mean(1), 8)).std())
    limpia = Striping(sigma=8)(sucia)
    # Las rayas con escala mayor que `sigma` no se distinguen de la iluminación y quedan (~30 % aquí): es el compromiso del método
    assert alta_frecuencia(limpia) < 0.4 * alta_frecuencia(sucia)
    assert np.abs(ndimage.gaussian_filter(limpia, 8) - ndimage.gaussian_filter(fondo, 8)).max() < 25
    vertical = Striping(direccion='vertical', sigma=8)(fondo + rayas[None, :])
    assert float((vertical.mean(0) - ndimage.gaussian_filter1d(vertical.mean(0), 8)).std()) < 10


# ---------------------------------------------------------------- funciones de transformación nuevas
def test_traslacion_y_transformacion_afin_coinciden():
    img = np.zeros((20, 20))
    img[5, 5] = 1
    a = Traslacion(3, 2, interpolacion='nearest', modo_borde='constant')(img)
    b = TransformacionAfin([[1, 0, 2], [0, 1, 3]], interpolacion='nearest', modo_borde='constant')(img)
    assert np.argwhere(a > .5).tolist() == np.argwhere(b > .5).tolist() == [[8, 7]]
    with pytest.raises(ValueError, match="2x3"):
        TransformacionAfin([[1, 0], [0, 1]])


# ---------------------------------------------------------------- registro
def test_rigida_corrige_la_deriva_de_un_timelapse(textura):
    deriva = [(0, 0), (3.4, -2.1), (6.2, -4.0), (9.0, -6.5)]
    v = _vol([ndimage.shift(textura, s, order=3, mode='reflect') for s in deriva])
    out = RegistroRigido()(v)
    for t in range(1, 4):
        assert mse(out[t, 0], v[0, 0]) < 0.06 * mse(v[t, 0], v[0, 0])
    assert np.array_equal(out[0], v[0])                                  # la referencia queda intacta


@pytest.mark.parametrize("angulo", [3.0, -5.0, 12.0])
def test_rigida_con_rotacion(textura, angulo):
    giro = lambda im: cv2.warpAffine(ndimage.shift(im, (2, -3), order=3, mode='reflect'),
                                     cv2.getRotationMatrix2D((63.5, 63.5), angulo, 1), (128, 128),
                                     flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    v = _vol([textura, giro(textura)])
    out = RegistroRigido(rotacion=True, rotacion_maxima=20)(v)
    assert mse(out[1, 0], textura) < 0.1 * mse(v[1, 0], textura)


def test_rotacion_fuera_de_rango_falla_en_voz_alta_y_no_corrige_en_silencio(textura):
    giro = cv2.warpAffine(textura, cv2.getRotationMatrix2D((63.5, 63.5), 12.0, 1), (128, 128), borderMode=cv2.BORDER_REFLECT)
    with pytest.raises(ValueError, match="rotacion_maxima"):
        RegistroRigido(rotacion=True, rotacion_maxima=10)(_vol([textura, giro]))


def test_afin_corrige_escala_y_cizalla(textura):
    A = lambda s, sh, t: cv2.warpAffine(textura, np.array([[s, sh, t[0]], [0, s, t[1]]], float), (128, 128),
                                        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    v = _vol([textura, A(0.97, -0.03, (2, -1))])
    out = RegistroAfin()(v)
    assert mse(out[1, 0], textura) < 0.05 * mse(v[1, 0], textura)


@pytest.fixture(scope="module")
def deformada(textura):
    yy, xx = np.mgrid[:128, :128].astype(float)
    uy, ux = 3 * np.sin(2 * np.pi * xx / 128) + 1.0, 2.5 * np.cos(2 * np.pi * yy / 128) - 0.5
    return ndimage.map_coordinates(textura, [yy + uy, xx + ux], order=3, mode='reflect')


@pytest.mark.parametrize("cls", [RegistroDemons, RegistroElastico, RegistroBSplines])
def test_los_registros_no_rigidos_reducen_el_error_de_forma_drastica(textura, deformada, cls):
    out = cls()(_vol([textura, deformada]))
    assert mse(out[1, 0], textura) < 0.1 * mse(deformada, textura)
    assert np.array_equal(out[0, 0], textura)


def test_referencia_anterior_y_eje_z(textura):
    v = np.stack([ndimage.shift(textura, (2.0 * k, -1.5 * k), order=3, mode='reflect') for k in range(4)])[None]   # [T=1, Z=4, ...]
    out = RegistroRigido(eje='z', referencia='anterior')(v)
    for z in range(1, 4):
        assert mse(out[0, z], textura) < 0.1 * mse(v[0, z], textura)
    with pytest.raises(ValueError, match="al menos 2"):
        RegistroRigido(eje='t')(v)                                       # T = 1: no hay a qué alinear


def test_la_deriva_medida_coincide_y_desaparece_tras_corregir(textura):
    from bioimagelab.metodos.cuantificador.deriva.Cuantificadores_Deriva import Deriva
    deriva = [(0, 0), (3.4, -2.1), (6.2, -4.0)]
    v = _vol([ndimage.shift(textura, s, order=3, mode='reflect') for s in deriva])
    antes = Deriva()(v)
    assert np.allclose(antes[["deriva_y", "deriva_x"]].values, deriva, atol=0.15)
    despues = Deriva()(RegistroRigido()(v))
    assert despues["deriva_px"].max() < 0.3


def test_pipeline_deriva_antes_correccion_deriva_despues(registro, textura):
    deriva = [(0, 0), (3.4, -2.1), (6.2, -4.0), (9.0, -6.5)]
    img = BioImagenData.desde_array(_vol([ndimage.shift(textura, s, order=3, mode='reflect') for s in deriva])[:, :, None])
    y = ("nombre_pipeline: reg\netapas:\n"
         "  - m: [{metodo: deriva, canal: 0, nombre: deriva_antes}]\n"
         "  - c: [{metodo: rigida, canal: 0}]\n"
         "  - p: [{metodo: deriva, canal: 0, nombre: deriva_despues}]\n")
    res = Ejecutor(registro).ejecutar(Constructor(registro).construir(leer_yaml(y).unwrap()), img, ModoEjecucion.ESTRICTO)
    assert res.ok(), [e.mensaje for e in res.errores()]
    t = res.tablas()
    assert t["deriva_antes"]["deriva_px"].max() > 10 and t["deriva_despues"]["deriva_px"].max() < 0.5


def test_correctores_registrados_con_global_por_defecto(registro):
    for n in ("hot_pixels", "dead_pixels", "striping", "rigida", "afin", "demons", "elastica", "b_splines"):
        m = registro.metadatos("correccion", n)
        assert m.ejecutable and m.salida.value == "imagen"
        if n != "striping":
            assert m.aplicacion_por_defecto == "global"
