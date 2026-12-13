"""Arquitectura multiescala: ResultadoMultiescala homologado, descomposiciones, operaciones y reconstrucción en el DAG."""
import numpy as np
import pandas as pd
import pytest

from bioimagelab.especificacion.Constructor import Constructor
from bioimagelab.especificacion.Yaml_Pipeline import leer_yaml
from bioimagelab.motor.Aplicador import crear_operador
from bioimagelab.motor.Ejecutor import Ejecutor
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.nucleo.Multiescala import ResultadoMultiescala
from bioimagelab.nucleo.Tipos_Dato import BioImagenData, TipoDato

FAMILIAS = [("wavelet", {"niveles": 3}), ("piramide_laplaciana", {"niveles": 3}), ("espacio_escala", {"niveles": 3})]


def _escena(ruido=0.0, seed=0, shape=(64, 63)):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    limpia = 1000.0 * (((yy - 30) ** 2 + (xx - 30) ** 2 < 150) + 0.5 * (np.abs(xx - 45) < 2))
    return limpia, limpia + rng.normal(0, ruido, shape)


def _bio(arr2d, canales=1, zs=1):
    return BioImagenData.desde_array(np.broadcast_to(arr2d, (1, zs, canales, *arr2d.shape)).copy())


def _op(registro, dom, nom, **k):
    return crear_operador(registro.metadatos(dom, nom), nodo="x", canal=0, **k)


def _descomponer(registro, nombre, img, **params):
    r = _op(registro, "multiescala", nombre, params=params)({"img": img})
    assert r.es_ok(), r.error.mensaje
    return r.value


def _psnr(a, b):
    return 10 * np.log10(a.max() ** 2 / np.mean((a - b) ** 2))


@pytest.mark.parametrize("nombre,params", FAMILIAS)
def test_la_reconstruccion_sin_operaciones_es_exacta_para_todas_las_familias(registro, nombre, params):
    _, img = _escena(ruido=30)
    bio = _bio(img, canales=2, zs=2)
    ms = _op(registro, "multiescala", nombre, params=params)
    r = crear_operador(registro.metadatos("multiescala", nombre), nodo="x", params=params, canal=None)({"img": bio})
    assert r.es_ok() and isinstance(r.value, ResultadoMultiescala)
    assert r.value.forma == (1, 2, 2) and r.value.escalas == 3
    rec = _op(registro, "multiescala", "reconstruir")({"ms": r.value}).value
    assert rec.dims.shape == bio.dims.shape and rec.canales == bio.canales
    assert np.abs(rec.datos - bio.datos).max() < 1e-8


def test_todas_las_familias_usan_la_misma_convencion(registro):
    _, img = _escena(ruido=10)
    for nombre, params in FAMILIAS:
        ms = _descomponer(registro, nombre, _bio(img), **params)
        assert ms.aproximacion.ndim == 5 and all(b.ndim == 5 for _, _, b in ms.iterar())
        assert [e for e, _, _ in ms.iterar()][0] == 1                                   # escala 1 = la más fina
        assert ms.nombres_bandas == (("H", "V", "D") if nombre == "wavelet" else ("L",) if nombre == "piramide_laplaciana" else ("DoG",))
    wav = _descomponer(registro, "wavelet", _bio(img), niveles=3)
    assert wav.detalles[0][0].shape[-1] > wav.detalles[-1][0].shape[-1]                # la escala 1 es más grande que la N


def test_resultado_multiescala_valida_su_estructura():
    ok = np.zeros((1, 1, 1, 4, 4))
    with pytest.raises(ValueError, match="escalas"):
        ResultadoMultiescala(ok, ((ok,),), 2, "x")
    with pytest.raises(ValueError, match="dimensiones"):
        ResultadoMultiescala(np.zeros((4, 4)), (), 0, "x")
    with pytest.raises(ValueError, match="mismo número de bandas"):
        ResultadoMultiescala(ok, ((ok,), (ok, ok)), 2, "x")


def test_escalas_fuera_de_rango_dan_un_error_claro(registro):
    ms = _descomponer(registro, "wavelet", _bio(_escena()[1]), niveles=2)
    r = _op(registro, "filtracion", "denoising_multiescala", params={"escalas": [5]})({"ms": ms})
    assert r.es_err() and "fuera de rango" in r.error.mensaje and "1 = la más fina" in r.error.mensaje


def test_denoising_mejora_el_psnr_y_es_selectivo(registro):
    limpia, ruidosa = _escena(ruido=80)
    ms = _descomponer(registro, "wavelet", _bio(ruidosa), wavelet="db4", niveles=3)
    recon = lambda d: _op(registro, "multiescala", "reconstruir")({"ms": d}).value.datos[0, 0, 0]
    suave = _op(registro, "filtracion", "denoising_multiescala")({"ms": ms}).value                  # umbral universal, soft, todas las escalas
    dura = _op(registro, "filtracion", "denoising_multiescala", params={"modo_umbral": "hard", "escalas": [1, 2]})({"ms": ms}).value
    assert _psnr(limpia, recon(suave)) > _psnr(limpia, ruidosa)                         # el soft universal es conservador: mejora poco
    assert _psnr(limpia, recon(dura)) > _psnr(limpia, ruidosa) + 3                      # hard sobre las escalas finas: > 3 dB mejor
    den = suave
    solo1 = _op(registro, "filtracion", "denoising_multiescala", params={"escalas": [1]})({"ms": ms}).value
    assert np.array_equal(solo1.aproximacion, ms.aproximacion)                          # la aproximación no se toca
    assert not np.array_equal(solo1.detalles[0][0], ms.detalles[0][0])                  # la escala 1 sí
    assert np.array_equal(solo1.detalles[1][0], ms.detalles[1][0])                      # las demás no
    assert solo1.metadatos["historial"][0]["operacion"] == "denoising_multiescala"      # trazabilidad


def test_realce_multiplica_los_coeficientes_de_las_escalas_elegidas(registro):
    ms = _descomponer(registro, "piramide_laplaciana", _bio(_escena(ruido=20)[1]), niveles=3)
    r = _op(registro, "realzado", "realce_multiescala", params={"ganancia": [3.0, 0.5], "escalas": [1, 3]})({"ms": ms}).value
    assert np.allclose(r.detalles[0][0], 3.0 * ms.detalles[0][0]) and np.allclose(r.detalles[2][0], 0.5 * ms.detalles[2][0])
    assert np.array_equal(r.detalles[1][0], ms.detalles[1][0])
    assert _op(registro, "realzado", "realce_multiescala", params={"ganancia": [1, 2], "escalas": [1]})({"ms": ms}).es_err()


def test_compresion_conserva_la_fraccion_pedida(registro):
    ms = _descomponer(registro, "wavelet", _bio(_escena(ruido=20)[1]), niveles=3)
    c = _op(registro, "transformacion", "compresion_multiescala", params={"conservar": 0.1})({"ms": ms}).value
    h = c.metadatos["historial"][-1]
    assert abs(h["razon"] - 0.1) < 0.01
    total = sum(b.size for _, _, b in c.iterar())
    assert sum(int(np.count_nonzero(b)) for _, _, b in c.iterar()) <= 0.11 * total


def test_fusion_toma_los_detalles_mas_fuertes_de_cada_imagen(registro):
    limpia, _ = _escena()
    nitida_izq = limpia.copy()
    from scipy.ndimage import gaussian_filter
    borrosa = gaussian_filter(limpia, 3)
    a, b = limpia.copy(), limpia.copy()
    a[:, 32:] = borrosa[:, 32:]                      # A: nítida a la izquierda, borrosa a la derecha
    b[:, :32] = borrosa[:, :32]                      # B: al revés
    ma, mb = (_descomponer(registro, "wavelet", _bio(x), niveles=3) for x in (a, b))
    f = _op(registro, "transformacion", "fusion_multiescala")({"ms": ma, "ms_b": mb}).value
    rec = _op(registro, "multiescala", "reconstruir")({"ms": f}).value.datos[0, 0, 0]
    assert _psnr(limpia, rec) > max(_psnr(limpia, a), _psnr(limpia, b))                 # recupera lo nítido de ambas
    otra = _descomponer(registro, "piramide_laplaciana", _bio(a), niveles=3)
    assert _op(registro, "transformacion", "fusion_multiescala")({"ms": ma, "ms_b": otra}).es_err()   # familias distintas


def test_estadisticos_y_textura_son_tablas_coherentes(registro):
    ms = _descomponer(registro, "wavelet", _bio(_escena(ruido=30)[1], zs=2), niveles=3)
    t = _op(registro, "cuantificacion", "estadisticos_multiescala")({"ms": ms}).value
    assert isinstance(t, pd.DataFrame) and len(t) == 2 * (1 + 3 * 3)                    # 2 cortes × (aproximación + 3 escalas × 3 bandas)
    assert np.allclose(t.groupby(["t", "z"])["energia_relativa"].sum(), 1.0)
    assert set(t["banda"]) == {"A", "H", "V", "D"} and t["escala"].min() == 0
    x = _op(registro, "cuantificacion", "textura_multiescala")({"ms": ms}).value
    assert len(x) == 2 and {"energia_e1_H", "energia_e3_D", "ratio_fino_grueso", "entropia_energia"} <= set(x.columns)


YAML_OK = """
nombre_pipeline: ms
etapas:
  - m: [{metodo: wavelet, canal: 0, params: {niveles: 3}}]
  - q: [{metodo: estadisticos_multiescala, nombre: antes}]
  - f: [{metodo: denoising_multiescala, params: {escalas: [1, 2]}}]
  - r: [{metodo: realce_multiescala, params: {ganancia: 1.5, escalas: [2, 3]}}]
  - x: [{metodo: reconstruir}]
  - s: [{metodo: to_uint8, canal: 0, tipo_aplicacion: global}, {metodo: otsu, canal: 0}]
"""


def _correr(registro, yaml_txt, img, modo=ModoEjecucion.ESTRICTO):
    g = Constructor(registro).construir(leer_yaml(yaml_txt).unwrap())
    return g, Ejecutor(registro).ejecutar(g, img, modo)


def test_pipeline_multiescala_completo_y_la_imagen_reconstruida_vuelve_al_dag(registro):
    g, res = _correr(registro, YAML_OK, _bio(_escena(ruido=60)[1]))
    assert res.ok(), [e.mensaje for e in res.errores()]
    assert "antes" in res.tablas()
    assert g.nodos["segmentacion_otsu"].salida is TipoDato.MASCARA
    assert [a.origen for a in g.entradas_de("normalizacion_to_uint8")] == ["multiescala_reconstruir"]    # sigue desde la reconstruida
    assert isinstance(res.cajas["multiescala_wavelet"].unwrap(), ResultadoMultiescala)


def test_sin_descomposicion_se_rompe_el_contrato_de_tipo(registro):
    y = "nombre_pipeline: x\netapas:\n  - f: [{metodo: denoising_multiescala}]\n"
    _, res = _correr(registro, y, _bio(_escena()[1]))
    assert not res.ejecutado and any("MULTIESCALA" in e.contrato for e in res.errores())


def test_una_descomposicion_sin_reconstruir_avisa_que_no_vuelve_al_pipeline(registro):
    y = "nombre_pipeline: x\netapas:\n  - m: [{metodo: wavelet, canal: 0}]\n  - f: [{metodo: denoising_multiescala}]\n"
    g, res = _correr(registro, y, _bio(_escena()[1]))
    avisos = [d.mensaje for d in res.diagnosticos if d.severidad.value == "warn"]
    assert any("reconstruye" in a for a in avisos)


def test_fusion_dentro_del_dag_exige_entradas_distintas(registro):
    base = "nombre_pipeline: f\netapas:\n  - m: [{metodo: wavelet, canal: C0, nombre: ma}, {metodo: wavelet, canal: C1, nombre: mb}]\n"
    img = _bio(_escena(ruido=20)[1], canales=2)
    _, malo = _correr(registro, base + "  - t: [{metodo: fusion_multiescala}]\n  - r: [{metodo: reconstruir}]\n", img)
    assert not malo.ejecutado and any("mismo nodo" in e.mensaje for e in malo.errores())
    ok = base + "  - t: [{metodo: fusion_multiescala, entradas: {ms: ma, ms_b: mb}}]\n  - r: [{metodo: reconstruir}]\n"
    _, bueno = _correr(registro, ok, img)
    assert bueno.ok(), [e.mensaje for e in bueno.errores()]


def test_los_metodos_viejos_ya_no_estan_registrados_pero_las_clases_siguen(registro):
    for dom, nom in (("filtracion", "wavelet"), ("transformacion", "wavelet"), ("filtracion", "piramide_laplaciana")):
        with pytest.raises(KeyError):
            registro.metadatos(dom, nom)
    from bioimagelab.metodos.filtrador.multiescala.Filtros_Multiescala import PiramideLaplaciana, WaveletTransform  # noqa: F401
    assert {m.nombre for m in registro.listar("multiescala")} == {"wavelet", "piramide_laplaciana", "espacio_escala", "reconstruir"}
