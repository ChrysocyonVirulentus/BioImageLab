"""Tests del batch en paralelo: da lo mismo que de a una, en orden, y una imagen mala no frena a las demás."""
import pandas as pd

from bioimagelab.especificacion.Yaml_Pipeline import leer_yaml
from bioimagelab.servicio import Servicio_Pipeline
from bioimagelab.servicio.Batch_Paralelo import procesos_recomendados
from bioimagelab.servicio.Servicio_Pipeline import ServicioPipeline
from tests.test_servicio_io import YAML, _escribir_ics

TABLA = "cuantificacion_area.tsv"


def test_en_paralelo_da_lo_mismo_que_de_a_una(tmp_path, monkeypatch):
    llamadas = []                                          # anota cuantas imagenes fueron a los procesos
    original = Servicio_Pipeline.ejecutar_en_paralelo

    def espia(config, spec, imagenes, *resto):
        llamadas.append(len(imagenes))
        return original(config, spec, imagenes, *resto)

    monkeypatch.setattr(Servicio_Pipeline, "ejecutar_en_paralelo", espia)

    for nombre in "abcd":
        _escribir_ics(tmp_path, nombre)
    imagenes = [tmp_path / f"{n}.ids" for n in ("a", "b", "falta", "c", "d")]      # "falta" no existe
    spec = leer_yaml(YAML).unwrap()
    srv = ServicioPipeline()

    de_a_una = srv.ejecutar_batch(spec, imagenes, dir_salida=tmp_path / "s1")
    paralelo = srv.ejecutar_batch(spec, imagenes, dir_salida=tmp_path / "s2", procesos=2, umbral_s=0)

    assert llamadas == [4]                                 # la primera va sola, las otras 4 en paralelo
    assert [r.ruta for r in paralelo] == imagenes                                 # mismo orden
    assert [r.ok for r in paralelo] == [r.ok for r in de_a_una] == [True, True, False, True, True]
    for n in "abcd":
        t1 = pd.read_csv(tmp_path / "s1" / "s" / n / TABLA, sep="\t")
        t2 = pd.read_csv(tmp_path / "s2" / "s" / n / TABLA, sep="\t")
        pd.testing.assert_frame_equal(t1, t2)


def test_si_es_rapido_no_arranca_procesos(tmp_path, monkeypatch):
    def no_llamar(*a):
        raise AssertionError("no hacía falta arrancar procesos")
    monkeypatch.setattr(Servicio_Pipeline, "ejecutar_en_paralelo", no_llamar)
    for nombre in "abc":
        _escribir_ics(tmp_path, nombre)
    imagenes = [tmp_path / f"{n}.ids" for n in "abc"]
    res = ServicioPipeline().ejecutar_batch(leer_yaml(YAML).unwrap(), imagenes, dir_salida=tmp_path / "s",
                                            procesos=4, umbral_s=1000)
    assert [r.ok for r in res] == [True, True, True]


def test_procesos_recomendados_entre_1_y_4():
    assert 1 <= procesos_recomendados() <= 4


def test_el_batch_suelta_lo_pesado(tmp_path):
    for nombre in "ab":
        _escribir_ics(tmp_path, nombre)
    imagenes = [tmp_path / f"{n}.ids" for n in "ab"]
    res = ServicioPipeline().ejecutar_batch(leer_yaml(YAML).unwrap(), imagenes, dir_salida=tmp_path / "s")
    assert [r.ok for r in res] == [True, True]
    assert all(r.ejecucion is None for r in res)           # si no, la memoria crece con cada imagen