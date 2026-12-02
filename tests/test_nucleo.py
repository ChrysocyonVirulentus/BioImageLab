import pytest
from bioimagelab.nucleo.Either_Result import Ok, Err, ErrorPipeline, combinar, particionar, secuenciar
from bioimagelab.nucleo.Tipos_Dato import TipoDato, es_compatible


def test_either_map_bind_y_captura_de_excepciones():
    assert Ok(3).map(lambda x: x + 1).bind(lambda x: Ok(x * 2)).value == 8
    r = Ok(1).map(lambda x: 1 / 0)
    assert r.es_err() and isinstance(r.error, ErrorPipeline)


def test_err_cortocircuita():
    e = Err(ErrorPipeline("x", "boom"))
    assert e.map(lambda x: x).es_err() and e.bind(lambda x: Ok(1)).es_err()


def test_combinar_lista_todas_las_dependencias_fallidas():
    r = combinar({"a": Err(ErrorPipeline("x", "m1")), "b": Err(ErrorPipeline("x", "m2"))}, lambda a, b: 1, nodo="n")
    assert "m1" in r.error.mensaje and "m2" in r.error.mensaje and r.error.nodo == "n"


def test_batch_particionar_no_frena_en_el_primer_error():
    oks, errs = particionar([Ok(1), Err(ErrorPipeline("x", "m")), Ok(3)])
    assert oks == [1, 3] and len(errs) == 1
    assert secuenciar([Ok(1), Err(ErrorPipeline("x", "m"))]).es_err()


def test_contratos_de_tipo():
    assert es_compatible(TipoDato.IMAGEN, TipoDato.MASCARA)          # una máscara es una imagen
    assert not es_compatible(TipoDato.MASCARA, TipoDato.IMAGEN)      # pero no al revés
    assert es_compatible(TipoDato.CUALQUIERA, TipoDato.TABLA)


def test_registro_infiere_puertos_y_salida(registro):
    otsu = registro.metadatos("segmentacion", "otsu")
    assert otsu.salida is TipoDato.MASCARA
    q = registro.metadatos("cuantificacion", "media_intensidad")
    assert {p.nombre: p.tipo for p in q.puertos} == {"img_segmentada": TipoDato.MASCARA, "img_procesada": TipoDato.IMAGEN}
    assert q.salida is TipoDato.TABLA
    assert len(registro.todos()) >= 150


def test_registro_sugiere_ante_typo(registro):
    with pytest.raises(KeyError, match="Quisiste decir"):
        registro.resolver("otsuu")
