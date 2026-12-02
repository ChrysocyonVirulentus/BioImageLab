import numpy as np
from bioimagelab.entrada_salida.Lectores import leer_imagen
from bioimagelab.especificacion.Yaml_Pipeline import leer_yaml
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.servicio.Servicio_Pipeline import ServicioPipeline
from bioimagelab.servicio.Sesion_Interactiva import SesionInteractiva
from bioimagelab.especificacion.Especificacion_Pipeline import PasoSpec

YAML = ("nombre_pipeline: s\netapas:\n  - a: [{metodo: to_uint8, canal: null, tipo_aplicacion: global}]\n"
        "  - b: [{metodo: otsu, canal: 0}]\n  - c: [{metodo: area, canal: 0}]\n")


def _escribir_ics(carpeta, nombre="sint", dtype="<u2", C=2, Y=16, X=16):
    """ICS v1 sintético: orden 'bits ch x y' (canal el eje más rápido), igual que los .ics reales del proyecto."""
    a = (np.random.default_rng(1).random((Y, X, C)) * 1000).astype(dtype)
    (carpeta / f"{nombre}.ics").write_text(
        f"\t\nics_version\t1.0\nfilename\t{nombre}\nlayout\tparameters\t4\nlayout\torder\tbits\tch\tx\ty\n"
        f"layout\tsizes\t16\t{C}\t{X}\t{Y}\nlayout\tsignificant_bits\t16\nrepresentation\tformat\tinteger\n"
        f"representation\tsign\tunsigned\nrepresentation\tbyte_order\t1\t2\nend\n")
    (carpeta / f"{nombre}.ids").write_bytes(a.tobytes())
    return a


def test_lector_ics_nativo(tmp_path):
    a = _escribir_ics(tmp_path)
    img = leer_imagen(tmp_path / "sint.ids").unwrap()
    assert img.dims.shape == (1, 1, 2, 16, 16)
    assert np.array_equal(img.datos[0, 0, 1], a[:, :, 1])          # canal → eje más rápido


def test_lector_error_es_err_no_excepcion(tmp_path):
    assert leer_imagen(tmp_path / "no_existe.ids").es_err()
    (tmp_path / "x.xyz").write_text("a")
    assert "sin lector" in leer_imagen(tmp_path / "x.xyz").error.mensaje


def test_ejecutar_persiste_tabla_log_y_yaml(tmp_path):
    _escribir_ics(tmp_path)
    srv = ServicioPipeline(dir_salida=tmp_path / "out")
    r = srv.ejecutar(leer_yaml(YAML).unwrap(), tmp_path / "sint.ids", ModoEjecucion.ESTRICTO)
    assert r.ok, [e.mensaje for e in r.errores]
    carpeta = tmp_path / "out" / "s" / "sint"
    assert (carpeta / "cuantificacion_area.tsv").exists() and (carpeta / "log.txt").exists() and (carpeta / "pipeline.yaml").exists()
    assert "RESULTADO: OK" in (carpeta / "log.txt").read_text()


def test_batch_una_imagen_mala_no_frena_a_las_demas(tmp_path):
    _escribir_ics(tmp_path, "a"); _escribir_ics(tmp_path, "b")
    srv = ServicioPipeline(dir_salida=tmp_path / "out")
    res = srv.ejecutar_batch(leer_yaml(YAML).unwrap(), [tmp_path / "a.ids", tmp_path / "falta.ids", tmp_path / "b.ids"])
    assert [r.ok for r in res] == [True, False, True]
    assert "no existe" in (tmp_path / "out" / "s" / "falta" / "log.txt").read_text()


def test_log_dice_que_contrato_se_rompio(tmp_path):
    _escribir_ics(tmp_path)
    srv = ServicioPipeline(dir_salida=tmp_path / "out")
    spec = leer_yaml("nombre_pipeline: m\netapas:\n  - q: [{metodo: area, canal: 0}]\n").unwrap()
    r = srv.ejecutar(spec, tmp_path / "sint.ids", ModoEjecucion.ESTRICTO)
    txt = r.log.read_text()
    assert not r.ok and "contrato" in txt and "MASCARA" in txt and "NO EJECUTADO" in txt


def test_sesion_tiempo_real_descarta_pasos_invalidos_y_genera_yaml(tmp_path, registro, imagen):
    ses = SesionInteractiva(ServicioPipeline(registro=registro, dir_salida=tmp_path), imagen)
    assert ses.agregar(PasoSpec("area", canal=0))                       # sin máscara: se descarta
    assert ses.agregar(PasoSpec("to_uint8", canal=None, tipo_aplicacion="global")) == []
    assert ses.agregar(PasoSpec("otsu", canal=0)) == []
    assert ses.agregar(PasoSpec("area", canal=0)) == []
    y = ses.yaml()
    assert "area" in y and y.count("metodo: area") == 1
    assert ses.deshacer() and "area" not in ses.yaml()
    # el YAML generado es reutilizable en modo estricto
    assert ServicioPipeline(registro=registro, dir_salida=tmp_path).ejecutar(
        leer_yaml(ses.yaml()).unwrap(), _escribir_ics(tmp_path) is not None and tmp_path / "sint.ids", ModoEjecucion.ESTRICTO).ok


def test_cli_metodos_y_validar(tmp_path, capsys):
    import io
    from bioimagelab.cli.Aplicacion_Cli import main
    out = io.StringIO()
    assert main(["autocompletar", "seg"], out) == 0 and "segmentacion/otsu" in out.getvalue()
    p = tmp_path / "p.yaml"; p.write_text(YAML)
    out = io.StringIO()
    assert main(["validar", str(p)], out) == 0 and "DAG ejecutable" in out.getvalue()
