"""Tests de la API web: ejemplos, ejecución con una imagen real y descarga de resultados."""
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient

from bioimagelab.api import Configuracion_Api
from bioimagelab.api.Esqueleto_Api import crear_app
from bioimagelab.api.Utilidades_Api import elegir_imagen_principal, ics_sin_ids, ids_sin_ics, imagenes_principales

EJEMPLOS = Path(__file__).resolve().parents[1] / "ejemplos"
IMAGEN = "lgg1-daf-2 lgg1A+lgg2 D - 1"


@pytest.fixture
def cliente(tmp_path, monkeypatch):
    # las ejecuciones se guardan en una carpeta temporal, no en el repo
    monkeypatch.setattr(Configuracion_Api, "DIR_SUBIDAS", tmp_path / "subidas")
    monkeypatch.setattr(Configuracion_Api, "DIR_RESULTADOS", tmp_path / "resultados")
    monkeypatch.setattr(Configuracion_Api, "DIR_ZIPS", tmp_path / "zips")
    return TestClient(crear_app())


def archivos_ics(nombre=IMAGEN):
    """El par .ics/.ids de ejemplo, opcionalmente con otro nombre (para simular otra imagen en un batch)."""
    return [("archivos", (nombre + ext, (EJEMPLOS / (IMAGEN + ext)).read_bytes())) for ext in (".ics", ".ids")]


def test_elegir_imagen_principal_prefiere_ics():
    assert elegir_imagen_principal([Path("a.ids"), Path("a.ics")]).name == "a.ics"
    assert elegir_imagen_principal([Path("b.tif")]).name == "b.tif"


def test_frontend_y_ejemplos(cliente):
    assert cliente.get("/").status_code == 200
    nombres = [e["nombre"] for e in cliente.get("/ejemplos").json()]
    assert "pipeline_basico" in nombres


def test_ejecutar_y_descargar(cliente):
    yaml = (EJEMPLOS / "pipeline_basico.yaml").read_text(encoding="utf-8")
    r = cliente.post("/ejecuciones", data={"yaml": yaml}, files=archivos_ics())
    assert r.status_code == 200
    d = r.json()
    img = d["imagenes"][0]
    assert d["ok"], img["errores"]
    assert len(d["imagenes"]) == 1 and d["combinadas"] == []      # una sola imagen: nada que combinar
    assert img["tablas"]
    assert cliente.get(img["tablas"][0]["url"]).status_code == 200
    z = cliente.get(f"/ejecuciones/{d['id']}/zip")
    assert z.status_code == 200
    assert z.content[:2] == b"PK"          # así empiezan todos los .zip


def test_ids_sin_ics():
    assert ids_sin_ics(["a.ids"]) == ["a.ids"]
    assert ids_sin_ics(["a.ics", "a.ids"]) == []
    assert ids_sin_ics(["a.ics", "b.ids"]) == ["b.ids"]


def test_subir_solo_ids_da_400(cliente):
    yaml = (EJEMPLOS / "pipeline_basico.yaml").read_text(encoding="utf-8")
    r = cliente.post("/ejecuciones", data={"yaml": yaml}, files=archivos_ics()[1:])   # solo el .ids
    assert r.status_code == 400
    assert "falta el .ics" in r.json()["detail"]


def test_no_se_puede_salir_de_la_carpeta(cliente):
    r = cliente.get("/ejecuciones/abc/archivos/../../../pyproject.toml")
    assert r.status_code == 404


# ---- armador de pipelines: lo que hace la web al agregar pasos ----------------------------------

PASOS_ARMADOS = [
    {"metodo": "max_norm", "dominio": "normalizacion", "canal": 3},
    {"metodo": "to_uint8", "dominio": "normalizacion", "canal": 3},
    {"metodo": "otsu", "dominio": "segmentacion", "canal": "C3"},       # tras to_uint8 queda un canal: C3
    {"metodo": "area", "dominio": "cuantificacion", "canal": "C3", "params": {"por_region": True}},
]


def test_catalogo_y_ficha_de_un_metodo(cliente):
    catalogo = cliente.get("/metodos").json()
    assert any(m["dominio"] == "segmentacion" and m["nombre"] == "otsu" for m in catalogo)
    ficha = cliente.get("/metodos/filtracion/fft_pasabajo").json()
    assert [p["nombre"] for p in ficha["parametros"]] == ["radio"]       # con esto se arma el formulario


def test_metodo_inexistente_da_404(cliente):
    assert cliente.get("/metodos/segmentacion/no_existe").status_code == 404


def test_yaml_desde_pasos_respeta_orden_y_valores(cliente):
    r = cliente.post("/yaml/pasos", json={"nombre": "mi_pipeline", "pasos": PASOS_ARMADOS})
    assert r.status_code == 200
    yaml = r.json()["yaml"]
    assert "nombre_pipeline: mi_pipeline" in yaml
    orden = [yaml.index(f"metodo: {p['metodo']}") for p in PASOS_ARMADOS]
    assert orden == sorted(orden)                                         # los pasos salen en el orden elegido
    assert "canal: C3" in yaml and "por_region: true" in yaml


def test_pipeline_armado_es_valido(cliente):
    yaml = cliente.post("/yaml/pasos", json={"nombre": "mi_pipeline", "pasos": PASOS_ARMADOS}).json()["yaml"]
    v = cliente.post("/validar", json={"yaml": yaml}).json()
    assert v["valido"], v


def test_pipeline_armado_se_ejecuta(cliente):
    yaml = cliente.post("/yaml/pasos", json={"nombre": "mi_pipeline", "pasos": PASOS_ARMADOS}).json()["yaml"]
    d = cliente.post("/ejecuciones", data={"yaml": yaml}, files=archivos_ics()).json()
    img = d["imagenes"][0]
    assert d["ok"], img["errores"]
    assert [t["nombre"] for t in img["tablas"]] == ["cuantificacion_area.tsv"]


def test_metodo_desconocido_no_valida(cliente):
    pasos = [{"metodo": "no_existe", "canal": 0}]
    yaml = cliente.post("/yaml/pasos", json={"nombre": "malo", "pasos": pasos}).json()["yaml"]
    v = cliente.post("/validar", json={"yaml": yaml}).json()
    assert not v["valido"]


def test_canal_equivocado_falla_al_ejecutar_y_lo_explica(cliente):
    pasos = [dict(p) for p in PASOS_ARMADOS]
    pasos[2]["canal"] = 3                                                 # error típico: 3 en vez de C3
    yaml = cliente.post("/yaml/pasos", json={"nombre": "mi_pipeline", "pasos": pasos}).json()["yaml"]
    d = cliente.post("/ejecuciones", data={"yaml": yaml}, files=archivos_ics()).json()
    assert not d["ok"]
    assert any("Canal 3 no existe" in e["mensaje"] for e in d["imagenes"][0]["errores"])


# ---- batch: varias imágenes en una sola ejecución --------------------------------------------------

def test_imagenes_principales_ignora_los_ids():
    rutas = [Path("a.ics"), Path("a.ids"), Path("b.tif"), Path("c.png")]
    assert [r.name for r in imagenes_principales(rutas)] == ["a.ics", "b.tif", "c.png"]


def test_batch_procesa_cada_imagen_y_combina_las_tablas(cliente):
    yaml = (EJEMPLOS / "pipeline_basico.yaml").read_text(encoding="utf-8")
    archivos = archivos_ics("gusano_1") + archivos_ics("gusano_2")
    d = cliente.post("/ejecuciones", data={"yaml": yaml}, files=archivos).json()
    assert d["ok"]
    assert [i["imagen"] for i in d["imagenes"]] == ["gusano_1.ics", "gusano_2.ics"]

    combinadas = {t["nombre"]: t["url"] for t in d["combinadas"]}
    assert "cuantificacion_area.tsv" in combinadas
    texto = cliente.get(combinadas["cuantificacion_area.tsv"]).text
    filas = texto.strip().split("\n")
    assert filas[0].startswith("imagen\t")                       # la columna nueva va primero
    assert len(filas) == 3                                        # encabezado + una fila por imagen
    assert "gusano_1.ics" in filas[1] and "gusano_2.ics" in filas[2]


# ---- historial ----------------------------------------------------------------------------------

def test_historial_lista_y_recupera_ejecuciones(cliente):
    assert cliente.get("/ejecuciones").json() == []               # carpeta temporal: arranca vacío
    yaml = (EJEMPLOS / "pipeline_basico.yaml").read_text(encoding="utf-8")
    d = cliente.post("/ejecuciones", data={"yaml": yaml}, files=archivos_ics()).json()

    lista = cliente.get("/ejecuciones").json()
    assert [e["id"] for e in lista] == [d["id"]]
    assert lista[0]["imagenes"] == 1 and lista[0]["ok"]

    guardada = cliente.get(f"/ejecuciones/{d['id']}").json()
    assert guardada == d                                          # lo mismo que devolvió al ejecutar


def test_ejecucion_inexistente_da_404(cliente):
    assert cliente.get("/ejecuciones/no_existe").status_code == 404



# ---- borrar ejecuciones -------------------------------------------------------------------------

def test_borrar_ejecucion_la_saca_del_historial_y_del_disco(cliente):
    yaml = (EJEMPLOS / "pipeline_basico.yaml").read_text(encoding="utf-8")
    d = cliente.post("/ejecuciones", data={"yaml": yaml}, files=archivos_ics()).json()
    cliente.get(f"/ejecuciones/{d['id']}/zip")                      # que también exista el zip

    r = cliente.delete(f"/ejecuciones/{d['id']}")
    assert r.status_code == 200
    assert cliente.get("/ejecuciones").json() == []                 # ya no está en el historial
    assert cliente.get(f"/ejecuciones/{d['id']}").status_code == 404


def test_borrar_ejecucion_inexistente_da_404(cliente):
    assert cliente.delete("/ejecuciones/no_existe").status_code == 404


def test_borrar_no_puede_salir_de_la_carpeta(cliente, tmp_path):
    otra = tmp_path / "no_tocar"
    otra.mkdir()
    r = cliente.delete("/ejecuciones/..%2F..%2Fno_tocar")
    assert r.status_code == 404
    assert otra.exists()                                            # no se borró nada de afuera



# ---- .ics sin su .ids: hay que avisar ANTES de ejecutar ------------------------------------------

def test_ics_sin_ids():
    assert ics_sin_ids(["a.ics"]) == ["a.ics"]
    assert ics_sin_ids(["a.ics", "a.ids"]) == []
    assert ics_sin_ids(["a.ics", "a.ids", "b.ics"]) == ["b.ics"]
    assert ics_sin_ids(["c.tif"]) == []                             # otros formatos no necesitan pareja


def test_subir_solo_ics_da_400(cliente):
    yaml = (EJEMPLOS / "pipeline_basico.yaml").read_text(encoding="utf-8")
    r = cliente.post("/ejecuciones", data={"yaml": yaml}, files=archivos_ics()[:1])   # solo el .ics
    assert r.status_code == 400
    assert "falta el .ids" in r.json()["detail"]
    assert cliente.get("/ejecuciones").json() == []                 # no se ejecutó nada: historial vacío

def test_static_sirve_los_archivos_del_frontend(cliente):
    # /static/... sirve lo que está en api/web/ (ahí van a ir el css y el js separados)
    r = cliente.get("/static/index.html")
    assert r.status_code == 200
    assert "BioImageLab" in r.text
    assert cliente.get("/static/no_existe.js").status_code == 404

def test_la_pagina_carga_su_css_y_su_js(cliente):
    # index.html ya no tiene el css ni el js adentro: los pide a /static
    html = cliente.get("/").text
    assert '/static/css/estilos.css' in html and '/static/js/main.js' in html
    for archivo in ("css/estilos.css", "js/main.js", "js/api.js", "js/armador.js", "js/resultados.js",
                    "js/historial.js", "js/errores.js", "js/estado.js", "js/util.js"):
        assert cliente.get(f"/static/{archivo}").status_code == 200, archivo

def test_la_ejecucion_guarda_su_yaml_para_reusarlo(cliente):
    yaml = (EJEMPLOS / "pipeline_basico.yaml").read_text(encoding="utf-8")
    d = cliente.post("/ejecuciones", data={"yaml": yaml}, files=archivos_ics()).json()
    assert d["yaml"] == yaml                                          # en la respuesta
    assert cliente.get(f"/ejecuciones/{d['id']}").json()["yaml"] == yaml   # y guardado en el historial

def test_el_servidor_dibuja_sin_ventanas():
    # Con el backend de ventanas (TkAgg), generar gráficos desde la API mata el servidor en Windows
    import matplotlib
    import bioimagelab.api.Esqueleto_Api  # noqa: F401  (al importarlo se configura matplotlib)
    assert matplotlib.get_backend().lower() == "agg"