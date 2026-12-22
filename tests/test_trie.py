from bioimagelab.cli.Trie_Prefijos import IndiceCatalogo, TriePrefijos


def test_trie_basico():
    t = TriePrefijos()
    for p in ["fft_pasabajo", "fft_pasaalto", "otsu", "otsu_multi"]:
        t.insertar(p, p.upper())
    assert len(t) == 4 and "otsu" in t and t.buscar("otsu") == "OTSU"
    assert [k for k, _ in t.con_prefijo("fft_")] == ["fft_pasaalto", "fft_pasabajo"]
    assert t.prefijo_comun("fft_p") == "fft_pasa"
    assert t.con_prefijo("zzz") == []


def test_trie_eliminar_poda_ramas():
    t = TriePrefijos(); t.insertar("ab"); t.insertar("abc")
    assert t.eliminar("abc") and "ab" in t and "abc" not in t and t.con_prefijo("abc") == []
    assert not t.eliminar("nope")


def test_indice_catalogo(registro):
    idx = IndiceCatalogo(registro)
    assert "segmentacion/otsu" in idx.completar("seg")
    assert idx.metodos("filtracion/fft")

def test_autocompletar_no_recorta_el_catalogo(registro):
    # antes cortaba en 50 resultados: por orden alfabético nunca llegaba a cuantificacion ni a realzado
    opciones = IndiceCatalogo(registro).completar("")
    assert all(m.clave in opciones for m in registro.todos())
