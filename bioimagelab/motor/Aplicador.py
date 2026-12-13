"""
Aplicador.py — El adaptador único entre una función agnóstica y un nodo del DAG.

ROL
    Reemplaza a los 8 `Controlador_*` (≈5.200 líneas, ~170 métodos `crear_*` que repetían lo que el
    registro ya sabe). Dado el metadato de un método (puertos, salida) y sus parámetros, construye un
    OPERADOR:  Mapping[puerto → dato]  →  Resultado[dato, ErrorPipeline].

    Es la frontera entre los dos mundos:
        np.ndarray (IMAGEN / MASCARA)  ──[método]──▶  np.ndarray  → BioImagenData   (misma forma)
        np.ndarray (IMAGEN + MASCARA)  ──[método]──▶  pd.DataFrame                  (cuantificación)
        pd.DataFrame (TABLA)           ──[método]──▶  pd.DataFrame                  (estadística)

    Las funciones NO saben de canales, ni de BioImagenData, ni de Either: eso se resuelve acá, una vez.

SE CONECTA CON
    - nucleo/Registro_Metodos.py → de dónde sale el metadato (puertos, salida, parámetros).
    - motor/Estrategias_Aplicacion.py → cómo se recorren los bloques.
    - motor/Ejecutor.py → llama al operador de cada nodo con las entradas ya resueltas.
    - nucleo/Either_Result.py → todo se devuelve como Ok/Err; acá se captura TODA excepción.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from bioimagelab.motor.Estrategias_Aplicacion import Aplicacion
from bioimagelab.nucleo.Either_Result import (ErrorPipeline, LogEvento, NivelLog, Ok, Err, Resultado)
from bioimagelab.nucleo.Registro_Metodos import MetadatosMetodo
from bioimagelab.nucleo.Tipos_Dato import BioImagenData, Dimensiones, TipoDato

Operador = Callable[[Mapping[str, Any]], Resultado]


# =====================================================================
# POLÍTICAS POR DOMINIO  (lo ÚNICO que diferenciaba de verdad a los 8 controladores)
# =====================================================================
@dataclass(frozen=True)
class PoliticaDominio:
    """
    Diferencias reales entre dominios, declaradas como datos y no como subclases.

        entrada_nativa   : no castear a float64; exigir uint8/uint16 (segmentación lo requería).
        dtype_salida     : forzar el dtype de la salida (segmentación → uint16, redondeando floats).
        ajustar_singletons: aceptar salidas [Y,X,1] / [1,Y,X] y reacomodarlas al bloque.
        mascara_01       : entregar las MASCARAS binarias (0/255) como 0/1 (los cuantificadores morfológicos
                           exigen binaria 0/1; los segmentadores devuelven 0/255).
    """
    entrada_nativa:     bool = False
    dtype_salida:       Optional[type] = None
    ajustar_singletons: bool = False
    mascara_01:         bool = False


POLITICAS: Dict[str, PoliticaDominio] = {
    "segmentacion":   PoliticaDominio(entrada_nativa=True, dtype_salida=np.uint16, ajustar_singletons=True),
    "cuantificacion": PoliticaDominio(mascara_01=True),
}
_POLITICA_BASE = PoliticaDominio()

# Métodos cuya salida NO tiene el shape de la entrada (sinograma, acumulador de Hough...):
# producen una imagen nueva de otro tamaño en vez de reemplazar el canal.
# Conversiones de tipo: el resultado debe quedar con ESE dtype (la segmentación lo exige a continuación).
CONVERSION_DTYPE: Dict[str, type] = {"to_uint8": np.uint8, "to_uint16": np.uint16}
SHAPE_LIBRE = frozenset({"radon", "integral_de_linea", "hough", "transformada_hilbert", "abel",
                         "remuestreo", "redimensionar"})   # los dos últimos: cambiar el tamaño ES su objetivo
Canal = Union[int, Sequence[int], None]      # None = todos los canales


# =====================================================================
# PARTICIÓN DE PARÁMETROS  (YAML `params:` → __init__ vs opciones de __call__)
# =====================================================================
def separar_parametros(meta: MetadatosMetodo, params: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Reparte `params:` entre el constructor y las opciones de llamada. Un nombre desconocido es un
    error de contrato (lo detecta el validador antes de ejecutar; acá se vuelve a comprobar).
    """
    en_init  = {p.nombre for p in meta.parametros}
    en_call  = {p.nombre for p in meta.opciones_llamada}
    init_kw, call_kw, desconocidos = {}, {}, []
    for k, v in params.items():
        if k in en_init:   init_kw[k] = v
        elif k in en_call: call_kw[k] = v
        else:              desconocidos.append(k)
    if desconocidos:
        raise ValueError(f"parámetros desconocidos para '{meta.clave}': {desconocidos}. "
                         f"Válidos: {sorted(en_init | en_call)}")
    return init_kw, call_kw


# =====================================================================
# VALORES PROVISORIOS Y ARRAYS DESDE YAML
# =====================================================================
def _completar_provisorios(meta: MetadatosMetodo, params: Dict[str, Any], nodo: str) -> Tuple[Dict[str, Any], List[LogEvento]]:
    """
    Parámetros OBLIGATORIOS no indicados que el método declaró con un valor provisorio (`defaults_provisorios`):
    se inyectan y se devuelve un AVISO por cada uno para el log. Así el método corre en cualquier DAG, pero el
    usuario queda advertido de que debe ajustarlo.
    """
    completos, avisos = dict(params), []
    for nombre, valor in meta.defaults_provisorios.items():
        if nombre not in completos:
            completos[nombre] = valor
            avisos.append(LogEvento(etapa=meta.clave, nivel=NivelLog.WARN,
                                    mensaje=f"nodo '{nodo}': se usó el valor PROVISORIO {nombre}={valor!r} porque no se indicó. "
                                            f"Ajústelo según su imagen: params: {{{nombre}: ...}}"))
    return completos, avisos


def _como_arrays(meta: MetadatosMetodo, kwargs: Dict[str, Any], llamada: bool = False) -> Dict[str, Any]:
    """
    Un YAML solo tiene listas: si el parámetro está anotado como np.ndarray (o List[np.ndarray]) y llega una lista,
    se convierte. Así los kernels, puntos y curvas se pueden escribir directamente en el YAML.
    """
    import inspect
    fn = meta.clase.__call__ if llamada else meta.clase.__init__
    firma = inspect.signature(fn).parameters
    out = dict(kwargs)
    for k, v in kwargs.items():
        anot = str(getattr(firma.get(k), "annotation", "")) if k in firma else ""
        if "ndarray" in anot and isinstance(v, (list, tuple)):
            lista_de_arrays = anot.replace("typing.", "").startswith(("List", "list", "Sequence"))
            out[k] = [np.asarray(x, dtype=float) for x in v] if lista_de_arrays else np.asarray(v, dtype=float)
    return out


def _con_avisos(r: Resultado, avisos: List[LogEvento]) -> Resultado:
    if not avisos:
        return r
    return Ok(r._value, r._log + tuple(avisos)) if isinstance(r, Ok) else Err(r._error, r._log + tuple(avisos))  # type: ignore[attr-defined]


# =====================================================================
# SALIDAS HETEROGÉNEAS → TABLA   (la frontera ndarray → DataFrame)
# =====================================================================
def _a_filas(res: Any, meta: MetadatosMetodo, avisos: List[str]) -> List[Dict[str, Any]]:
    """
    Punto de entrada de la conversión a TABLA. Si la clase declara `columnas_salida` y devuelve una
    tupla de vectores de igual largo (una NUBE DE PUNTOS, p. ej. bordes subpíxel), se genera una fila
    por punto con esas columnas; en cualquier otro caso rige `_a_fila` (escalares, dicts, vectores...).
    """
    if isinstance(res, pd.DataFrame):                   # el método ya devuelve una tabla (p. ej. una fila por cuadro)
        return res.to_dict("records")
    cols = getattr(meta.clase, "columnas_salida", None)
    if cols and isinstance(res, (tuple, list)) and len(res) == len(cols):
        vectores = [np.asarray(v).ravel() for v in res]
        if len({len(v) for v in vectores}) == 1:
            return [dict(zip(cols, fila)) for fila in zip(*[v.tolist() for v in vectores])] or \
                   [{c: float("nan") for c in cols}]        # sin puntos: una fila vacía conserva (t,z,canal)
    return _a_fila(res, meta.nombre, avisos)


def _a_fila(valor: Any, metrica: str, avisos: List[str]) -> List[Dict[str, Any]]:
    """
    Normaliza lo que devuelve un cuantificador para UN corte a una lista de filas (dicts).

        escalar          → 1 fila   {metrica: v}
        dict             → 1 fila   con sus entradas escalares (las vectoriales se aplanan abajo)
        array 1-D / list → n filas  {region: i, metrica: v_i}     (p. ej. Area por región)
        tupla            → entradas `metrica_0`, `metrica_1`...
        array N-D        → resumen (min, max, media, desvío) + aviso: una matriz no es una tabla.
    """
    if isinstance(valor, dict):
        fila: Dict[str, Any] = {}
        for k, v in valor.items():
            for sub in _a_fila(v, str(k), avisos):
                if len(sub) == 1:
                    fila.update(sub)
                else:  # vectorial dentro de un dict → columnas k_i
                    fila.update({f"{k}_{i}": x for i, x in enumerate(sub.values())})
        return [fila]
    if isinstance(valor, (tuple, list)) and not all(np.isscalar(x) for x in valor):
        fila = {}
        for i, v in enumerate(valor):
            for sub in _a_fila(v, f"{metrica}_{i}", avisos):
                fila.update(sub)
        return [fila]
    arr = np.asarray(valor)
    if arr.ndim == 0:
        return [{metrica: arr.item()}]
    if arr.ndim == 1:
        return [{"region": i, metrica: x.item()} for i, x in enumerate(arr)]
    avisos.append(f"'{metrica}' devolvió un array {arr.shape}: se resumió (min/max/media/desvío) en la tabla")
    return [{f"{metrica}_min": float(arr.min()), f"{metrica}_max": float(arr.max()),
             f"{metrica}_media": float(arr.mean()), f"{metrica}_desvio": float(arr.std())}]


# =====================================================================
# CREACIÓN DEL OPERADOR
# =====================================================================
def crear_operador(meta: MetadatosMetodo, *, nodo: str, params: Optional[Mapping[str, Any]] = None,
                   canal: Canal = 0, aplicacion: Optional[str] = None,
                   estilo: Optional[Any] = None) -> Operador:
    """
    Construye el operador de un nodo-método. Se llama UNA vez al compilar; el operador devuelto
    se ejecuta una vez por imagen (en batch, N veces).
    """
    etapa = f"{meta.dominio}/{meta.nombre}"

    def _err(msg: str, exc: Exception | None = None, contrato: str = "") -> Err:
        return Err(ErrorPipeline(etapa="ejecucion", mensaje=msg, metodo=meta.clave, nodo=nodo,
                                 contrato=contrato, causa=exc))

    def _operar(entradas: Mapping[str, Any]) -> Resultado:
        try:
            parametros = dict(params or {})
            estilo_nodo = parametros.pop("estilo", None)         # reservado: estilo propio de un gráfico
            parametros, avisos = _completar_provisorios(meta, parametros, nodo)
            init_kw, call_kw = separar_parametros(meta, parametros)
            init_kw, call_kw = _como_arrays(meta, init_kw), _como_arrays(meta, call_kw, llamada=True)
            instancia = meta.clase(**init_kw)
            if meta.salida is TipoDato.FIGURA:
                r = _ejecutar_figura(meta, instancia, entradas, call_kw, nodo, estilo_nodo or estilo)
            elif _es_directo(meta):
                r = _ejecutar_directo(meta, instancia, entradas, call_kw, nodo)
            elif meta.salida is TipoDato.MULTIESCALA:
                r = _ejecutar_descomposicion(meta, instancia, entradas, call_kw, nodo, canal)
            else:
                r = _ejecutar_volumen(meta, instancia, entradas, call_kw, nodo, canal, aplicacion)
            return _con_avisos(r, avisos)
        except Exception as e:  # frontera: ninguna excepción sale del nodo
            return _err(f"{type(e).__name__}: {e}", e)

    return _operar


def _ejecutar_figura(meta, instancia, entradas, call_kw, nodo, estilo_ref) -> Resultado:
    """
    Camino de los GRÁFICOS (TABLA o IMAGEN → FIGURA). El estilo se inyecta como `estetica` y rige
    solo durante la creación de la figura (contexto de matplotlib, sin efectos globales).
    """
    from bioimagelab.estetica.Registro_Estilos import cargar_estilo
    est = cargar_estilo(estilo_ref).unwrap()
    puerto = meta.puertos[0].nombre
    with est.contexto():
        fig = instancia(**{puerto: entradas[puerto]}, estetica=est, **call_kw)
    if not hasattr(fig, "savefig"):
        raise TypeError(f"'{meta.clave}' debía devolver una figura de matplotlib, devolvió {type(fig).__name__}")
    return Ok(fig, (LogEvento(etapa=meta.clave, mensaje=f"nodo '{nodo}' OK (figura, estilo '{est.nombre}')"),))


def _es_directo(meta: MetadatosMetodo) -> bool:
    """¿Todos sus puertos son datos que NO son un volumen de imagen (TABLA o MULTIESCALA)? Entonces se llama una sola vez."""
    return bool(meta.puertos) and all(p.tipo in (TipoDato.TABLA, TipoDato.MULTIESCALA) for p in meta.puertos)


def _ejecutar_directo(meta, instancia, entradas, call_kw, nodo) -> Resultado:
    """
    Camino de los métodos cuyas entradas son TABLAS o DESCOMPOSICIONES MULTIESCALA (no hay canales ni cortes que
    recorrer): se llama una vez con los datos y se verifica que la salida sea del tipo que el método declaró.
        TABLA → TABLA (estadística) · MULTIESCALA → MULTIESCALA (filtrar/realzar/fusionar) ·
        MULTIESCALA → TABLA (estadísticos por escala) · MULTIESCALA → IMAGEN (reconstruir)
    """
    from bioimagelab.nucleo.Multiescala import ResultadoMultiescala
    kwargs = {p.nombre: entradas[p.nombre] for p in meta.puertos if p.nombre in entradas}
    res = instancia(**kwargs, **call_kw)
    esperado = {TipoDato.TABLA: pd.DataFrame, TipoDato.MULTIESCALA: ResultadoMultiescala,
                TipoDato.IMAGEN: BioImagenData}.get(meta.salida)
    if esperado is not None and not isinstance(res, esperado):
        raise TypeError(f"'{meta.clave}' debía devolver {esperado.__name__}, devolvió {type(res).__name__}")
    if isinstance(res, pd.DataFrame) and res.empty:
        raise ValueError(f"'{meta.clave}' devolvió una tabla vacía")
    return Ok(res, (LogEvento(etapa=meta.clave, mensaje=f"nodo '{nodo}' OK ({meta.salida.value})"),))


def _ejecutar_descomposicion(meta, instancia, entradas, call_kw, nodo, canal) -> Resultado:
    """
    Camino de las DESCOMPOSICIONES multiescala (IMAGEN → MULTIESCALA): para cada canal pedido se llama al método con el
    volumen [T,Z,Y,X] y se apilan los resultados en un único ResultadoMultiescala [T,Z,C,h,w] (ver nucleo/Multiescala.py).
    """
    from bioimagelab.nucleo.Multiescala import ResultadoMultiescala
    puerto = next(p.nombre for p in meta.puertos if p.tipo is TipoDato.IMAGEN)
    principal: BioImagenData = entradas[puerto]
    cs = _canales_objetivo(canal, principal)
    partes = []
    for c in cs:
        parte = instancia(principal.volumen(c), **call_kw)
        if not isinstance(parte, ResultadoMultiescala):
            raise TypeError(f"'{meta.clave}' debía devolver un ResultadoMultiescala, devolvió {type(parte).__name__}")
        partes.append(parte)
    ms = ResultadoMultiescala.apilar_canales(partes, principal, cs)
    return Ok(ms, (LogEvento(etapa=meta.clave, mensaje=f"nodo '{nodo}' OK (descomposición: {ms.describir()})"),))


def _canales_objetivo(canal: Canal, img: BioImagenData) -> List[int]:
    """
    Traduce `canal` a índices. Acepta un índice, un NOMBRE de canal ('C1', 'R'...), una lista de ambos,
    o None (= todos). Los nombres sobreviven a las conversiones que dejan solo algunos canales
    (p. ej. to_uint8 sobre el canal 3 deja un único canal llamado 'C3').
    """
    if canal is None:
        return list(range(img.dims.C))
    if img.rol is TipoDato.MASCARA and img.dims.C == 1:
        return [0]      # una máscara ya es de un canal concreto: `canal` no aplica (cuantificadores solo-máscara)
    pedidos = list(canal) if isinstance(canal, (list, tuple)) else [canal]
    out: List[int] = []
    for c in pedidos:
        if isinstance(c, str) and c in img.canales:
            out.append(img.canales.index(c))
        elif isinstance(c, int) and 0 <= c < img.dims.C:
            out.append(c)
        else:
            raise ValueError(f"Canal {c!r} no existe. Canales disponibles: {list(img.canales)} "
                             f"(índices 0..{img.dims.C - 1})")
    return out


def _ejecutar_volumen(meta, instancia, entradas, call_kw, nodo, canal, aplicacion) -> Resultado:
    """Camino común de IMAGEN/MASCARA → (IMAGEN | MASCARA | TABLA), aplicando la estrategia por bloques."""
    politica = POLITICAS.get(meta.dominio, _POLITICA_BASE)
    presentes = [p for p in meta.puertos if p.nombre in entradas and isinstance(entradas[p.nombre], BioImagenData)]
    if not presentes:
        raise ValueError(f"'{meta.clave}' no recibió ninguna imagen: ningún nodo anterior alimenta sus puertos {[p.nombre for p in meta.puertos]}")
    # `canal` se interpreta sobre la IMAGEN (no sobre la máscara, que suele tener un solo canal)
    principal: BioImagenData = entradas[next((p for p in presentes if p.tipo is TipoDato.IMAGEN), presentes[0]).nombre]
    estrategia = Aplicacion.desde_texto(aplicacion or meta.aplicacion_por_defecto)
    avisos: List[str] = []
    cs = _canales_objetivo(canal, principal)

    resultados_canal: List[np.ndarray] = []
    filas: List[Dict[str, Any]] = []
    for c in cs:
        # volúmenes alineados [T,Z,Y,X], uno por puerto presente (canal c, o 0 si el puerto trae 1 solo)
        vols = {p.nombre: entradas[p.nombre].volumen(_canal_en(entradas[p.nombre], principal, c),
                                                     nativo=politica.entrada_nativa or meta.entrada_nativa)
                for p in meta.puertos if p.nombre in entradas and isinstance(entradas[p.nombre], BioImagenData)}
        if politica.entrada_nativa:   # contrato de dtype de la segmentación (ver PoliticaDominio)
            for p in meta.puertos:
                if p.tipo is TipoDato.IMAGEN and p.nombre in vols and vols[p.nombre].dtype not in (np.uint8, np.uint16):
                    raise TypeError(f"{meta.dominio.capitalize()} requiere uint8 o uint16 en '{p.nombre}', recibió "
                                    f"{vols[p.nombre].dtype}. Use la normalización 'to_uint8' o 'to_uint16' antes.")
        if politica.mascara_01:
            for p in meta.puertos:
                v = vols.get(p.nombre)
                if p.tipo is TipoDato.MASCARA and v is not None and set(np.unique(v)) <= {0, 255}:
                    vols[p.nombre] = (v > 0).astype(np.float64)
        shapes = {n: v.shape for n, v in vols.items()}
        if len(set(shapes.values())) != 1:
            raise ValueError(f"los puertos tienen dimensiones [T,Z,Y,X] distintas: {shapes}")
        shape = next(iter(shapes.values()))

        if meta.salida is TipoDato.TABLA:
            for idx in estrategia.bloques(shape):
                bloque = {n: v[idx] for n, v in vols.items()}
                res = instancia(**bloque, **call_kw)
                t, z = _indices_tz(idx)
                for fila in _a_filas(res, meta, avisos):
                    filas.append({"t": t, "z": z, "canal": principal.canales[c], **fila})
        elif meta.nombre in SHAPE_LIBRE:
            if estrategia is not Aplicacion.POR_CORTE_ESPACIOTEMPORAL:
                raise ValueError(f"'{meta.nombre}' produce una imagen de otro tamaño: use "
                                 f"tipo_aplicacion: por_corte_espaciotemporal")
            T, Z = shape[0], shape[1]
            cortes = {}
            for idx in estrategia.bloques(shape):
                bloque = {n: v[idx] for n, v in vols.items()}
                res = instancia(**bloque, **call_kw)
                cortes[idx] = _primario_libre(res, meta)
            formas = {a.shape for a in cortes.values()}
            if len(formas) != 1:
                raise ValueError(f"cortes con shapes de salida distintos: {formas}")
            Yn, Xn = formas.pop()
            salida = np.zeros((T, Z, Yn, Xn), dtype=np.float64)
            for (t, z), a in cortes.items():
                salida[t, z] = a
            resultados_canal.append(salida)
        else:
            salida = np.zeros(shape, dtype=np.float64)
            for idx in estrategia.bloques(shape):
                bloque = {n: v[idx] for n, v in vols.items()}
                res = instancia(**bloque, **call_kw)
                salida[idx] = _primario(res, bloque[next(iter(bloque))].shape, meta, avisos, politica)
            resultados_canal.append(salida)

    log = tuple(LogEvento(etapa=meta.clave, mensaje=a, nivel=NivelLog.WARN) for a in dict.fromkeys(avisos))
    info = LogEvento(etapa=meta.clave, mensaje=f"nodo '{nodo}' OK (canal(es) {cs}, {estrategia.value})")

    if meta.salida is TipoDato.TABLA:
        if not filas:
            raise ValueError("el método no produjo ninguna fila")
        return Ok(pd.DataFrame(filas), log + (info,))

    if politica.dtype_salida is not None:
        resultados_canal = [(np.round(r) if np.issubdtype(r.dtype, np.floating) else r).astype(politica.dtype_salida)
                            for r in resultados_canal]

    # Salidas que NO reemplazan un canal in situ → se empaquetan como imagen nueva de los canales procesados:
    #   - máscaras (rol MASCARA), - métodos de shape libre (otro tamaño), - conversiones de dtype.
    if meta.salida is TipoDato.MASCARA or meta.nombre in SHAPE_LIBRE:
        return Ok(_empaquetar(principal, cs, resultados_canal, meta.salida), log + (info,))
    if meta.nombre in CONVERSION_DTYPE:
        dt = CONVERSION_DTYPE[meta.nombre]
        # Un array 5D no puede mezclar dtypes. Si se convirtieron TODOS los canales se conservan los índices;
        # si no, la salida contiene solo los canales convertidos (y se avisa en la bitácora).
        todos = len(cs) == principal.dims.C and cs == sorted(cs)
        if todos:
            return Ok(_empaquetar(principal, cs, [r.astype(dt) for r in resultados_canal], TipoDato.IMAGEN), log + (info,))
        aviso = LogEvento(etapa=meta.clave, nivel=NivelLog.WARN,
                          mensaje=f"conversión a {np.dtype(dt).name} de los canales {cs}: la salida contiene SOLO esos "
                                  f"canales (reindexados desde 0)")
        return Ok(_empaquetar(principal, cs, [r.astype(dt) for r in resultados_canal], TipoDato.IMAGEN),
                  log + (aviso, info))

    # salida IMAGEN in situ: se reinserta canal por canal en una copia (nunca se muta la entrada)
    out = principal
    for c, r in zip(cs, resultados_canal):
        out = out.con_canal(c, r, TipoDato.IMAGEN)
    return Ok(out, log + (info,))


def _empaquetar(principal: BioImagenData, cs: List[int], resultados: List[np.ndarray], rol: TipoDato) -> BioImagenData:
    """Apila los canales procesados [T,Z,Y,X] en un BioImagenData nuevo [T,Z,C',Y',X'] con el rol dado."""
    datos = np.stack(resultados, axis=2)
    T, Z, C, Y, X = datos.shape
    return BioImagenData(datos, Dimensiones(T, Z, C, Y, X), tuple(principal.canales[c] for c in cs),
                         principal.ruta_origen, dict(principal.metadata), principal.es_bioformato,
                         TipoDato.IMAGEN if rol is TipoDato.TABLA else rol)


def _canal_en(destino: BioImagenData, principal: BioImagenData, c: int) -> int:
    """Índice del canal `c` de `principal` dentro de otro puerto: por nombre; si no, por índice; si no, 0."""
    nombre = principal.canales[c]
    if nombre in destino.canales:
        return destino.canales.index(nombre)
    return c if c < destino.dims.C else 0


def _indices_tz(idx: tuple) -> Tuple[Any, Any]:
    """(t, z) de un índice de bloque, o None si el bloque abarca esa dimensión completa."""
    t = idx[0] if len(idx) >= 1 and isinstance(idx[0], (int, np.integer)) else None
    z = idx[1] if len(idx) >= 2 and isinstance(idx[1], (int, np.integer)) else None
    return t, z


def _primario_libre(res: Any, meta: MetadatosMetodo) -> np.ndarray:
    """Para métodos de SHAPE_LIBRE: el primer ndarray 2D que devuelve el método."""
    cand = res if isinstance(res, (tuple, list)) else [res]
    for r in cand:
        if isinstance(r, np.ndarray) and r.ndim == 2:
            return r
    raise TypeError(f"'{meta.nombre}' no devolvió un array 2D (devolvió {type(res).__name__}); "
                    f"falta un adaptador a TABLA para este método")


def _primario(res: Any, shape: tuple, meta: MetadatosMetodo, avisos: List[str],
              politica: PoliticaDominio = _POLITICA_BASE) -> np.ndarray:
    """
    Algunos métodos devuelven varias salidas (wavelet, sobel con ambos ejes...). El DAG sigue por
    la PRIMERA salida cuyo shape coincide con la entrada; el resto se descarta con un aviso WARN
    (no se pierde en silencio). Si ninguna coincide, es un error de contrato.
    """
    if isinstance(res, np.ndarray):
        if politica.ajustar_singletons and res.shape != shape and res.size == int(np.prod(shape)):
            res = res.reshape(shape)
        if res.shape != shape:
            raise ValueError(f"shape inválido: esperado {shape}, obtenido {res.shape}. Si el método tiene un "
                             f"parámetro que elige qué devolver (p. ej. `salida:` en gabor), indicalo bajo params:")
        return res
    if isinstance(res, (tuple, list)):
        for r in res:
            if isinstance(r, np.ndarray) and r.shape == shape:
                avisos.append(f"'{meta.nombre}' devolvió {len(res)} salidas: el pipeline continúa con la primera "
                              f"de shape {shape}; las demás se descartan")
                return r
    raise TypeError(f"salida {type(res).__name__} no convertible a un volumen de shape {shape}")
