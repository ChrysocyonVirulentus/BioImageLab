"""
Either_Result.py — La caja Either (Ok / Err) con bitácora (Writer).

ROL
    Es la única forma en que el pipeline comunica éxito o fallo. Ninguna
    función de `metodos/` ni del `motor/` lanza excepciones hacia afuera: toda
    excepción se captura en la frontera y se convierte en un `Err(ErrorPipeline)`.

    En términos de Haskell:  Resultado a  ≈  WriterT [LogEvento] (Either ErrorPipeline) a

SE CONECTA CON
    - motor/Aplicador.py    → cada nodo ejecutado devuelve un Resultado.
    - motor/Ejecutor.py     → encadena (bind) y combina (combinar) los Resultados de los nodos.
    - servicio/Bitacora.py  → lee los Err y los logs de cada caja y escribe log.txt.

QUÉ CAMBIÓ RESPECTO A monadas/Either_Result.py (versión anterior)
    1. La clase base se llamaba `Either` pero Ok/Err heredaban de `Resultado`
       (NameError al importar). Ahora `Resultado` es un alias explícito de `Either`.
    2. `Ok.map` devolvía `Err(e)` con la excepción cruda; ahora siempre un `ErrorPipeline`.
    3. `ErrorPipeline` agrega `nodo` y `contrato` para que el log diga QUÉ contrato se rompió.
    4. Nuevos combinadores: `combinar` (merge), `secuenciar` y `particionar` (batch, la "mónada List").
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Generic, Iterable, List, Tuple, TypeVar

T = TypeVar("T")   # dato "bueno"
U = TypeVar("U")   # dato luego de una transformación
E = TypeVar("E")   # tipo de error
F = TypeVar("F")   # nuevo tipo de error si se transforma el anterior


# =====================================================================
# ERROR UNIVERSAL
# =====================================================================
@dataclass(frozen=True)
class ErrorPipeline:
    """
    Error universal del pipeline: todas las capas se convierten a este.

    Campos
        etapa    : dónde ocurrió ("compilacion", "ejecucion", "merge", "lectura"...).
        mensaje  : qué falló, en lenguaje humano.
        metodo   : método del registro involucrado (si aplica).
        nodo     : id del nodo del DAG (si aplica).
        contrato : qué contrato se rompió (ej. "puerto 'img_segmentada' espera MASCARA, recibió IMAGEN").
        ruta     : archivo de entrada involucrado (si aplica).
        causa    : excepción original (para depurar; no se serializa al log).
    """
    etapa:    str
    mensaje:  str
    metodo:   str = ""
    nodo:     str = ""
    contrato: str = ""
    ruta:     Path | None = None
    causa:    Exception | None = None

    def con_contexto(self, nueva_etapa: str) -> "ErrorPipeline":
        """Antepone una etapa: 'ejecucion -> lectura'. Conserva el rastro de dónde viene."""
        return replace(self, etapa=f"{nueva_etapa} -> {self.etapa}")

    def con_nodo(self, nodo: str, metodo: str = "") -> "ErrorPipeline":
        return replace(self, nodo=nodo, metodo=metodo or self.metodo)


# =====================================================================
# BITÁCORA
# =====================================================================
class NivelLog(Enum):
    INFO  = "info"
    WARN  = "warn"
    ERROR = "error"


@dataclass(frozen=True)
class LogEvento:
    etapa:     str
    mensaje:   str
    nivel:     NivelLog = NivelLog.INFO
    metadata:  Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return {"etapa": self.etapa, "mensaje": self.mensaje,
                "nivel": self.nivel.value, "metadata": self.metadata}


# =====================================================================
# LA CAJA
# =====================================================================
class Either(Generic[T, E]):
    """Caja con un éxito de tipo T o un error de tipo E, más una bitácora que viaja con ella."""

    def es_ok(self) -> bool:  raise NotImplementedError
    def es_err(self) -> bool: raise NotImplementedError
    def map(self, f: Callable[[T], U]) -> "Either[U, E]": raise NotImplementedError
    def bind(self, f: Callable[[T], "Either[U, E]"]) -> "Either[U, E]": raise NotImplementedError
    def map_err(self, f: Callable[[E], F]) -> "Either[T, F]": raise NotImplementedError
    def unwrap(self) -> T: raise NotImplementedError
    def unwrap_or(self, default: T) -> T: raise NotImplementedError
    def unwrap_or_else(self, f: Callable[[E], T]) -> T: raise NotImplementedError

    @property
    def bitacora(self) -> Tuple[LogEvento, ...]:
        return self._log  # type: ignore[attr-defined]

    def pipe(self, *funciones: Callable[[Any], Any]) -> "Either[Any, E]":
        """Aplica una secuencia de funciones puras, cortocircuitando en el primer Err."""
        r: Either[Any, E] = self
        for f in funciones:
            if r.es_err():
                return r
            r = r.map(f)
        return r

    def log(self, evento: LogEvento) -> "Either[T, E]":
        if isinstance(self, Ok):
            return Ok(self._value, self._log + (evento,))
        return Err(self._error, self._log + (evento,))  # type: ignore[attr-defined]

    def tap(self, f: Callable[[T], None]) -> "Either[T, E]":
        """Efecto secundario sin alterar el flujo (debug, métricas)."""
        if self.es_ok():
            f(self.unwrap())
        return self


# Alias histórico: el resto del código del proyecto habla de `Resultado`.
Resultado = Either


@dataclass(frozen=True)
class Ok(Either[T, E]):
    _value: T
    _log:   tuple = ()

    @property
    def value(self) -> T:
        return self._value

    def es_ok(self) -> bool:  return True
    def es_err(self) -> bool: return False

    def map(self, f):
        try:
            return Ok(f(self._value), self._log)
        except Exception as e:  # frontera: toda excepción pasa a Err
            return Err(ErrorPipeline(etapa="map", mensaje=str(e), causa=e), self._log)

    def bind(self, f):
        r = f(self._value)
        if isinstance(r, Ok):
            return Ok(r._value, self._log + r._log)
        return Err(r._error, self._log + r._log)

    def map_err(self, f):         return Ok(self._value, self._log)
    def unwrap(self):             return self._value
    def unwrap_or(self, default): return self._value
    def unwrap_or_else(self, f):  return self._value

    def agregar_log(self, mensaje: str, etapa: str = "", nivel: NivelLog = NivelLog.INFO) -> "Ok":
        return Ok(self._value, self._log + (LogEvento(etapa=etapa, mensaje=mensaje, nivel=nivel),))


@dataclass(frozen=True)
class Err(Either[T, E]):
    _error: E
    _log:   tuple = ()

    @property
    def error(self) -> E:
        return self._error

    def es_ok(self) -> bool:  return False
    def es_err(self) -> bool: return True

    def map(self, f):  return Err(self._error, self._log)
    def bind(self, f): return Err(self._error, self._log)

    def map_err(self, f):
        try:
            return Err(f(self._error), self._log)
        except Exception as e:
            return Err(ErrorPipeline(etapa="map_err", mensaje=str(e), causa=e), self._log)

    def unwrap(self):
        if isinstance(self._error, Exception):
            raise self._error
        raise ValueError(f"No se puede abrir un Err: {self._error}")

    def unwrap_or(self, default):   return default
    def unwrap_or_else(self, f):    return f(self._error)

    def agregar_log(self, mensaje: str, etapa: str = "", nivel: NivelLog = NivelLog.ERROR) -> "Err":
        return Err(self._error, self._log + (LogEvento(etapa=etapa, mensaje=mensaje, nivel=nivel),))


# =====================================================================
# COMBINADORES
# =====================================================================
def intentar(f: Callable[..., T], *, etapa: str, metodo: str = "", nodo: str = "",
             ruta: Path | None = None) -> Callable[..., Either[T, ErrorPipeline]]:
    """
    Envuelve `f` para que nunca lance: devuelve Ok(valor) o Err(ErrorPipeline).
    Es LA frontera entre el mundo con excepciones (numpy, scipy...) y el mundo Either.
    """
    def _envuelta(*a, **k) -> Either[T, ErrorPipeline]:
        try:
            return Ok(f(*a, **k))
        except Exception as e:
            return Err(ErrorPipeline(etapa=etapa, mensaje=f"{type(e).__name__}: {e}",
                                     metodo=metodo, nodo=nodo, ruta=ruta, causa=e))
    return _envuelta


def combinar(entradas: Dict[str, Either], f: Callable[..., T], *, nodo: str = "",
             etapa: str = "merge") -> Either[T, ErrorPipeline]:
    """
    Combina varias cajas en una (la operación MERGE del DAG).

    Si todas son Ok → Ok(f(**valores)) con las bitácoras concatenadas.
    Si alguna es Err → Err que lista TODAS las dependencias fallidas (no solo la primera),
    porque en modo suave el usuario necesita ver todo lo que se rompió aguas arriba.
    """
    logs: tuple = ()
    for c in entradas.values():
        logs += c._log  # type: ignore[attr-defined]
    fallidas = {k: c for k, c in entradas.items() if c.es_err()}
    if fallidas:
        detalle = "; ".join(f"'{k}': {c.error.mensaje}" for k, c in fallidas.items())  # type: ignore[attr-defined]
        return Err(ErrorPipeline(etapa=etapa, nodo=nodo,
                                 mensaje=f"dependencias fallidas -> {detalle}",
                                 contrato="todas las entradas del nodo deben ser Ok"), logs)
    try:
        r = f(**{k: c.unwrap() for k, c in entradas.items()})
    except Exception as e:
        return Err(ErrorPipeline(etapa=etapa, nodo=nodo, mensaje=f"{type(e).__name__}: {e}", causa=e), logs)
    if isinstance(r, Either):     # `f` ya devolvió una caja (bind): se aplana y se suman las bitácoras
        return Ok(r._value, logs + r._log) if isinstance(r, Ok) else Err(r._error, logs + r._log)
    return Ok(r, logs)


def secuenciar(cajas: Iterable[Either]) -> Either[List[Any], Any]:
    """[Either a] → Either [a]. Falla en la primera Err (semántica estricta)."""
    out: List[Any] = []
    logs: tuple = ()
    for c in cajas:
        logs += c._log  # type: ignore[attr-defined]
        if c.es_err():
            return Err(c.error, logs)  # type: ignore[attr-defined]
        out.append(c.unwrap())
    return Ok(out, logs)


def particionar(cajas: Iterable[Either]) -> Tuple[List[Any], List[Any]]:
    """[Either a] → ([a], [error]). Semántica de BATCH: una imagen que falla no frena a las demás."""
    oks, errs = [], []
    for c in cajas:
        (oks if c.es_ok() else errs).append(c.unwrap() if c.es_ok() else c.error)  # type: ignore[attr-defined]
    return oks, errs


def result_do(func: Callable[..., Generator[Either, Any, Either]]) -> Callable[..., Either]:
    """Simula la do-notation de Haskell con generadores (cortocircuita en el primer Err)."""
    def wrapper(*args, **kwargs) -> Either:
        gen = func(*args, **kwargs)
        try:
            actual = next(gen)
            while True:
                if actual.es_err():
                    return actual
                actual = gen.send(actual.unwrap())
        except StopIteration as e:
            return e.value
    return wrapper
