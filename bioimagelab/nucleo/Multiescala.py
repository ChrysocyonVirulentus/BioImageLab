"""
Multiescala.py — La clase que HOMOLOGA todas las descomposiciones multiescala.

ROL
    Wavelets, pirámide laplaciana, espacio-escala gaussiano (diferencias de gaussianas)... producen una misma
    cosa: una APROXIMACIÓN gruesa más DETALLES por escala. Cada biblioteca los devuelve a su manera (listas de
    tuplas, listas de niveles de distinto tamaño...). `ResultadoMultiescala` los unifica para que los pasos que
    vienen después (filtros, realzadores, transformaciones, cuantificadores) no necesiten saber de qué familia
    vienen, y para poder RECONSTRUIR la imagen y devolverla al pipeline.

        imagen ──[descomposición]──▶ ResultadoMultiescala ──[filtrar / realzar / fusionar / medir…]──▶ ResultadoMultiescala
                                                                                                      │
                                                                                 [reconstruir] ◀──────┘──▶ tabla de estadísticos
                                                                                       │
                                                                                     imagen (vuelve al pipeline)

    CONVENCIONES (todas las familias las respetan):
        - Los arrays tienen forma [T, Z, C, h, w]: los tres primeros ejes son los de la imagen (instante, plano,
          canal descompuesto); h, w cambian con la escala (en las familias sin decimación son los de la imagen).
        - `detalles[0]` es la escala MÁS FINA (escala 1 = altas frecuencias) y `detalles[-1]` la más gruesa. Las
          bibliotecas suelen devolverlas al revés; la homologación se hace al descomponer y al reconstruir.
        - Cada escala es una TUPLA de bandas. Wavelet: ("H", "V", "D"); pirámide laplaciana / espacio-escala: ("L",).
        - `metadatos` guarda lo necesario para reconstruir (familia, parámetros, tamaño original, nombres de canal…).

SE CONECTA CON
    - metodos/multiescala/      → descomposiciones (producen) y `reconstruir` (consume).
    - metodos/{filtrador,realzador,transformador,cuantificador}/multiescala/ → operan sobre este objeto.
    - nucleo/Tipos_Dato.py (TipoDato.MULTIESCALA) y motor/Aplicador.py (ejecuta los nodos que lo usan).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from bioimagelab.nucleo.Tipos_Dato import BioImagenData, Dimensiones, TipoDato

Bandas = Tuple[np.ndarray, ...]


# =====================================================================
# Una descomposición de UN corte 2D (lo que devuelven los motores de cada familia)
# =====================================================================
@dataclass(frozen=True)
class Descomposicion2D:
    """Aproximación (2D) y detalles por escala (de la fina a la gruesa; cada escala = tupla de bandas 2D)."""
    aproximacion: np.ndarray
    detalles:     Tuple[Tuple[np.ndarray, ...], ...]


# Reconstructores por familia: (aproximación 2D, detalles 2D fina→gruesa, metadatos) → imagen 2D
Reconstructor2D = Callable[[np.ndarray, Sequence[Sequence[np.ndarray]], Mapping[str, Any]], np.ndarray]
_FAMILIAS: Dict[str, Reconstructor2D] = {}


def registrar_familia(nombre: str) -> Callable[[Reconstructor2D], Reconstructor2D]:
    """Decorador: registra cómo se reconstruye un corte 2D de la familia `nombre` (lo usa `ResultadoMultiescala.reconstruir`)."""
    def _dec(fn: Reconstructor2D) -> Reconstructor2D:
        _FAMILIAS[nombre] = fn
        return fn
    return _dec


def familias_registradas() -> List[str]:
    return sorted(_FAMILIAS)


# =====================================================================
# EL RESULTADO
# =====================================================================
@dataclass(frozen=True)
class ResultadoMultiescala:
    """
    Descomposición multiescala homologada de un volumen (ver el docstring del módulo para las convenciones).

        aproximacion : [T,Z,C,ay,ax]  componente de baja frecuencia (residuo más grueso)
        detalles     : por escala (0 = la más fina), una tupla de bandas [T,Z,C,hy,hx]
        escalas      : cantidad de escalas de detalle (= len(detalles))
        metodo       : nombre del método que la produjo ("wavelet", "piramide_laplaciana", "espacio_escala")
        metadatos    : familia, parámetros, `forma_original` (Y, X), `bandas`, `canales`, `historial` de operaciones…
    """
    aproximacion: np.ndarray
    detalles:     Tuple[Bandas, ...]
    escalas:      int
    metodo:       str
    metadatos:    Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.aproximacion.ndim != 5:
            raise ValueError(f"la aproximación debe ser [T,Z,C,h,w], tiene {self.aproximacion.ndim} dimensiones")
        if self.escalas != len(self.detalles):
            raise ValueError(f"escalas={self.escalas} no coincide con {len(self.detalles)} niveles de detalle")
        lead = self.aproximacion.shape[:3]
        n_bandas = {len(e) for e in self.detalles}
        if len(n_bandas) > 1:
            raise ValueError(f"todas las escalas deben tener el mismo número de bandas, hay {sorted(n_bandas)}")
        for i, escala in enumerate(self.detalles, start=1):
            for b in escala:
                if b.ndim != 5 or b.shape[:3] != lead:
                    raise ValueError(f"banda de la escala {i} con forma {b.shape}: esperaba [T,Z,C,h,w] con T,Z,C={lead}")

    # ---- consulta ---------------------------------------------------------------
    @property
    def forma(self) -> Tuple[int, int, int]:
        """(T, Z, C) de la imagen descompuesta."""
        return tuple(self.aproximacion.shape[:3])  # type: ignore[return-value]

    @property
    def nombres_bandas(self) -> Tuple[str, ...]:
        n = len(self.detalles[0]) if self.detalles else 0
        return tuple(self.metadatos.get("bandas") or [f"B{i}" for i in range(n)])

    @property
    def familia(self) -> str:
        return str(self.metadatos.get("familia", self.metodo))

    def iterar(self) -> Iterator[Tuple[int, str, np.ndarray]]:
        """Recorre todos los coeficientes de detalle como (escala 1..N con 1 = fina, banda, array)."""
        for i, escala in enumerate(self.detalles, start=1):
            for nombre, banda in zip(self.nombres_bandas, escala):
                yield i, nombre, banda

    def banda_de_ruido(self) -> np.ndarray:
        """La banda que mejor estima el ruido: la última (diagonal en wavelets) de la escala más fina."""
        return self.detalles[0][-1]

    def validar_escalas(self, escalas: Optional[Sequence[int]]) -> List[int]:
        """Traduce `escalas` (1 = fina … N = gruesa; None = todas) a una lista validada."""
        if escalas is None:
            return list(range(1, self.escalas + 1))
        malas = [e for e in escalas if not (1 <= int(e) <= self.escalas)]
        if malas:
            raise ValueError(f"escalas {malas} fuera de rango: esta descomposición tiene {self.escalas} escala(s) de detalle "
                             f"(1 = la más fina, {self.escalas} = la más gruesa)")
        return sorted({int(e) for e in escalas})

    def validar_bandas(self, bandas: Optional[Sequence[str]]) -> List[str]:
        if bandas is None:
            return list(self.nombres_bandas)
        malas = [b for b in bandas if b not in self.nombres_bandas]
        if malas:
            raise ValueError(f"bandas {malas} inexistentes: esta descomposición tiene {list(self.nombres_bandas)}")
        return list(bandas)

    # ---- transformaciones (devuelven copias; nada se muta) ------------------------------
    def mapear_detalles(self, f: Callable[[np.ndarray, int, str], np.ndarray], operacion: Optional[Mapping[str, Any]] = None
                        ) -> "ResultadoMultiescala":
        """Aplica `f(banda, escala, nombre_banda)` a cada banda de detalle y devuelve la descomposición resultante."""
        nuevos = tuple(tuple(f(b, i, nombre) for nombre, b in zip(self.nombres_bandas, escala))
                       for i, escala in enumerate(self.detalles, start=1))
        return self.reemplazar(detalles=nuevos, operacion=operacion)

    def reemplazar(self, aproximacion: Optional[np.ndarray] = None, detalles: Optional[Sequence[Bandas]] = None,
                   operacion: Optional[Mapping[str, Any]] = None, **meta: Any) -> "ResultadoMultiescala":
        """Copia con la aproximación/detalles cambiados. `operacion` se agrega al `historial` (trazabilidad)."""
        md = dict(self.metadatos)
        md.update(meta)
        if operacion:
            md["historial"] = [*md.get("historial", []), dict(operacion)]
        return ResultadoMultiescala(self.aproximacion if aproximacion is None else aproximacion,
                                    self.detalles if detalles is None else tuple(tuple(e) for e in detalles),
                                    self.escalas if detalles is None else len(detalles), self.metodo, md)

    # ---- construcción -------------------------------------------------------------------
    @classmethod
    def desde_cortes(cls, cortes: Mapping[Tuple[int, int], Descomposicion2D], T: int, Z: int, metodo: str,
                     metadatos: Mapping[str, Any]) -> "ResultadoMultiescala":
        """Apila las descomposiciones 2D de cada (t, z) en arrays [T,Z,1,h,w] (el eje de canal tiene tamaño 1)."""
        primero = cortes[(0, 0)]
        n_escalas, n_bandas = len(primero.detalles), len(primero.detalles[0]) if primero.detalles else 0

        def apilar(get) -> np.ndarray:
            filas = [np.stack([get(cortes[(t, z)]) for z in range(Z)], axis=0) for t in range(T)]
            return np.stack(filas, axis=0)[:, :, np.newaxis]

        aprox = apilar(lambda d: d.aproximacion)
        detalles = tuple(tuple(apilar(lambda d, e=e, b=b: d.detalles[e][b]) for b in range(n_bandas)) for e in range(n_escalas))
        return cls(aprox, detalles, n_escalas, metodo, dict(metadatos))

    @classmethod
    def apilar_canales(cls, partes: Sequence["ResultadoMultiescala"], origen: BioImagenData, canales: Sequence[int]
                       ) -> "ResultadoMultiescala":
        """Une descomposiciones de varios canales (cada una con C=1) en una con C=len(partes) y guarda el contexto
        (nombres de canal, ruta, metadatos de la imagen) que necesita `reconstruir`."""
        p0 = partes[0]
        aprox = np.concatenate([p.aproximacion for p in partes], axis=2)
        detalles = tuple(tuple(np.concatenate([p.detalles[e][b] for p in partes], axis=2) for b in range(len(p0.detalles[e])))
                         for e in range(p0.escalas))
        md = dict(p0.metadatos)
        md.update({"canales": tuple(origen.canales[c] for c in canales), "ruta_origen": origen.ruta_origen,
                   "es_bioformato": origen.es_bioformato, "metadata_imagen": dict(origen.metadata)})
        return cls(aprox, detalles, p0.escalas, p0.metodo, md)

    # ---- reconstrucción -----------------------------------------------------------------
    def reconstruir(self) -> BioImagenData:
        """
        Reconstruye la imagen [T,Z,C,Y,X] (float64) con el reconstructor de la familia. Sin operaciones intermedias
        la reconstrucción es (casi) exacta; después de filtrar/realzar/comprimir es la imagen modificada.
        El resultado conserva los canales descompuestos (con sus nombres) y el contexto de la imagen original.
        """
        if self.familia not in _FAMILIAS:
            raise KeyError(f"la familia multiescala '{self.familia}' no tiene reconstructor registrado "
                           f"(registradas: {familias_registradas()}); importe bioimagelab.metodos.multiescala")
        reconstruir_2d = _FAMILIAS[self.familia]
        T, Z, C = self.forma
        alto, ancho = self.metadatos["forma_original"]
        salida = np.zeros((T, Z, C, alto, ancho), dtype=np.float64)
        for t, z, c in np.ndindex(T, Z, C):
            detalles = [tuple(b[t, z, c] for b in escala) for escala in self.detalles]
            img = reconstruir_2d(self.aproximacion[t, z, c], detalles, self.metadatos)
            salida[t, z, c] = img[:alto, :ancho]                      # los wavelets pueden agregar 1 fila/columna
        canales = tuple(self.metadatos.get("canales") or [f"C{i}" for i in range(C)])
        return BioImagenData(salida, Dimensiones(T, Z, C, alto, ancho), canales, self.metadatos.get("ruta_origen"),
                             dict(self.metadatos.get("metadata_imagen", {})), bool(self.metadatos.get("es_bioformato", False)),
                             TipoDato.IMAGEN)

    def describir(self) -> str:
        t, z, c = self.forma
        return (f"{self.metodo}: {self.escalas} escala(s) × {len(self.nombres_bandas)} banda(s) {list(self.nombres_bandas)} "
                f"sobre T={t} Z={z} C={c}; aproximación {self.aproximacion.shape[-2:]}")
