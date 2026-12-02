"""
Estrategias_Aplicacion.py — Cómo se recorre el volumen [T,Z,Y,X] al aplicar un método.

ROL
    Un método agnóstico sabe transformar un bloque (normalmente un corte 2D). La estrategia decide
    QUÉ bloques se le entregan: todo el volumen, cada plano Z, cada instante T, cada corte (t,z)...

    Antes eran 6 funciones `aplicar_*` casi idénticas (copiadas y pegadas con distinto índice) más
    6 dataclasses envoltorio. Ahora es UNA enumeración que sabe generar los índices de sus bloques y
    UN recorrido genérico en motor/Aplicador.py. Agregar una estrategia nueva = agregar un miembro.

SE CONECTA CON
    - motor/Aplicador.py → llama a `Aplicacion.bloques(shape)` para iterar.
    - especificacion/    → el campo `tipo_aplicacion:` del YAML se traduce con `Aplicacion.desde_texto`.

NOTA DE MIGRACIÓN
    `por_volumen_3d` y `por_timepoint` eran literalmente el mismo código (un bloque [Z,Y,X] por T):
    se conservan los dos nombres como sinónimos. `con_referencia` (el método recibía el volumen global
    como "referencia" y el corte como dato) quedó subsumida: ahora un método con varias entradas
    las recibe como PUERTOS explícitos del DAG (ver nucleo/Registro_Metodos.py).
"""
from __future__ import annotations

from enum import Enum
from typing import Iterator, Tuple


class Aplicacion(Enum):
    GLOBAL                    = "global"                     # un solo bloque: todo el volumen [T,Z,Y,X]
    POR_CORTE_Z               = "por_corte_z"                # un bloque [T,Y,X] por cada z
    POR_TIMEPOINT             = "por_timepoint"              # un bloque [Z,Y,X] por cada t
    POR_VOLUMEN_3D            = "por_volumen_3d"             # sinónimo de POR_TIMEPOINT
    POR_CORTE_ESPACIOTEMPORAL = "por_corte_espaciotemporal"  # un bloque [Y,X] por cada (t,z)

    @classmethod
    def desde_texto(cls, texto: str | None, por_defecto: "Aplicacion | None" = None) -> "Aplicacion":
        if texto is None:
            return por_defecto or cls.POR_CORTE_ESPACIOTEMPORAL
        t = str(texto).strip().lower()
        if t == "con_referencia":   # compatibilidad con YAML viejos (ver nota de migración)
            return cls.POR_CORTE_ESPACIOTEMPORAL
        try:
            return cls(t)
        except ValueError:
            raise ValueError(f"tipo_aplicacion '{texto}' inválido; opciones: {[a.value for a in cls]}") from None

    def bloques(self, shape: Tuple[int, int, int, int]) -> Iterator[tuple]:
        """Genera los índices (para numpy) de cada bloque de un volumen [T,Z,Y,X]."""
        T, Z, _, _ = shape
        if self is Aplicacion.GLOBAL:
            yield (slice(None),)
        elif self is Aplicacion.POR_CORTE_Z:
            for z in range(Z):
                yield (slice(None), z)
        elif self in (Aplicacion.POR_TIMEPOINT, Aplicacion.POR_VOLUMEN_3D):
            for t in range(T):
                yield (t,)
        else:
            for t in range(T):
                for z in range(Z):
                    yield (t, z)
