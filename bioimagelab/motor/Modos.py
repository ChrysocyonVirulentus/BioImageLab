"""
Modos.py — Los tres modos de ejecución (CLI y futura web).

    ESTRICTO    : el pipeline debe compilar y validar sin errores. Si no, NO se ejecuta nada y el
                  log.txt dice qué contrato se rompió y en qué nodo.
    SUAVE       : se compila igual y se ejecuta todo lo que se pueda. Los nodos con errores (propios o
                  heredados de un ancestro) quedan como Err; las ramas independientes siguen. Se informa todo.
    TIEMPO_REAL : el usuario construye y ejecuta paso a paso (servicio/Sesion_Interactiva.py); la
                  estructura final no se conoce de antemano y el YAML se va escribiendo con cada paso.
"""
from enum import Enum


class ModoEjecucion(Enum):
    ESTRICTO    = "estricto"
    SUAVE       = "suave"
    TIEMPO_REAL = "tiempo_real"

    @classmethod
    def desde_texto(cls, texto: str) -> "ModoEjecucion":
        t = str(texto).strip().lower().replace("-", "_").replace(" ", "_")
        alias = {"soft": cls.SUAVE, "strict": cls.ESTRICTO, "real_time": cls.TIEMPO_REAL, "realtime": cls.TIEMPO_REAL}
        if t in alias:
            return alias[t]
        try:
            return cls(t)
        except ValueError:
            raise ValueError(f"modo '{texto}' inválido; opciones: estricto, suave, tiempo_real") from None
