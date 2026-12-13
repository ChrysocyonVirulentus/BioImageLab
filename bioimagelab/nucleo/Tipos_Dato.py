"""
Tipos_Dato.py — Los tipos de dato que viajan por las aristas del DAG.

ROL
    Define el vocabulario de contratos del pipeline. Cada puerto de entrada y cada
    salida de un nodo declara un `TipoDato`; el validador (motor/Validacion.py)
    comprueba que lo que entrega un nodo es compatible con lo que espera el siguiente.

    El pipeline NO es funcional puro: en algún punto pasa de np.ndarray (IMAGEN/MASCARA)
    a pd.DataFrame (TABLA). Esa frontera queda explícita acá y en motor/Aplicador.py.

SE CONECTA CON
    - nucleo/Registro_Metodos.py → infiere los puertos de cada método con estos tipos.
    - motor/*                    → valida y ejecuta usando BioImagenData y TipoDato.
    - entrada_salida/*           → los lectores producen BioImagenData; los escritores consumen TABLA/FIGURA.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


class TipoDato(Enum):
    """Tipos de dato de las aristas del DAG."""
    IMAGEN     = "imagen"      # BioImagenData, rol IMAGEN  (np.ndarray 5D [T,Z,C,Y,X])
    MASCARA    = "mascara"     # BioImagenData, rol MASCARA (0 = fondo, !=0 = objeto)
    TABLA      = "tabla"       # pd.DataFrame — el producto más importante: se persiste en csv/tsv
    MULTIESCALA = "multiescala"    # ResultadoMultiescala: aproximación + detalles por escala (wavelet, pirámides…)
    FIGURA     = "figura"      # matplotlib Figure — se guarda a 300 dpi en png/svg
    ARCHIVO    = "archivo"     # Path de un archivo escrito (sumidero)
    CUALQUIERA = "cualquiera"  # comodín para sumideros genéricos


def es_compatible(esperado: TipoDato, recibido: TipoDato) -> bool:
    """
    ¿Puede un valor de tipo `recibido` entrar a un puerto que espera `esperado`?

    Reglas (la única "jerarquía" del sistema):
        - CUALQUIERA acepta todo.
        - Igualdad exacta.
        - MASCARA es-un IMAGEN (una máscara se puede filtrar/dilatar como imagen),
          pero IMAGEN NO es-una MASCARA: un cuantificador exige que alguien haya segmentado.
    """
    if esperado is TipoDato.CUALQUIERA or esperado == recibido:
        return True
    return esperado is TipoDato.IMAGEN and recibido is TipoDato.MASCARA


@dataclass(frozen=True)
class Dimensiones:
    T: int  # Tiempo
    Z: int  # Z-stack
    C: int  # Canales
    Y: int  # Alto
    X: int  # Ancho

    @property
    def shape(self) -> Tuple[int, int, int, int, int]:
        return (self.T, self.Z, self.C, self.Y, self.X)

    def total_cortes(self) -> int:
        return self.T * self.Z * self.C


@dataclass(frozen=True)
class BioImagenData:
    """
    Estructura unificada para cualquier imagen (estándar, bioformato o histología).
    `datos` siempre es 5D con orden [T, Z, C, Y, X]  (convención heredada del proyecto).

    `rol` distingue una imagen de una máscara sin crear otra clase: es lo que lee el
    validador de contratos.
    """
    datos:         np.ndarray
    dims:          Dimensiones
    canales:       Tuple[str, ...]
    ruta_origen:   Optional[Path] = None
    metadata:      Dict[str, Any] = field(default_factory=dict)
    es_bioformato: bool = False
    rol:           TipoDato = TipoDato.IMAGEN

    def __post_init__(self):
        if self.datos.shape != self.dims.shape:
            raise ValueError(f"Shape {self.datos.shape} no coincide con dims {self.dims.shape}")
        if len(self.canales) != self.dims.C:
            raise ValueError(f"Canales {len(self.canales)} no coincide con C={self.dims.C}")

    @classmethod
    def desde_array(cls, datos: np.ndarray, canales: Tuple[str, ...] | None = None,
                    ruta_origen: Path | None = None, rol: TipoDato = TipoDato.IMAGEN,
                    **metadata) -> "BioImagenData":
        """Construye desde un array 5D [T,Z,C,Y,X] (útil en tests y lectores)."""
        T, Z, C, Y, X = datos.shape
        nombres = canales or tuple(f"C{i}" for i in range(C))
        return cls(datos, Dimensiones(T, Z, C, Y, X), nombres, ruta_origen, dict(metadata), False, rol)

    # ------------------------------------------------------------------
    def volumen(self, canal: int, nativo: bool = False) -> np.ndarray:
        """
        Canal [T,Z,Y,X]: lo que ven los métodos (agnósticos del 5D).
        Por defecto float64; con `nativo=True` conserva el dtype (la segmentación lo exige: uint8/uint16).
        """
        if not (0 <= canal < self.dims.C):
            raise ValueError(f"Canal {canal} fuera de rango [0, {self.dims.C - 1}]")
        v = self.datos[:, :, canal, :, :]
        return v if nativo else v.astype(np.float64)

    def con_canal(self, canal: int, resultado: np.ndarray, rol: TipoDato) -> "BioImagenData":
        """
        Devuelve una copia con `canal` reemplazado por `resultado` [T,Z,Y,X].

        Corrección deliberada: el dtype resultante es la promoción de (dtype original, dtype
        del resultado). Antes se hacía `nuevos[..., canal] = resultado` sobre una copia del
        dtype ORIGINAL, y un uint16 normalizado a [0,1] se truncaba silenciosamente a 0.
        """
        dtype = np.result_type(self.datos.dtype, resultado.dtype)
        nuevos = self.datos.astype(dtype, copy=True)
        nuevos[:, :, canal, :, :] = resultado
        return replace(self, datos=nuevos, rol=rol)

    def solo_canal(self, canal: int, resultado: np.ndarray, rol: TipoDato) -> "BioImagenData":
        """Salida de un solo canal (típico de una máscara): shape [T,Z,1,Y,X]."""
        T, Z, _, Y, X = self.datos.shape
        datos = resultado.reshape(T, Z, 1, Y, X)
        return BioImagenData(datos, Dimensiones(T, Z, 1, Y, X), (self.canales[canal],),
                             self.ruta_origen, dict(self.metadata), self.es_bioformato, rol)
