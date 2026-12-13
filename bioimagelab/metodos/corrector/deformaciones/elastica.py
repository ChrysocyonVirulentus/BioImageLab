"""
    Transformaciones no rígidas o no deformables.

    métodos : Optical flow, demons, b-splines

    corregir : deformaciones biológicas, tejido vivo, movimientos locales
    Usar con : imágenes in vivo
    NOTA : NO ES INOCUO

    Este módulo: registro ELÁSTICO. Mismo esquema de demonios que demons.py pero con regularización elástica:
    se suaviza el campo TOTAL en cada iteración, de modo que el tejido "recupera" su forma (la deformación no
    se acumula libremente como en la regularización fluida).
"""
import numpy as np
from typing import Literal

from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.metodos.corrector.deformaciones.registro_comun import (RegistradorDeStack, aplicar_campo, campo_demons,
                                                                         normalizar)


@registrar_en("correccion", aplicacion_por_defecto="global")
class RegistroElastico(RegistradorDeStack):
    """
        Registro no rígido ELÁSTICO: estima un campo de desplazamiento denso con la fuerza de los demonios y suaviza el
        campo total tras cada actualización (regularización elástica, con rigidez `sigma`). Aplica el campo con la
        transformación `deformar`.

        Frente a `demons` (fluido), el campo queda más suave y limitado: apto para deformaciones pequeñas y
        regulares (relajación del tejido, respiración), no para desplazamientos grandes y localizados.

        ATENCIÓN: NO ES INOCUO. Puede deformar estructuras reales; verifique con el control de calidad (--qc).
        Sugerencia: aplique antes `rigida` para quitar el movimiento global.

        Ventajas:
            - Campo suave y estable, - sin puntos de control
        Desventajas:
            - Limita deformaciones grandes, - sensible a cambios de intensidad entre cuadros
    """
    nombre = "elastica"

    def __init__(self, eje: Literal['t', 'z'] = 't',
                 referencia: Literal['primero', 'media', 'mediana', 'anterior'] = 'primero',
                 niveles: int = 3, iteraciones: int = 40, sigma: float = 3.0, suavizado: float = 1.0,
                 interpolacion: Literal['linear', 'cubic'] = 'linear'):
        """
            Args:
                eje, referencia: Ver RegistradorDeStack.
                niveles: Niveles de la pirámide multirresolución.
                iteraciones: Iteraciones por nivel.
                sigma: σ (px) del suavizado del campo total (rigidez elástica): mayor = más rígido.
                suavizado: σ (px) del suavizado previo de las imágenes para estimar.
                interpolacion: Interpolación al aplicar el campo.
        """
        super().__init__(eje, referencia)
        if niveles < 1 or iteraciones < 1 or sigma <= 0 or suavizado < 0:
            raise ValueError("niveles >= 1, iteraciones >= 1, sigma > 0 y suavizado >= 0")
        self.niveles, self.iteraciones, self.sigma, self.suavizado, self.interpolacion = niveles, iteraciones, sigma, suavizado, interpolacion

    def estimar(self, ref: np.ndarray, mov: np.ndarray):
        return campo_demons(normalizar(ref, self.suavizado), normalizar(mov, self.suavizado), self.niveles,
                            self.iteraciones, self.sigma, 'elastica')

    def aplicar(self, mov: np.ndarray, parametros) -> np.ndarray:
        uy, ux = parametros
        return aplicar_campo(mov, uy, ux, self.interpolacion)
