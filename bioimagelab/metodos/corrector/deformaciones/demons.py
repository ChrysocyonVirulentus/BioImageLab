"""
    Registro no rígido por DEMONIOS (Thirion): cada punto es empujado a lo largo del gradiente de la imagen según la
    diferencia de intensidad con la referencia. Regularización "fluida" (se suaviza la actualización).
    Ver registro_comun.campo_demons.
"""
import numpy as np
from typing import Literal

from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.metodos.corrector.deformaciones.registro_comun import (RegistradorDeStack, aplicar_campo, campo_demons,
                                                                         normalizar)


@registrar_en("correccion", aplicacion_por_defecto="global")
class RegistroDemons(RegistradorDeStack):
    """
        Registro no rígido por el algoritmo de los DEMONIOS de Thirion, multirresolución, con regularización fluida.

        Estima un campo de desplazamiento por píxel que lleva el cuadro a la referencia y lo aplica con la
        transformación `deformar` del proyecto. Es adecuado para deformaciones locales y de magnitud moderada,
        entre imágenes del MISMO tipo de contraste (la fuerza se basa en la diferencia de intensidades).

        ATENCIÓN: NO ES INOCUO. Un registro no rígido puede deformar estructuras reales (hacer que dos cuadros se
        parezcan más no significa que sea correcto). Verifique con el control de calidad visual (--qc) y use
        primero `rigida` o `afin`; reserve este método para movimientos locales (tejido vivo).

        Ventajas:
            - Corrige deformaciones locales, - sin puntos de control
        Desventajas:
            - Sensible a cambios de intensidad entre cuadros (fotoblanqueo), - más lento que los rígidos
    """
    nombre = "demons"

    def __init__(self, eje: Literal['t', 'z'] = 't',
                 referencia: Literal['primero', 'media', 'mediana', 'anterior'] = 'primero',
                 niveles: int = 3, iteraciones: int = 40, sigma: float = 2.0, suavizado: float = 1.0,
                 interpolacion: Literal['linear', 'cubic'] = 'linear'):
        """
            Args:
                eje, referencia: Ver RegistradorDeStack.
                niveles: Niveles de la pirámide multirresolución (más niveles capturan desplazamientos mayores).
                iteraciones: Iteraciones por nivel.
                sigma: σ (px) del suavizado de la actualización (regularización fluida): mayor = deformación más suave.
                suavizado: σ (px) del suavizado previo de las imágenes para estimar.
                interpolacion: Interpolación al aplicar el campo.
        """
        super().__init__(eje, referencia)
        if niveles < 1 or iteraciones < 1 or sigma <= 0 or suavizado < 0:
            raise ValueError("niveles >= 1, iteraciones >= 1, sigma > 0 y suavizado >= 0")
        self.niveles, self.iteraciones, self.sigma, self.suavizado, self.interpolacion = niveles, iteraciones, sigma, suavizado, interpolacion

    def estimar(self, ref: np.ndarray, mov: np.ndarray):
        return campo_demons(normalizar(ref, self.suavizado), normalizar(mov, self.suavizado), self.niveles,
                            self.iteraciones, self.sigma, 'fluida')

    def aplicar(self, mov: np.ndarray, parametros) -> np.ndarray:
        uy, ux = parametros
        return aplicar_campo(mov, uy, ux, self.interpolacion)
