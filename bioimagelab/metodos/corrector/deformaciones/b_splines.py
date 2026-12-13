"""
    Registro no rígido por deformación de forma libre (FFD) con B-SPLINES cúbicas: el campo de desplazamiento es una
    combinación de funciones B-spline centradas en una malla de puntos de control. Ver registro_comun.campo_bsplines.
"""
import numpy as np
from typing import Literal

from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.metodos.corrector.deformaciones.registro_comun import (RegistradorDeStack, aplicar_campo, campo_bsplines,
                                                                         normalizar)


@registrar_en("correccion", aplicacion_por_defecto="global")
class RegistroBSplines(RegistradorDeStack):
    """
        Registro no rígido por B-SPLINES (free-form deformation): el desplazamiento de cada punto sale de interpolar,
        con B-splines cúbicas, los desplazamientos de una malla regular de puntos de control, que se optimizan por
        descenso de gradiente de lo grueso a lo fino (la malla se duplica en cada nivel). Aplica el campo con la
        transformación `deformar`.

        La malla controla la suavidad: pocos puntos = deformaciones suaves y globales; muchos = detalle local (y más
        riesgo de sobreajustar). Es la parametrización estándar para tejido con deformación suave.

        ATENCIÓN: NO ES INOCUO. Puede deformar estructuras reales; verifique con el control de calidad (--qc).

        Ventajas:
            - Campo suave por construcción, - pocos parámetros (malla × malla × 2)
        Desventajas:
            - No resuelve discontinuidades (deslizamientos), - sensible a cambios de intensidad entre cuadros
    """
    nombre = "b_splines"

    def __init__(self, eje: Literal['t', 'z'] = 't',
                 referencia: Literal['primero', 'media', 'mediana', 'anterior'] = 'primero',
                 malla: int = 6, niveles: int = 3, iteraciones: int = 40, paso: float = 0.7, suavizado: float = 1.0,
                 interpolacion: Literal['linear', 'cubic'] = 'linear'):
        """
            Args:
                eje, referencia: Ver RegistradorDeStack.
                malla: Puntos de control por lado en el nivel más grueso (se duplica en cada nivel).
                niveles: Niveles de refinamiento de la malla.
                iteraciones: Iteraciones por nivel.
                paso: Desplazamiento máximo (px) de un punto de control por iteración al inicio de cada nivel.
                suavizado: σ (px) del suavizado previo de las imágenes para estimar.
                interpolacion: Interpolación al aplicar el campo.
        """
        super().__init__(eje, referencia)
        if malla < 2 or niveles < 1 or iteraciones < 1 or paso <= 0 or suavizado < 0:
            raise ValueError("malla >= 2, niveles >= 1, iteraciones >= 1, paso > 0 y suavizado >= 0")
        self.malla, self.niveles, self.iteraciones, self.paso = malla, niveles, iteraciones, paso
        self.suavizado, self.interpolacion = suavizado, interpolacion

    def estimar(self, ref: np.ndarray, mov: np.ndarray):
        return campo_bsplines(normalizar(ref, self.suavizado), normalizar(mov, self.suavizado), self.malla,
                              self.niveles, self.iteraciones, self.paso)

    def aplicar(self, mov: np.ndarray, parametros) -> np.ndarray:
        uy, ux = parametros
        return aplicar_campo(mov, uy, ux, self.interpolacion)
