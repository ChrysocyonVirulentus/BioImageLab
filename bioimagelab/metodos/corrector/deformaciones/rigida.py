"""
    Transformaciones rígidas y rotación

    x′=Rx+t

    corregir : movimiento stage, drift mecánico, pequeñas rotaciones
    Usar con : Z-stack y timelapse
"""
import numpy as np
from typing import Literal

from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.metodos.corrector.deformaciones.registro_comun import (RegistradorDeStack, estimar_rotacion,
                                                                         estimar_traslacion, matriz_rigida, normalizar)
from bioimagelab.metodos.transformador.geometricos.Transformadores_Geometricos import TransformacionAfin


@registrar_en("correccion", aplicacion_por_defecto="global")
class RegistroRigido(RegistradorDeStack):
    """
        Registro RÍGIDO: alinea cada cuadro con la referencia corrigiendo solo un desplazamiento (y opcionalmente una
        rotación), sin deformar la imagen: x′ = R·x + t.

        Estima la traslación por correlación de fase (subpíxel) y, si se pide, la rotación comparando los espectros de
        Fourier en coordenadas polares. Aplica el resultado con la transformación afín del proyecto (una sola
        interpolación).

        Ventajas:
            - Rápido, robusto y no altera la forma de los objetos
        Desventajas:
            - No corrige deformaciones del tejido ni cambios de escala (use afin o los no rígidos)

        Usos típicos:
            - Deriva de platina en time-lapse, desplazamiento entre planos de un z-stack, pequeñas rotaciones
    """
    nombre = "rigida"

    def __init__(self, eje: Literal['t', 'z'] = 't',
                 referencia: Literal['primero', 'media', 'mediana', 'anterior'] = 'primero',
                 rotacion: bool = False, rotacion_maxima: float = 10.0, upsample: int = 20, suavizado: float = 1.0):
        """
            Args:
                eje, referencia: Ver RegistradorDeStack.
                rotacion: Si True también se estima y corrige una rotación (grados).
                rotacion_maxima: Si la rotación estimada supera esto (grados) el paso falla con un error (no se corrige en silencio
                    una estimación dudosa); súbalo si la rotación es real.
                upsample: Precisión subpíxel de la traslación (1/upsample px).
                suavizado: σ (px) del suavizado previo de las imágenes para estimar (reduce el ruido).
        """
        super().__init__(eje, referencia)
        if upsample < 1 or suavizado < 0 or rotacion_maxima <= 0:
            raise ValueError("upsample >= 1, suavizado >= 0 y rotacion_maxima > 0")
        self.rotacion, self.rotacion_maxima, self.upsample, self.suavizado = rotacion, rotacion_maxima, upsample, suavizado

    def estimar(self, ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
        import cv2
        r, m = normalizar(ref, self.suavizado), normalizar(mov, self.suavizado)
        giro_img = lambda a: cv2.warpAffine(m, matriz_rigida(ref.shape, a, 0.0, 0.0), (m.shape[1], m.shape[0]),
                                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        angulo = 0.0
        if self.rotacion:
            for _ in range(3):                                   # refinamiento: la resolución angular de una vuelta es gruesa
                residuo = estimar_rotacion(r, giro_img(angulo))
                angulo += residuo
                if abs(residuo) < 0.1:
                    break
            if abs(angulo) > self.rotacion_maxima:
                raise ValueError(f"la rotación estimada ({angulo:+.1f}°) excede rotacion_maxima={self.rotacion_maxima}°: si es real, "
                                 f"suba rotacion_maxima; si no, la estimación no es fiable para estos cuadros (pruebe rotacion: false)")
        dy, dx = estimar_traslacion(r, giro_img(angulo), self.upsample)
        return matriz_rigida(ref.shape, angulo, dy, dx)

    def aplicar(self, mov: np.ndarray, parametros: np.ndarray) -> np.ndarray:
        return TransformacionAfin(parametros, mapa_inverso=False)(mov)
