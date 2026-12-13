"""
    Transformaciones afines como escala y shear (+ rígido)

    x′=Ax+t

    corregir : cambios de zoom, distorsiones lineales, diferencias entre canales.
    Usar con : multicanal, montajes, distorsiones suaves
"""
import cv2
import numpy as np
from typing import Literal

from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.metodos.corrector.deformaciones.registro_comun import RegistradorDeStack, normalizar
from bioimagelab.metodos.transformador.geometricos.Transformadores_Geometricos import TransformacionAfin

_MOVIMIENTO = {'traslacion': cv2.MOTION_TRANSLATION, 'euclidiana': cv2.MOTION_EUCLIDEAN, 'afin': cv2.MOTION_AFFINE}


@registrar_en("correccion", aplicacion_por_defecto="global")
class RegistroAfin(RegistradorDeStack):
    """
        Registro AFÍN: estima una transformación x′ = A·x + t (rotación, escala, cizalla y traslación, 6 parámetros)
        maximizando el coeficiente de correlación mejorado (ECC) entre el cuadro y la referencia, y la aplica con la
        transformación afín del proyecto.

        `movimiento` restringe la familia: 'traslacion' (2 parámetros), 'euclidiana' (rígida: rotación + traslación),
        'afin' (completa). Elegir la más restringida que alcance es más estable.

        Ventajas:
            - Corrige cambios de zoom y distorsiones lineales, - tolera diferencias de contraste (ECC)
        Desventajas:
            - Iterativo: puede no converger si el desplazamiento inicial es grande (se informa como error del paso)
            - No corrige deformaciones locales (use demons, elastica o b_splines)

        Usos típicos:
            - Montajes, imágenes con zoom o cizalla progresiva, drift con escala
    """
    nombre = "afin"

    def __init__(self, eje: Literal['t', 'z'] = 't',
                 referencia: Literal['primero', 'media', 'mediana', 'anterior'] = 'primero',
                 movimiento: Literal['traslacion', 'euclidiana', 'afin'] = 'afin', iteraciones: int = 200,
                 tolerancia: float = 1e-6, suavizado: float = 1.0):
        """
            Args:
                eje, referencia: Ver RegistradorDeStack.
                movimiento: Familia de transformaciones a estimar ('traslacion', 'euclidiana' o 'afin').
                iteraciones: Máximo de iteraciones de ECC.
                tolerancia: Cambio mínimo del coeficiente de correlación para dar por convergido.
                suavizado: σ (px) del suavizado previo de las imágenes para estimar.
        """
        super().__init__(eje, referencia)
        if movimiento not in _MOVIMIENTO or iteraciones < 1 or tolerancia <= 0 or suavizado < 0:
            raise ValueError("movimiento: 'traslacion'|'euclidiana'|'afin'; iteraciones >= 1; tolerancia > 0; suavizado >= 0")
        self.movimiento, self.iteraciones, self.tolerancia, self.suavizado = movimiento, iteraciones, tolerancia, suavizado

    def estimar(self, ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
        r = normalizar(ref, self.suavizado).astype(np.float32)
        m = normalizar(mov, self.suavizado).astype(np.float32)
        warp = np.eye(2, 3, dtype=np.float32)
        criterio = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, self.iteraciones, self.tolerancia)
        try:
            _, warp = cv2.findTransformECC(r, m, warp, _MOVIMIENTO[self.movimiento], criterio, None, 1)
        except cv2.error as e:
            raise ValueError(f"ECC no convergió ({self.movimiento}, {self.iteraciones} iteraciones): pruebe 'euclidiana' o "
                             f"'traslacion', más suavizado o más iteraciones. Detalle: {str(e)[:80]}") from e
        return warp.astype(np.float64)

    def aplicar(self, mov: np.ndarray, parametros: np.ndarray) -> np.ndarray:
        return TransformacionAfin(parametros, mapa_inverso=True)(mov)          # ECC entrega el mapa de la referencia al cuadro
