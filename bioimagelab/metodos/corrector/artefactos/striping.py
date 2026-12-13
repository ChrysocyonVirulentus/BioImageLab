"""
    Corrección de rayado (striping): líneas horizontales o verticales con un desplazamiento propio de intensidad,
    típicas de microscopios de barrido (confocal, light-sheet) y de sensores con lectura por filas/columnas.

    Método: perfil de la mediana por línea → se separa su parte rápida (el rayado) de su parte lenta (la iluminación
    real) con un suavizado gaussiano de escala `sigma` → se corrige cada línea por esa diferencia.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from typing import Literal

from bioimagelab.nucleo.Registro_Metodos import registrar_en


@registrar_en("correccion")
class Striping:
    """
        Elimina rayas horizontales o verticales.

        Cada línea (fila para rayas horizontales, columna para verticales) se resume con su valor de percentil
        (la mediana por defecto, que ignora objetos brillantes pequeños). Las rayas son las variaciones RÁPIDAS de ese
        perfil: se estiman restando su versión suavizada con una gaussiana de escala `sigma` y se corrigen.

        Ventajas:
            - Conserva la iluminación de baja frecuencia, - sin modelado ni parámetros por línea
        Desventajas:
            - Un objeto más angosto que `sigma` y que ocupa el ancho de la imagen se tomaría por una raya:
              elija `sigma` mayor que el objeto más ancho (en la dirección perpendicular a las rayas)

        Usos típicos:
            - Imágenes confocales / light-sheet con bandas, sensores con ruido de lectura por fila
    """
    nombre = "striping"

    def __init__(self, direccion: Literal['horizontal', 'vertical'] = 'horizontal', sigma: float = 20.0,
                 metodo: Literal['aditivo', 'multiplicativo'] = 'aditivo', percentil: float = 50.0):
        """
            Args:
                direccion: 'horizontal' (rayas a lo largo de las filas) o 'vertical' (a lo largo de las columnas).
                sigma: Escala (px) del suavizado del perfil: lo que varía más rápido que esto es raya.
                metodo: 'aditivo' (cada línea tiene un offset) o 'multiplicativo' (cada línea tiene una ganancia).
                percentil: Percentil usado para resumir cada línea (50 = mediana; menor ignora más objetos brillantes).
        """
        if direccion not in ('horizontal', 'vertical') or metodo not in ('aditivo', 'multiplicativo'):
            raise ValueError("direccion: 'horizontal'|'vertical'; metodo: 'aditivo'|'multiplicativo'")
        if sigma <= 0 or not (0 < percentil < 100):
            raise ValueError("sigma debe ser > 0 y percentil estar en (0, 100)")
        self.direccion, self.sigma, self.metodo, self.percentil = direccion, sigma, metodo, percentil

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
            Args:
                img: Imagen 2D [Y, X]
            Returns:
                Imagen sin rayado (float64)
        """
        if img.ndim != 2:
            raise ValueError(f"img debe ser 2D, tiene {img.ndim} dimensiones")
        datos = img.astype(np.float64)
        eje_linea = 1 if self.direccion == 'horizontal' else 0                      # se resume cada línea a lo largo de este eje
        perfil = np.percentile(datos, self.percentil, axis=eje_linea)
        base = gaussian_filter1d(perfil, self.sigma, mode='reflect')
        if self.metodo == 'aditivo':
            correccion = perfil - base
            return datos - (correccion[:, None] if self.direccion == 'horizontal' else correccion[None, :])
        factor = np.where(np.abs(base) > 1e-12, perfil / np.where(np.abs(base) > 1e-12, base, 1.0), 1.0)
        factor = np.where(factor > 1e-6, factor, 1.0)
        return datos / (factor[:, None] if self.direccion == 'horizontal' else factor[None, :])
