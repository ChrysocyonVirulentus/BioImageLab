"""
_comun.py — Base compartida por la corrección de píxeles calientes y muertos.

    Un píxel "anómalo" es el que difiere de la MEDIANA de su vecindad mucho más de lo que difiere el resto
    (umbral en desviaciones robustas: σ = 1.4826 · MAD del residuo respecto de la mediana local). Se reemplaza por
    esa mediana local.

    Dos criterios de detección:
        'mediana_local' : por cuadro; sirve para defectos aislados (un píxel es anómalo en ese cuadro)
        'temporal'      : sobre un volumen [T,Z,Y,X]; solo se corrigen los píxeles anómalos en una fracción
                          `persistencia` de los cuadros (defectos ESTABLES del sensor, no espurios de un cuadro)

    Un mapa de defectos dado por el usuario (`mapa_defectos`) reemplaza a la detección.

SE CONECTA CON
    - hot_pixels.py (signo +1: píxeles anómalamente brillantes), dead_pixels.py (signo -1: anómalamente oscuros).
"""
import numpy as np
from scipy.ndimage import median_filter
from typing import Literal, Optional


class CorrectorPixelesAnomalos:
    """
        Base: detecta píxeles anómalos (según `signo`) y los reemplaza por la mediana local. Acepta una imagen 2D o un
        volumen 4D [T, Z, Y, X] (el que recibe un paso con tipo_aplicacion global).
    """
    nombre = "pixeles_anomalos_base"
    signo = 1

    def __init__(self, tamano_ventana: int = 3, umbral_sigma: float = 5.0,
                 modo: Literal['mediana_local', 'temporal'] = 'mediana_local', persistencia: float = 0.8,
                 delta_minimo: float = 0.0, max_fraccion: float = 0.01, mapa_defectos: Optional[np.ndarray] = None):
        """
            Args:
                tamano_ventana: Lado (impar, >= 3) de la ventana de la mediana local.
                umbral_sigma: Cuántas desviaciones robustas debe apartarse un píxel de su mediana local para ser anómalo.
                modo: 'mediana_local' (por cuadro) o 'temporal' (solo defectos estables; requiere un volumen 4D).
                persistencia: En modo 'temporal', fracción mínima de cuadros en que debe ser anómalo (0-1].
                delta_minimo: Apartamiento ABSOLUTO mínimo (en unidades de intensidad) para considerarlo anómalo.
                    Útil en imágenes casi sin ruido, donde la desviación robusta es ~0.
                max_fraccion: Si se detecta más de esta fracción de píxeles como anómalos se rechaza (umbral demasiado
                    bajo: se estaría borrando señal). Suba `umbral_sigma` o `max_fraccion` si es esperado.
                mapa_defectos: Máscara (0/1) de defectos conocidos [Y, X]; si se da, no se detecta nada.
        """
        if tamano_ventana < 3 or tamano_ventana % 2 == 0:
            raise ValueError("tamano_ventana debe ser impar y >= 3")
        if umbral_sigma <= 0 or not (0 < persistencia <= 1) or delta_minimo < 0 or not (0 < max_fraccion <= 1):
            raise ValueError("umbral_sigma > 0, 0 < persistencia <= 1, delta_minimo >= 0 y 0 < max_fraccion <= 1")
        if modo not in ('mediana_local', 'temporal'):
            raise ValueError("modo debe ser 'mediana_local' o 'temporal'")
        self.tamano_ventana, self.umbral_sigma, self.modo = tamano_ventana, umbral_sigma, modo
        self.persistencia, self.delta_minimo, self.max_fraccion = persistencia, delta_minimo, max_fraccion
        self.mapa_defectos = None if mapa_defectos is None else np.asarray(mapa_defectos) > 0

    # ------------------------------------------------------------------
    def _mediana(self, cuadro: np.ndarray) -> np.ndarray:
        return median_filter(cuadro, size=self.tamano_ventana, mode='reflect')

    def detectar_cuadro(self, cuadro: np.ndarray, mediana: np.ndarray) -> np.ndarray:
        """Máscara de píxeles anómalos de UN cuadro."""
        residuo = (cuadro.astype(np.float64) - mediana) * self.signo           # positivo = anómalo en el sentido de `signo`
        mad = np.median(np.abs(residuo - np.median(residuo)))
        sigma = max(1.4826 * mad, 1e-12)
        return (residuo > self.umbral_sigma * sigma) & (residuo > self.delta_minimo)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
            Args:
                img: Imagen 2D [Y, X] o volumen 4D [T, Z, Y, X]
            Returns:
                Imagen corregida (mismo shape y dtype)
        """
        if img.ndim not in (2, 4):
            raise ValueError(f"img debe ser 2D o 4D [T,Z,Y,X], tiene {img.ndim} dimensiones")
        cuadros = img[np.newaxis] if img.ndim == 2 else img.reshape(-1, *img.shape[-2:])
        if self.modo == 'temporal' and len(cuadros) < 3 and self.mapa_defectos is None:
            raise ValueError("el modo 'temporal' necesita al menos 3 cuadros (use tipo_aplicacion: global)")
        medianas = [self._mediana(c) for c in cuadros]

        if self.mapa_defectos is not None:
            if self.mapa_defectos.shape != cuadros.shape[-2:]:
                raise ValueError(f"mapa_defectos {self.mapa_defectos.shape} no coincide con el cuadro {cuadros.shape[-2:]}")
            mascaras = [self.mapa_defectos] * len(cuadros)
        else:
            mascaras = [self.detectar_cuadro(c, m) for c, m in zip(cuadros, medianas)]
            if self.modo == 'temporal':
                estables = np.mean(mascaras, axis=0) >= self.persistencia
                mascaras = [estables] * len(cuadros)

        fraccion = float(np.mean([m.mean() for m in mascaras]))
        if fraccion > self.max_fraccion:
            raise ValueError(f"se detectó {100 * fraccion:.2f} % de píxeles anómalos (máximo permitido: "
                             f"{100 * self.max_fraccion:.2f} %): el umbral es demasiado bajo y se estaría corrigiendo señal. "
                             f"Suba umbral_sigma (o max_fraccion si es lo esperado).")
        salida = cuadros.copy()
        for k, (m, med) in enumerate(zip(mascaras, medianas)):
            salida[k][m] = med[m]
        return salida.reshape(img.shape)
