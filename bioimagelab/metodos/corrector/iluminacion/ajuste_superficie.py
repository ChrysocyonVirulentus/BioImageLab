"""
    Ajuste de superficies suaves para estimar mapas de iluminación (shading).

    Un "ajuste de superficie" recibe una imagen 2D y devuelve un mapa 2D, del mismo tamaño, que
    representa la componente suave de la imagen (la iluminación desigual). La corrección en sí
    (dividir o restar ese mapa) la hace sombreado.py; este módulo solo ESTIMA la superficie.

    Modelo:  I(x,y) = S(x,y) · L(x,y)       L(x,y) = iluminación suave a estimar

    Métodos:
        - AjustePolinomial : superficie polinomial de grado n ajustada por mínimos cuadrados
        - AjustePlano      : caso particular (grado 1): gradiente lineal de iluminación
        - AjusteMediana    : mediana de un stack de referencia (tiempo o Z), sin modelo paramétrico

    Se usa desde:
        - sombreado.py (SombreadoAjuste, SombreadoPolinomial, SombreadoPlano, SombreadoMedianaTemporal)

    Convención del proyecto: igual que el resto de los métodos, cada ajuste es un callable puro
    (imagen → mapa). No conoce canales, DAG, ni Either.
"""

import numpy as np
from typing import List, Optional, Tuple


class AjusteSuperficie:
    """Clase base abstracta para métodos de ajuste de superficie (estimación de iluminación)."""
    nombre = "ajuste_superficie_base"

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
        Estima el mapa de iluminación de una imagen 2D.

        Args:
            img: Array 2D (Y, X) con la imagen observada

        Returns:
            Array 2D float64 (Y, X) con la superficie estimada
        """
        raise NotImplementedError("Este método debe ser implementado por subclases")

    @staticmethod
    def _validar_2d(img: np.ndarray) -> None:
        if img.ndim != 2:
            raise ValueError(f"img debe ser 2D, tiene {img.ndim} dimensiones")


class AjustePolinomial(AjusteSuperficie):
    """
    Ajuste de una superficie polinomial  P(x,y) = Σ c_ij · x^i · y^j   (i + j ≤ grado)
    por mínimos cuadrados.

    Las coordenadas se normalizan a [-1, 1] para que el sistema esté bien condicionado
    aun con grados altos. Los objetos brillantes (la señal) sesgan el ajuste hacia arriba,
    por eso el modo robusto (por defecto) descarta iterativamente los píxeles cuyo residuo
    es grande y vuelve a ajustar usando solo el fondo.

    Grados típicos:
        1 : plano inclinado (gradiente lineal)
        2 : viñeteo suave / cuenca (recomendado como punto de partida)
        3-4 : iluminación con curvatura asimétrica (más riesgo de sobreajustar la señal)
    """
    nombre = "ajuste_polinomial"

    def __init__(self, grado: int = 2, robusto: bool = True, iteraciones: int = 3,
                 umbral_sigma: float = 2.0, unilateral: bool = True,
                 submuestreo: Optional[int] = None, piso_relativo: float = 0.05):
        """
        Args:
            grado: Grado del polinomio (>= 0). 0 = constante, 1 = plano, 2 = cuadrático.
            robusto: Si True, excluye del ajuste los píxeles que son "señal" (residuos grandes).
            iteraciones: Rondas de ajuste/exclusión en modo robusto.
            umbral_sigma: Se excluyen residuos mayores a umbral_sigma · σ, con σ = 1.4826 · MAD.
            unilateral: Si True solo se excluyen residuos POSITIVOS (objetos brillantes sobre
                        fondo oscuro, típico de fluorescencia). Con False se excluyen ambos signos.
            submuestreo: Paso de la grilla usada para ajustar (1 = todos los píxeles).
                         None = automático (a lo sumo ~200.000 puntos). La evaluación final es
                         siempre sobre la imagen completa.
            piso_relativo: La iluminación no puede ser <= 0, pero un polinomio EXTRAPOLA y en los bordes
                           puede cruzar el cero (y luego dividir por ~0 hace explotar la corrección). La
                           superficie se limita inferiormente a piso_relativo · mediana(superficie).
                           0 desactiva el límite.
        """
        if grado < 0:
            raise ValueError("grado debe ser >= 0")
        if iteraciones < 1:
            raise ValueError("iteraciones debe ser >= 1")
        if umbral_sigma <= 0:
            raise ValueError("umbral_sigma debe ser > 0")
        if submuestreo is not None and submuestreo < 1:
            raise ValueError("submuestreo debe ser >= 1")
        if not (0 <= piso_relativo < 1):
            raise ValueError("piso_relativo debe estar en [0, 1)")
        self.piso_relativo = float(piso_relativo)
        self.grado = int(grado)
        self.robusto = robusto
        self.iteraciones = int(iteraciones)
        self.umbral_sigma = float(umbral_sigma)
        self.unilateral = unilateral
        self.submuestreo = submuestreo

    # ------------------------------------------------------------------
    def _exponentes(self) -> List[Tuple[int, int]]:
        """Pares (i, j) de los monomios x^i · y^j con i + j <= grado."""
        return [(i, total - i) for total in range(self.grado + 1) for i in range(total + 1)]

    @staticmethod
    def _vandermonde(x: np.ndarray, y: np.ndarray, exps: List[Tuple[int, int]]) -> np.ndarray:
        return np.stack([(x ** i) * (y ** j) for i, j in exps], axis=-1)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        self._validar_2d(img)
        alto, ancho = img.shape
        z = img.astype(np.float64)

        # Coordenadas normalizadas a [-1, 1]
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, alto), np.linspace(-1.0, 1.0, ancho), indexing="ij")
        exps = self._exponentes()
        if len(exps) > alto * ancho:
            raise ValueError(f"grado {self.grado} necesita al menos {len(exps)} píxeles")

        # Grilla de ajuste (submuestreada para imágenes grandes)
        paso = self.submuestreo or max(1, int(np.ceil(np.sqrt(alto * ancho / 200_000))))
        xs, ys, zs = xx[::paso, ::paso].ravel(), yy[::paso, ::paso].ravel(), z[::paso, ::paso].ravel()
        A = self._vandermonde(xs, ys, exps)

        validos = np.ones(zs.shape, dtype=bool)
        coef = np.zeros(len(exps))
        rondas = self.iteraciones if self.robusto else 1
        for _ in range(rondas):
            if validos.sum() < len(exps):
                break                                   # muy pocos puntos de fondo: se conserva el último ajuste
            coef, *_ = np.linalg.lstsq(A[validos], zs[validos], rcond=None)
            if not self.robusto:
                break
            residuo = zs - A @ coef
            sigma = 1.4826 * np.median(np.abs(residuo[validos] - np.median(residuo[validos])))
            if sigma <= 0:
                break                                   # ajuste perfecto (o imagen constante)
            limite = self.umbral_sigma * sigma
            validos = (residuo <= limite) if self.unilateral else (np.abs(residuo) <= limite)

        # Evaluación sobre la imagen completa
        superficie = (self._vandermonde(xx.ravel(), yy.ravel(), exps) @ coef).reshape(alto, ancho)
        if self.piso_relativo > 0:
            mediana = float(np.median(superficie))
            if mediana > 0:
                superficie = np.maximum(superficie, self.piso_relativo * mediana)
        return superficie


class AjustePlano(AjustePolinomial):
    """
    Ajuste de un plano  P(x,y) = a + b·x + c·y  (polinomio de grado 1).

    Corrige gradientes lineales de iluminación (un lado de la imagen más oscuro que el otro),
    típicos de una muestra inclinada o de una fuente descentrada.
    """
    nombre = "ajuste_plano"

    def __init__(self, robusto: bool = True, iteraciones: int = 3, umbral_sigma: float = 2.0,
                 unilateral: bool = True, submuestreo: Optional[int] = None, piso_relativo: float = 0.05):
        """Args: ver AjustePolinomial (el grado queda fijo en 1)."""
        super().__init__(grado=1, robusto=robusto, iteraciones=iteraciones, umbral_sigma=umbral_sigma,
                         unilateral=unilateral, submuestreo=submuestreo, piso_relativo=piso_relativo)


class AjusteMediana(AjusteSuperficie):
    """
    Estima la iluminación como la MEDIANA de un stack de referencia a lo largo de un eje
    (tiempo o Z). Sin modelo paramétrico: asume que la señal cambia de un cuadro a otro mientras
    que la iluminación permanece fija, así que la mediana converge al fondo.

    Útil cuando hay muchas imágenes del mismo campo (time-lapse, z-stack, o varios campos
    adquiridos con la misma óptica).
    """
    nombre = "ajuste_mediana"

    def __init__(self, stack_referencia: np.ndarray, axis: int = 0):
        """
        Args:
            stack_referencia: Array 3D [N, Y, X] donde N es tiempo, z u otros campos.
            axis: Eje del stack a lo largo del cual se calcula la mediana (default: 0).
        """
        if stack_referencia.ndim != 3:
            raise ValueError(f"stack_referencia debe ser 3D [N, Y, X], tiene {stack_referencia.ndim} dimensiones")
        if stack_referencia.shape[axis] < 3:
            raise ValueError("se necesitan al menos 3 imágenes en el stack para que la mediana sea informativa")
        # La mediana no depende de la imagen a corregir: se calcula una sola vez.
        self.mapa = np.median(stack_referencia.astype(np.float64), axis=axis)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
        Devuelve el mapa de mediana (ignora los valores de `img`; solo verifica el tamaño).

        Args:
            img: Imagen 2D a corregir, del mismo tamaño que las del stack de referencia

        Returns:
            Array 2D float64 con la mediana del stack
        """
        self._validar_2d(img)
        if img.shape != self.mapa.shape:
            raise ValueError(f"Forma de imagen {img.shape} no coincide con el stack de referencia {self.mapa.shape}")
        return self.mapa.copy()
