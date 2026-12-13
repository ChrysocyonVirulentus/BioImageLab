"""
Descomposiciones.py — Descomposición y reconstrucción multiescala (el "método multiescala aparte").

    Wavelet               (imagen → ResultadoMultiescala)   transformada wavelet 2D multinivel (bandas H, V, D)
    PiramideLaplaciana    (imagen → ResultadoMultiescala)   pirámide laplaciana (bandas L)
    EspacioEscala         (imagen → ResultadoMultiescala)   espacio-escala gaussiano: bandas = diferencias de gaussianas (DoG)
    Reconstruir           (ResultadoMultiescala → imagen)   vuelve al pipeline con la imagen reconstruida

    Los motores son las clases que ya existían (WaveletTransform, PiramideLaplaciana de filtrador/multiescala y
    Gaussiano de filtrador/locales): acá solo se las orquesta y se homologa su salida en un ResultadoMultiescala
    (ver nucleo/Multiescala.py para las convenciones: escala 1 = la más fina, arrays [T,Z,C,h,w]).

    Uso típico en un pipeline (cada paso es un nodo del DAG):

        - multiescala:   [{metodo: wavelet, canal: 3, params: {wavelet: db4, niveles: 3}}]
        - filtracion:    [{metodo: denoising_multiescala, params: {escalas: [1, 2]}}]      # opera sobre la descomposición
        - cuantificacion:[{metodo: estadisticos_multiescala}]                              # tabla con la energía por escala
        - multiescala:   [{metodo: reconstruir}]                                           # la imagen vuelve al pipeline

SE CONECTA CON
    - nucleo/Multiescala.py (ResultadoMultiescala, registrar_familia), filtrador/multiescala/Filtros_Multiescala.py (motores).
    - filtrador/, realzador/, transformador/, cuantificador/ → sus subcarpetas `multiescala/` operan sobre el resultado.
"""
import numpy as np
from typing import Literal, Optional

from bioimagelab.nucleo.Multiescala import Descomposicion2D, ResultadoMultiescala, registrar_familia
from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.nucleo.Tipos_Dato import BioImagenData, TipoDato
from bioimagelab.metodos.filtrador.locales.Filtros_Locales import Gaussiano
from bioimagelab.metodos.filtrador.multiescala.Filtros_Multiescala import PiramideLaplaciana as _MotorPiramide
from bioimagelab.metodos.filtrador.multiescala.Filtros_Multiescala import WaveletTransform as _MotorWavelet


class Descomponedor:
    """
        Base de las descomposiciones. Recibe el volumen [T, Z, Y, X] de UN canal y devuelve un ResultadoMultiescala con
        arrays [T, Z, 1, h, w] (el motor de cada familia trabaja sobre cada corte 2D). El Aplicador apila los canales.
        El tipo de aplicación (`tipo_aplicacion`) no influye: siempre se descompone corte a corte.
    """
    nombre = "descomponedor_base"
    familia = ""

    def descomponer_2d(self, img: np.ndarray) -> Descomposicion2D:
        raise NotImplementedError("Debe ser implementado por la familia")

    def metadatos(self, img: np.ndarray) -> dict:
        """Parámetros necesarios para reconstruir (cada familia agrega los suyos)."""
        return {"familia": self.familia, "forma_original": tuple(img.shape[-2:]), "bandas": self.bandas}

    bandas = ("L",)

    def __call__(self, img: np.ndarray) -> ResultadoMultiescala:
        """
            Args:
                img: Volumen [T, Z, Y, X] de un canal
            Returns:
                ResultadoMultiescala con arrays [T, Z, 1, h, w]
        """
        if img.ndim != 4:
            raise ValueError(f"img debe ser [T,Z,Y,X] (4D), tiene {img.ndim} dimensiones")
        T, Z = img.shape[:2]
        cortes = {(t, z): self.descomponer_2d(img[t, z].astype(np.float64)) for t in range(T) for z in range(Z)}
        return ResultadoMultiescala.desde_cortes(cortes, T, Z, self.nombre, self.metadatos(img))


# =====================================================================
# WAVELET
# =====================================================================
@registrar_en("multiescala", salida=TipoDato.MULTIESCALA)
class Wavelet(Descomponedor):
    """
        Transformada wavelet 2D multinivel (DWT). Cada escala tiene tres bandas de detalle:
        H (bordes horizontales), V (verticales) y D (diagonales); la aproximación es la imagen suavizada y reducida.

        Usos: denoising selectivo por umbralización, realce de bordes, análisis de textura (energía por escala y
        orientación), fusión de imágenes y compresión; luego `reconstruir` devuelve la imagen al pipeline.
    """
    nombre = "wavelet"
    familia = "wavelet"
    bandas = ("H", "V", "D")

    def __init__(self, wavelet: str = 'db4', niveles: int = 3,
                 modo: Literal['zero', 'constant', 'symmetric', 'periodic', 'smooth', 'periodization'] = 'symmetric'):
        """
            Args:
                wavelet: Familia ('haar', 'db1'-'db20', 'sym2'-'sym20', 'coif1'-'coif5'...)
                niveles: Número de escalas de detalle (típicamente 2-5). Se limita por el tamaño de la imagen.
                modo: Manejo de bordes ('symmetric' es un buen punto de partida)
        """
        self.wavelet, self.niveles, self.modo = wavelet, niveles, modo
        self._motor = _MotorWavelet(wavelet=wavelet, nivel=niveles, modo=modo)      # valida wavelet/nivel

    def descomponer_2d(self, img: np.ndarray) -> Descomposicion2D:
        pywt = self._motor.pywt
        maximo = pywt.dwt_max_level(min(img.shape), pywt.Wavelet(self.wavelet).dec_len)
        if self.niveles > maximo:
            raise ValueError(f"niveles={self.niveles} excede el máximo para una imagen {img.shape} con '{self.wavelet}': {maximo}")
        aprox, detalles_grueso_a_fino = self._motor(img)           # pywt los entrega de la escala más gruesa a la más fina
        return Descomposicion2D(aprox, tuple(tuple(d) for d in reversed(detalles_grueso_a_fino)))

    def metadatos(self, img: np.ndarray) -> dict:
        return {**super().metadatos(img), "wavelet": self.wavelet, "modo": self.modo}


@registrar_familia("wavelet")
def _reconstruir_wavelet(aprox, detalles, meta):
    motor = _MotorWavelet(wavelet=meta["wavelet"], nivel=len(detalles), modo=meta["modo"])
    return motor.reconstruir([aprox] + [tuple(d) for d in reversed(detalles)])           # de vuelta: de la gruesa a la fina


# =====================================================================
# PIRÁMIDE LAPLACIANA
# =====================================================================
@registrar_en("multiescala", salida=TipoDato.MULTIESCALA)
class PiramideLaplaciana(Descomponedor):
    """
        Pirámide laplaciana: cada escala es la diferencia entre un nivel de la pirámide gaussiana y el siguiente
        expandido (una banda "L" por escala, con tamaño decreciente); la aproximación es el residuo más grueso.
        Es el esquema clásico para fusionar imágenes, mezclar sin costuras y realzar por escala.
    """
    nombre = "piramide_laplaciana"
    familia = "piramide_laplaciana"
    bandas = ("L",)

    def __init__(self, niveles: int = 4):
        """
            Args:
                niveles: Número de escalas de detalle (típicamente 3-6). Cada nivel reduce la imagen a la mitad.
        """
        if niveles < 1:
            raise ValueError("niveles debe ser >= 1")
        self.niveles = niveles

    def descomponer_2d(self, img: np.ndarray) -> Descomposicion2D:
        if min(img.shape) < 2 ** (self.niveles + 1):
            raise ValueError(f"niveles={self.niveles} es demasiado para una imagen {img.shape} (lado mínimo {2 ** (self.niveles + 1)})")
        niveles = _MotorPiramide(niveles=self.niveles)(img)         # [L0 (fino), ..., L(n-1), residuo]
        return Descomposicion2D(niveles[-1], tuple((n,) for n in niveles[:-1]))

    def metadatos(self, img: np.ndarray) -> dict:
        return {**super().metadatos(img), "niveles": self.niveles}


@registrar_familia("piramide_laplaciana")
def _reconstruir_piramide(aprox, detalles, meta):
    motor = _MotorPiramide(niveles=len(detalles))
    motor.piramide_laplaciana = [d[0] for d in detalles] + [aprox]       # se inyectan los niveles (posiblemente modificados)
    return motor.reconstruir()


# =====================================================================
# ESPACIO-ESCALA GAUSSIANO (DoG)
# =====================================================================
@registrar_en("multiescala", salida=TipoDato.MULTIESCALA)
class EspacioEscala(Descomponedor):
    """
        Espacio-escala gaussiano: la imagen se suaviza con sigmas crecientes σ_i = sigma_inicial · factor^(i-1) y cada
        banda es la DIFERENCIA DE GAUSSIANAS entre dos suavizados consecutivos (la primera, la imagen menos G(σ_1)).
        No reduce el tamaño (todas las bandas son de h×w de la imagen). La suma telescópica hace la reconstrucción exacta.

        Es el análisis detrás de la detección de blobs (DoG/LoG): cada banda resalta estructuras de una escala dada.
    """
    nombre = "espacio_escala"
    familia = "espacio_escala"
    bandas = ("DoG",)

    def __init__(self, niveles: int = 4, sigma_inicial: float = 1.0, factor: float = 2.0):
        """
            Args:
                niveles: Número de bandas DoG.
                sigma_inicial: σ del primer suavizado (px).
                factor: Razón entre sigmas consecutivas (2.0 = una octava).
        """
        if niveles < 1 or sigma_inicial <= 0 or factor <= 1:
            raise ValueError("niveles >= 1, sigma_inicial > 0 y factor > 1")
        self.niveles, self.sigma_inicial, self.factor = niveles, sigma_inicial, factor

    def descomponer_2d(self, img: np.ndarray) -> Descomposicion2D:
        previo, bandas = img, []
        for i in range(self.niveles):
            actual = Gaussiano(sigma=self.sigma_inicial * self.factor ** i)(img)      # motor existente (cv2.GaussianBlur)
            bandas.append((previo - actual,))
            previo = actual
        return Descomposicion2D(previo, tuple(bandas))

    def metadatos(self, img: np.ndarray) -> dict:
        return {**super().metadatos(img), "niveles": self.niveles, "sigma_inicial": self.sigma_inicial, "factor": self.factor}


@registrar_familia("espacio_escala")
def _reconstruir_espacio_escala(aprox, detalles, meta):
    return aprox + sum(d[0] for d in detalles)           # suma telescópica: G(0) = imagen original


# =====================================================================
# RECONSTRUCCIÓN
# =====================================================================
@registrar_en("multiescala", salida=TipoDato.IMAGEN)
class Reconstruir:
    """
        Reconstruye la imagen desde una descomposición multiescala (de cualquier familia) y la devuelve al pipeline.

        Sin pasos intermedios la imagen reconstruida coincide con la original (error de redondeo); si entre la
        descomposición y este paso se filtró, realzó, comprimió o fusionó, es la imagen resultante.
        La imagen devuelta es float64 y contiene los canales que se descompusieron (con sus nombres).
    """
    nombre = "reconstruir"

    def __call__(self, ms: ResultadoMultiescala) -> BioImagenData:
        """
            Args:
                ms: Descomposición (de wavelet, piramide_laplaciana o espacio_escala, posiblemente modificada)
            Returns:
                Imagen reconstruida [T, Z, C, Y, X]
        """
        return ms.reconstruir()
