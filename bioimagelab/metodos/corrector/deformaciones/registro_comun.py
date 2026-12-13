"""
registro_comun.py — Base y estimadores compartidos por los correctores de deformación (registro de imágenes).

    CORREGIR una deformación = ESTIMAR cómo se desplazó/deformó un cuadro respecto de una referencia y APLICAR la
    transformación inversa. La estimación vive acá y en cada método (rigida, afin, demons, elastica, b_splines); la
    aplicación usa las FUNCIONES DE TRANSFORMACIÓN del proyecto (transformador/geometricos):
        - rígida y afín   → TransformacionAfin (matriz 2x3)
        - no rígidas      → Deformar en modo 'grid' (campo de desplazamiento por píxel)

    Qué cuadros se alinean (todos los correctores):
        eje="t"  : los cuadros de un mismo plano z a lo largo del tiempo (deriva de platina, drift en time-lapse)
        eje="z"  : los planos z de un mismo instante (desplazamiento lateral entre planos de un z-stack)
        referencia: "primero" (el primer cuadro queda intacto), "media" o "mediana" (cuadro promedio) o "anterior"
                    (cada cuadro contra el ya corregido que lo precede: acumula, útil con deriva grande y progresiva)
    Se aplican al volumen [T, Z, Y, X] de UN canal: usar `tipo_aplicacion: global` (es el valor por defecto).

    Alinear canales ENTRE sí (diferencias cromáticas) requeriría que el método reciba dos canales a la vez: todavía
    no está soportado por el motor (cada paso procesa un canal).

SE CONECTA CON
    - transformador/geometricos/Transformadores_Geometricos.py (TransformacionAfin, Deformar).
    - rigida.py, afin.py, demons.py, elastica.py, b_splines.py (los métodos) y cuantificador/deriva (medir la deriva).
"""
import cv2
import numpy as np
from scipy import ndimage
from typing import Any, List, Literal, Sequence, Tuple

from bioimagelab.metodos.transformador.geometricos.Transformadores_Geometricos import Deformar, TransformacionAfin


# =====================================================================
# Utilidades de imagen
# =====================================================================
def normalizar(img: np.ndarray, suavizado: float = 0.0) -> np.ndarray:
    """Imagen a [0, 1] (robusto: percentiles 1-99) y suavizada: lo que ven los estimadores (no la que se corrige)."""
    img = img.astype(np.float64)
    if suavizado > 0:
        img = ndimage.gaussian_filter(img, suavizado)
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(img)


def estimar_traslacion(ref: np.ndarray, mov: np.ndarray, upsample: int = 20, refinamientos: int = 3) -> Tuple[float, float]:
    """
    (dy, dx) que, aplicado a `mov` (ndimage.shift / Traslacion), lo alinea con `ref`; correlación cruzada subpíxel.

    Se usa correlación cruzada con ventana de Hann y SIN normalización de fase: la versión "whitened" (la de
    skimage por defecto) devuelve 0 en texturas suaves de baja frecuencia (típicas de microscopía), porque amplifica
    el ruido numérico de las frecuencias altas. Como la ventana sesga levemente la estimación, se REFINA: se aplica la
    estimación, se vuelve a medir el residuo y se acumula (converge en 2-3 vueltas).
    """
    from skimage.filters import window
    from skimage.registration import phase_cross_correlation
    ventana = window('hann', ref.shape)
    r = (ref - ref.mean()) * ventana
    dy = dx = 0.0
    for _ in range(max(1, refinamientos)):
        movido = ndimage.shift(mov, (dy, dx), order=1, mode='reflect') if (dy or dx) else mov
        m = (movido - movido.mean()) * ventana
        residuo, _, _ = phase_cross_correlation(r, m, upsample_factor=upsample, normalization=None)
        dy, dx = dy + float(residuo[0]), dx + float(residuo[1])
        if abs(residuo[0]) < 1.0 / upsample and abs(residuo[1]) < 1.0 / upsample:
            break
    return dy, dx


def estimar_rotacion(ref: np.ndarray, mov: np.ndarray, upsample: int = 10) -> float:
    """
    Grados (antihorario positivo, como cv2.getRotationMatrix2D) a girar `mov` para alinearlo con `ref`. Se compara la
    MAGNITUD del espectro de Fourier en coordenadas polares: una rotación de la imagen es una traslación en el eje
    angular (y no depende de la traslación entre ellas).
    """
    from skimage.filters import window
    from skimage.registration import phase_cross_correlation
    from skimage.transform import warp_polar
    ventana = window('hann', ref.shape)
    def espectro(x):
        return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x * ventana))))
    radio = min(ref.shape) // 2
    pr = warp_polar(espectro(ref), radius=radio, output_shape=ref.shape, scaling='linear', order=1)
    pm = warp_polar(espectro(mov), radius=radio, output_shape=ref.shape, scaling='linear', order=1)
    mitad = ref.shape[0] // 2                                    # el espectro es simétrico: media vuelta alcanza
    desplazamiento, _, _ = phase_cross_correlation(pr[:mitad], pm[:mitad], upsample_factor=upsample, normalization=None)
    angulo = (360.0 / ref.shape[0]) * float(desplazamiento[0])
    return -angulo                                               # lo que hay que girar `mov` para deshacer su rotación


def matriz_rigida(forma: Tuple[int, int], angulo: float, dy: float, dx: float) -> np.ndarray:
    """Matriz 2x3 (hacia adelante): rotar `angulo` grados alrededor del centro y luego trasladar (dy, dx)."""
    alto, ancho = forma
    M = cv2.getRotationMatrix2D(((ancho - 1) / 2.0, (alto - 1) / 2.0), angulo, 1.0)
    M[0, 2] += dx
    M[1, 2] += dy
    return M


# =====================================================================
# Campos de deformación (registro NO rígido). Convención de Deformar('grid'): salida(y,x) = entrada(y+uy, x+ux)
# =====================================================================
def _pirámide(img: np.ndarray, niveles: int) -> List[np.ndarray]:
    """Imágenes de la más gruesa a la más fina (cada nivel, la mitad del anterior)."""
    nivel = [img]
    for _ in range(niveles - 1):
        a = nivel[-1]
        nivel.append(cv2.resize(a, (max(a.shape[1] // 2, 8), max(a.shape[0] // 2, 8)), interpolation=cv2.INTER_AREA))
    return nivel[::-1]


def _remuestrear_campo(u: np.ndarray, forma: Tuple[int, int]) -> np.ndarray:
    """Lleva un campo de desplazamiento a otra resolución (y escala sus valores en píxeles)."""
    if u.shape == forma:
        return u
    return cv2.resize(u, (forma[1], forma[0]), interpolation=cv2.INTER_LINEAR) * (forma[1] / u.shape[1])


def _deformar(mov: np.ndarray, uy: np.ndarray, ux: np.ndarray) -> np.ndarray:
    yy, xx = np.mgrid[:mov.shape[0], :mov.shape[1]].astype(np.float64)
    return ndimage.map_coordinates(mov, [yy + uy, xx + ux], order=1, mode='reflect')


def campo_demons(ref: np.ndarray, mov: np.ndarray, niveles: int = 3, iteraciones: int = 40, sigma: float = 2.0,
                 regularizacion: Literal['fluida', 'elastica'] = 'fluida') -> Tuple[np.ndarray, np.ndarray]:
    """
    Algoritmo de los demonios de Thirion (multirresolución). En cada iteración, cada píxel es "empujado" a lo largo del
    gradiente de la imagen deformada en proporción a la diferencia de intensidad con la referencia; el desplazamiento
    por iteración queda acotado a ½ px. La REGULARIZACIÓN distingue los métodos:
        'fluida'  : se suaviza la ACTUALIZACIÓN antes de acumularla (deformaciones grandes y locales; demons.py)
        'elastica': se suaviza el campo TOTAL tras cada actualización (restaura una "elasticidad"; elastica.py)
    Devuelve (uy, ux) a la resolución de `ref`.
    """
    refs, movs = _pirámide(ref, niveles), _pirámide(mov, niveles)
    uy = ux = np.zeros_like(refs[0])
    for r, m in zip(refs, movs):
        uy, ux = _remuestrear_campo(uy, r.shape), _remuestrear_campo(ux, r.shape)
        for _ in range(iteraciones):
            warped = _deformar(m, uy, ux)
            dif = r - warped
            gy, gx = np.gradient(warped)
            denom = gy ** 2 + gx ** 2 + dif ** 2 + 1e-9
            fy, fx = dif * gy / denom, dif * gx / denom
            if regularizacion == 'fluida':
                uy, ux = uy + ndimage.gaussian_filter(fy, sigma), ux + ndimage.gaussian_filter(fx, sigma)
            else:
                uy, ux = ndimage.gaussian_filter(uy + fy, sigma), ndimage.gaussian_filter(ux + fx, sigma)
    return uy, ux


def campo_bsplines(ref: np.ndarray, mov: np.ndarray, malla: int = 6, niveles: int = 3, iteraciones: int = 40,
                   paso: float = 0.7) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deformación de forma libre (FFD) con B-splines cúbicas: el campo es una combinación de funciones B-spline cúbicas
    centradas en una malla de puntos de control (malla × malla). Se optimiza por descenso de gradiente de la diferencia
    cuadrática, de lo grueso a lo fino (la malla se duplica en cada nivel). La suavidad la da la propia malla.
    Devuelve (uy, ux) a la resolución de `ref`.
    """
    alto, ancho = ref.shape
    fy = fx = None
    phi_y = phi_x = np.zeros((malla, malla))
    for nivel in range(niveles):
        n = malla * 2 ** nivel
        if nivel > 0:
            phi_y, phi_x = (ndimage.zoom(p, n / p.shape[0], order=1) for p in (phi_y, phi_x))
            phi_y, phi_x = phi_y[:n, :n], phi_x[:n, :n]
        escala = (alto / n, ancho / n)
        lr = paso
        for _ in range(iteraciones):
            uy = ndimage.zoom(phi_y, (alto / n, ancho / n), order=3, prefilter=False, mode='nearest')    # B-splines cúbicas
            ux = ndimage.zoom(phi_x, (alto / n, ancho / n), order=3, prefilter=False, mode='nearest')
            warped = _deformar(mov, uy, ux)
            dif = ref - warped
            gy, gx = np.gradient(warped)
            f_y = cv2.resize(dif * gy, (n, n), interpolation=cv2.INTER_AREA)               # proyección a la malla
            f_x = cv2.resize(dif * gx, (n, n), interpolation=cv2.INTER_AREA)
            norma = max(np.abs(f_y).max(), np.abs(f_x).max(), 1e-12)
            phi_y, phi_x = phi_y + lr * f_y / norma, phi_x + lr * f_x / norma
            lr *= 0.97
    uy = ndimage.zoom(phi_y, (alto / phi_y.shape[0], ancho / phi_y.shape[1]), order=3, prefilter=False, mode='nearest')
    ux = ndimage.zoom(phi_x, (alto / phi_x.shape[0], ancho / phi_x.shape[1]), order=3, prefilter=False, mode='nearest')
    return uy, ux


def aplicar_campo(mov: np.ndarray, uy: np.ndarray, ux: np.ndarray, interpolacion: str = 'linear') -> np.ndarray:
    """Aplica un campo de desplazamiento con la función de transformación `Deformar` (modo 'grid')."""
    return Deformar(modo='grid', interpolacion=interpolacion)(mov.astype(np.float64), campo_x=ux, campo_y=uy)


# =====================================================================
# BASE
# =====================================================================
class RegistradorDeStack:
    """
        Base de los correctores de deformación: alinea los cuadros de un volumen [T, Z, Y, X] a una referencia.
        Las subclases implementan `estimar` (parámetros de la transformación) y `aplicar` (usa las funciones de
        transformación del proyecto).
    """
    nombre = "registrador_base"

    def __init__(self, eje: Literal['t', 'z'] = 't',
                 referencia: Literal['primero', 'media', 'mediana', 'anterior'] = 'primero'):
        """
            Args:
                eje: Qué cuadros se alinean entre sí: 't' (a lo largo del tiempo, por cada z) o 'z' (a lo largo de z, por cada t).
                referencia: 'primero' (queda intacto), 'media', 'mediana' o 'anterior' (cada cuadro contra el corregido previo).
        """
        if eje not in ('t', 'z') or referencia not in ('primero', 'media', 'mediana', 'anterior'):
            raise ValueError("eje: 't' | 'z'; referencia: 'primero' | 'media' | 'mediana' | 'anterior'")
        self.eje, self.referencia = eje, referencia

    def estimar(self, ref: np.ndarray, mov: np.ndarray) -> Any:
        raise NotImplementedError("Debe ser implementado por el método de registro")

    def aplicar(self, mov: np.ndarray, parametros: Any) -> np.ndarray:
        raise NotImplementedError("Debe ser implementado por el método de registro")

    def _alinear(self, cuadros: Sequence[np.ndarray]) -> List[np.ndarray]:
        n = len(cuadros)
        if n < 2:
            raise ValueError(f"se necesitan al menos 2 cuadros a lo largo de '{self.eje}' para alinear, hay {n}")
        salida = [c.copy() for c in cuadros]
        if self.referencia in ('media', 'mediana'):
            ref = (np.mean if self.referencia == 'media' else np.median)(np.stack(cuadros), axis=0)
            pendientes = range(n)
        else:
            ref = cuadros[0]
            pendientes = range(1, n)
        for i in pendientes:
            if self.referencia == 'anterior':
                ref = salida[i - 1]
            salida[i] = self.aplicar(cuadros[i], self.estimar(ref, cuadros[i]))
        return salida

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
            Args:
                img: Volumen [T, Z, Y, X] de un canal (use tipo_aplicacion: global)
            Returns:
                Volumen alineado [T, Z, Y, X] (float64)
        """
        if img.ndim != 4:
            raise ValueError(f"img debe ser [T,Z,Y,X] (4D; use tipo_aplicacion: global), tiene {img.ndim} dimensiones")
        datos = img.astype(np.float64)
        salida = datos.copy()
        T, Z = datos.shape[:2]
        if self.eje == 't':
            for z in range(Z):
                salida[:, z] = np.stack(self._alinear([datos[t, z] for t in range(T)]))
        else:
            for t in range(T):
                salida[t] = np.stack(self._alinear([datos[t, z] for z in range(Z)]))
        return salida
