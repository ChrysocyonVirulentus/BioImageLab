"""
Filtros_Coeficientes.py — Filtrado sobre una DESCOMPOSICIÓN multiescala (no sobre la imagen).

    DenoisingMultiescala : umbraliza los coeficientes de detalle (denoising selectivo por escala y banda)
    AislarEscalas        : conserva solo algunas escalas (pasa-banda en escala) y anula el resto

    Reciben y devuelven un ResultadoMultiescala (nucleo/Multiescala.py): funcionan igual para wavelets,
    pirámide laplaciana y espacio-escala. Se usan entre una descomposición (`multiescala/wavelet`...) y
    `multiescala/reconstruir`, que devuelve la imagen filtrada al pipeline.

    Numeración de escalas: 1 = la más fina (altas frecuencias, donde vive el ruido) … N = la más gruesa.

SE CONECTA CON
    - nucleo/Multiescala.py (ResultadoMultiescala: validar_escalas, mapear_detalles, banda_de_ruido).
    - metodos/multiescala/Descomposiciones.py (quien produce lo que acá se filtra).
"""
import numpy as np
from typing import List, Literal, Optional, Sequence

from bioimagelab.nucleo.Multiescala import ResultadoMultiescala
from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.nucleo.Tipos_Dato import TipoDato


def _umbralizar(x: np.ndarray, lam, modo: str) -> np.ndarray:
    """Umbralización suave (se resta el umbral a los coeficientes que lo superan) o dura (se anulan los menores)."""
    if modo == 'soft':
        return np.sign(x) * np.maximum(np.abs(x) - lam, 0.0)
    return np.where(np.abs(x) > lam, x, 0.0)


@registrar_en("filtracion", salida=TipoDato.MULTIESCALA)
class DenoisingMultiescala:
    """
        Denoising selectivo: umbraliza los coeficientes de detalle de las escalas y bandas elegidas.

        El ruido se concentra en las escalas finas, así que umbralizar solo esas elimina ruido sin tocar la estructura
        de las escalas gruesas. Si no se da `umbral`, se estima el ruido de forma robusta (MAD de la banda más fina,
        σ = mediana(|c|) / 0.6745) y se usa el umbral universal de Donoho: λ = σ·√(2·ln N).

        Ventajas:
            - Selectivo por escala y por orientación, - preserva bordes mejor que un filtro lineal
        Desventajas:
            - La estimación automática del ruido es fiable en wavelets (banda diagonal); en pirámides o
              espacio-escala la banda fina contiene señal: conviene indicar `umbral` a mano.
    """
    nombre = "denoising_multiescala"

    def __init__(self, umbral: Optional[float] = None, modo_umbral: Literal['soft', 'hard'] = 'soft',
                 escalas: Optional[List[int]] = None, bandas: Optional[List[str]] = None, factor: float = 1.0):
        """
            Args:
                umbral: Umbral absoluto sobre los coeficientes. None = automático (universal por corte).
                modo_umbral: 'soft' (resta el umbral, más suave) o 'hard' (anula los menores, conserva los mayores).
                escalas: Escalas a limpiar (1 = más fina). None = todas. Típico: [1, 2].
                bandas: Bandas a limpiar (p. ej. ['H', 'V', 'D'] en wavelets). None = todas.
                factor: Multiplica al umbral (automático o dado): >1 limpia más, <1 menos.
        """
        if modo_umbral not in ('soft', 'hard'):
            raise ValueError("modo_umbral debe ser 'soft' o 'hard'")
        if umbral is not None and umbral < 0:
            raise ValueError("umbral debe ser >= 0")
        if factor <= 0:
            raise ValueError("factor debe ser > 0")
        self.umbral, self.modo_umbral, self.escalas, self.bandas, self.factor = umbral, modo_umbral, escalas, bandas, factor

    def __call__(self, ms: ResultadoMultiescala) -> ResultadoMultiescala:
        """
            Args:
                ms: Descomposición multiescala
            Returns:
                Descomposición con los coeficientes umbralizados (la aproximación no se modifica)
        """
        escalas, bandas = ms.validar_escalas(self.escalas), ms.validar_bandas(self.bandas)
        if self.umbral is None:
            sigma = np.median(np.abs(ms.banda_de_ruido()), axis=(-2, -1), keepdims=True) / 0.6745      # por corte [T,Z,C,1,1]
            n = sum(b.shape[-2] * b.shape[-1] for _, _, b in ms.iterar())
            lam = self.factor * sigma * np.sqrt(2.0 * np.log(max(n, 2)))
            descripcion = "universal"
        else:
            lam = self.factor * float(self.umbral)
            descripcion = float(self.umbral)
        return ms.mapear_detalles(
            lambda b, esc, nom: _umbralizar(b, lam, self.modo_umbral) if (esc in escalas and nom in bandas) else b,
            operacion={"operacion": self.nombre, "umbral": descripcion, "factor": self.factor, "modo": self.modo_umbral,
                       "escalas": escalas, "bandas": bandas,
                       "lambda_medio": float(np.mean(lam))})


@registrar_en("filtracion", salida=TipoDato.MULTIESCALA)
class AislarEscalas:
    """
        Conserva solo las escalas indicadas y anula el resto: un filtro PASA-BANDA en escala.

        Ejemplo: escalas=[2, 3] deja las estructuras de tamaño intermedio (descarta ruido fino y fondo grueso).
        Con `conservar_aproximacion: false` (por defecto) también se anula la componente de baja frecuencia, de modo
        que la imagen reconstruida tiene media ~0 (valores positivos y negativos: son diferencias respecto del fondo).
    """
    nombre = "aislar_escalas"

    def __init__(self, escalas: Sequence[int] = (1,), conservar_aproximacion: bool = False):
        """
            Args:
                escalas: Escalas a conservar (1 = más fina). Típico: [2, 3].
                conservar_aproximacion: Si True se conserva la componente de baja frecuencia.
        """
        if not len(escalas):
            raise ValueError("escalas no puede estar vacío")
        self.escalas, self.conservar_aproximacion = list(escalas), conservar_aproximacion

    def __call__(self, ms: ResultadoMultiescala) -> ResultadoMultiescala:
        """
            Args:
                ms: Descomposición multiescala
            Returns:
                Descomposición con las demás escalas anuladas
        """
        mantener = ms.validar_escalas(self.escalas)
        nueva = ms.mapear_detalles(lambda b, esc, nom: b if esc in mantener else np.zeros_like(b),
                                   operacion={"operacion": self.nombre, "escalas": mantener,
                                              "conservar_aproximacion": self.conservar_aproximacion})
        return nueva if self.conservar_aproximacion else nueva.reemplazar(aproximacion=np.zeros_like(ms.aproximacion))
