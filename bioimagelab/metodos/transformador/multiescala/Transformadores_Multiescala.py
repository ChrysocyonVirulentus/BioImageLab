"""
Transformadores_Multiescala.py — Transformaciones de la REPRESENTACIÓN multiescala.

    FusionMultiescala     : combina dos descomposiciones (fusión de imágenes por coeficientes)
    CompresionMultiescala : conserva solo los coeficientes de mayor magnitud (compresión con pérdida)

    Reciben y devuelven un ResultadoMultiescala (nucleo/Multiescala.py). La fusión necesita DOS descomposiciones de
    la misma familia y estructura: en un YAML la segunda se indica con `entradas:`:

        - multiescala: [{metodo: wavelet, canal: 0, nombre: ms_a}, {metodo: wavelet, canal: 1, nombre: ms_b}]
        - transformacion: [{metodo: fusion_multiescala, entradas: {ms: ms_a, ms_b: ms_b}}]
        - multiescala: [{metodo: reconstruir}]

SE CONECTA CON
    - nucleo/Multiescala.py (ResultadoMultiescala), metodos/multiescala/Descomposiciones.py.
"""
import numpy as np
from typing import Literal

from bioimagelab.nucleo.Multiescala import ResultadoMultiescala
from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.nucleo.Tipos_Dato import TipoDato


@registrar_en("transformacion", salida=TipoDato.MULTIESCALA, entradas_distintas=True)
class FusionMultiescala:
    """
        Fusión de dos imágenes en el dominio multiescala: se combinan coeficiente a coeficiente y luego se reconstruye.

        Regla clásica: en los detalles se elige, en cada posición, el coeficiente de MAYOR magnitud ('max_abs'), que
        conserva los bordes y detalles más fuertes de cualquiera de las dos; la aproximación se promedia. Sirve para
        combinar planos de enfoque distintos, canales, o dos adquisiciones del mismo campo.

        Requiere que ambas descomposiciones tengan la misma familia, número de escalas y tamaño.
    """
    nombre = "fusion_multiescala"

    def __init__(self, regla_detalles: Literal['max_abs', 'promedio'] = 'max_abs',
                 regla_aproximacion: Literal['promedio', 'max', 'min', 'a', 'b'] = 'promedio'):
        """
            Args:
                regla_detalles: 'max_abs' (el coeficiente de mayor magnitud) o 'promedio'.
                regla_aproximacion: Cómo combinar la baja frecuencia: 'promedio', 'max', 'min', 'a' (la de `ms`) o 'b'.
        """
        if regla_detalles not in ('max_abs', 'promedio'):
            raise ValueError("regla_detalles debe ser 'max_abs' o 'promedio'")
        if regla_aproximacion not in ('promedio', 'max', 'min', 'a', 'b'):
            raise ValueError("regla_aproximacion inválida")
        self.regla_detalles, self.regla_aproximacion = regla_detalles, regla_aproximacion

    def __call__(self, ms: ResultadoMultiescala, ms_b: ResultadoMultiescala) -> ResultadoMultiescala:
        """
            Args:
                ms: Primera descomposición (de ella se heredan los nombres de canal y el contexto)
                ms_b: Segunda descomposición (misma familia, escalas y tamaño)
            Returns:
                Descomposición fusionada
        """
        if ms.familia != ms_b.familia or ms.escalas != ms_b.escalas:
            raise ValueError(f"no se pueden fusionar '{ms.familia}' ({ms.escalas} escalas) con '{ms_b.familia}' ({ms_b.escalas} escalas)")
        if ms.aproximacion.shape != ms_b.aproximacion.shape:
            raise ValueError(f"tamaños distintos: {ms.aproximacion.shape} vs {ms_b.aproximacion.shape}")
        a, b = ms.aproximacion, ms_b.aproximacion
        aprox = {'promedio': (a + b) / 2, 'max': np.maximum(a, b), 'min': np.minimum(a, b), 'a': a, 'b': b}[self.regla_aproximacion]
        detalles = []
        for ea, eb in zip(ms.detalles, ms_b.detalles):
            if self.regla_detalles == 'max_abs':
                detalles.append(tuple(np.where(np.abs(x) >= np.abs(y), x, y) for x, y in zip(ea, eb)))
            else:
                detalles.append(tuple((x + y) / 2 for x, y in zip(ea, eb)))
        return ms.reemplazar(aproximacion=aprox, detalles=detalles,
                             operacion={"operacion": self.nombre, "regla_detalles": self.regla_detalles,
                                        "regla_aproximacion": self.regla_aproximacion,
                                        "canales_a": list(ms.metadatos.get("canales", [])),
                                        "canales_b": list(ms_b.metadatos.get("canales", []))})


@registrar_en("transformacion", salida=TipoDato.MULTIESCALA)
class CompresionMultiescala:
    """
        Compresión con pérdida: conserva solo la fracción `conservar` de los coeficientes de detalle de mayor magnitud
        (por corte) y anula el resto; la aproximación se conserva entera.

        Los coeficientes anulados no se almacenan, de modo que la fracción conservada es la razón de compresión de los
        detalles. La imagen reconstruida pierde los detalles pequeños: útil para ver cuánta información está en pocos
        coeficientes. Las estadísticas (coeficientes totales/conservados) quedan en el historial de la descomposición.
    """
    nombre = "compresion_multiescala"

    def __init__(self, conservar: float = 0.1):
        """
            Args:
                conservar: Fracción (0, 1] de coeficientes de detalle que se conservan. 0.1 = el 10 % más grande.
        """
        if not (0 < conservar <= 1):
            raise ValueError("conservar debe estar en (0, 1]")
        self.conservar = conservar

    def __call__(self, ms: ResultadoMultiescala) -> ResultadoMultiescala:
        """
            Args:
                ms: Descomposición multiescala
            Returns:
                Descomposición con solo los coeficientes de detalle más grandes
        """
        T, Z, C = ms.forma
        umbral = np.zeros((T, Z, C, 1, 1))
        total = conservados = 0
        for t, z, c in np.ndindex(T, Z, C):
            mags = np.concatenate([np.abs(b[t, z, c]).ravel() for _, _, b in ms.iterar()])
            umbral[t, z, c] = np.quantile(mags, 1.0 - self.conservar) if self.conservar < 1 else 0.0
            total += mags.size
            conservados += int(np.sum(mags >= umbral[t, z, c]))
        return ms.mapear_detalles(lambda b, esc, nom: np.where(np.abs(b) >= umbral, b, 0.0),
                                  operacion={"operacion": self.nombre, "conservar": self.conservar,
                                             "coeficientes_totales": total, "coeficientes_conservados": conservados,
                                             "razon": conservados / max(total, 1)})
