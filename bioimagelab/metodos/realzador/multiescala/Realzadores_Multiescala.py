"""
Realzadores_Multiescala.py — Realce por escala sobre una DESCOMPOSICIÓN multiescala.

    RealceMultiescala : multiplica los coeficientes de detalle por una ganancia (por escala y banda)

    Es el análogo multiescala del "unsharp mask": amplificar las escalas finas resalta bordes y textura; atenuarlas
    suaviza. Recibe y devuelve un ResultadoMultiescala (nucleo/Multiescala.py); se usa entre una descomposición
    (`multiescala/wavelet`, `piramide_laplaciana`, `espacio_escala`) y `multiescala/reconstruir`.

SE CONECTA CON
    - nucleo/Multiescala.py (ResultadoMultiescala), metodos/multiescala/Descomposiciones.py.
"""
import numpy as np
from typing import List, Optional, Union

from bioimagelab.nucleo.Multiescala import ResultadoMultiescala
from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.nucleo.Tipos_Dato import TipoDato


@registrar_en("realzado", salida=TipoDato.MULTIESCALA)
class RealceMultiescala:
    """
        Realce de bordes y detalle: C'(escala, banda) = ganancia · C(escala, banda).

        ganancia > 1 realza esa escala, 0 < ganancia < 1 la atenúa, 0 la elimina. Con una sola ganancia se aplica a
        todas las escalas elegidas; con una lista, una por escala elegida (en orden: de la más fina a la más gruesa).

        Ventajas:
            - Realce selectivo por tamaño de estructura, - no amplifica el fondo (la aproximación no se toca)
        Desventajas:
            - Amplifica también el ruido de las escalas realzadas: combinar con `denoising_multiescala` antes
    """
    nombre = "realce_multiescala"

    def __init__(self, ganancia: Union[float, List[float]] = 2.0, escalas: Optional[List[int]] = None,
                 bandas: Optional[List[str]] = None, ganancia_aproximacion: float = 1.0):
        """
            Args:
                ganancia: Factor (o lista de factores, uno por escala elegida) para los detalles.
                escalas: Escalas a realzar (1 = más fina). None = todas. Típico: [1, 2].
                bandas: Bandas a realzar (p. ej. ['H', 'V'] para bordes horizontales y verticales). None = todas.
                ganancia_aproximacion: Factor de la componente de baja frecuencia (1.0 = sin cambio).
        """
        gs = ganancia if isinstance(ganancia, (list, tuple)) else [ganancia]
        if any(g < 0 for g in gs):
            raise ValueError("las ganancias deben ser >= 0")
        self.ganancia, self.escalas, self.bandas, self.ganancia_aproximacion = ganancia, escalas, bandas, ganancia_aproximacion

    def __call__(self, ms: ResultadoMultiescala) -> ResultadoMultiescala:
        """
            Args:
                ms: Descomposición multiescala
            Returns:
                Descomposición con los detalles multiplicados por la ganancia
        """
        escalas, bandas = ms.validar_escalas(self.escalas), ms.validar_bandas(self.bandas)
        if isinstance(self.ganancia, (list, tuple)):
            if len(self.ganancia) != len(escalas):
                raise ValueError(f"se dieron {len(self.ganancia)} ganancias para {len(escalas)} escalas elegidas {escalas}")
            por_escala = dict(zip(escalas, map(float, self.ganancia)))
        else:
            por_escala = {e: float(self.ganancia) for e in escalas}
        nueva = ms.mapear_detalles(lambda b, esc, nom: b * por_escala[esc] if (esc in por_escala and nom in bandas) else b,
                                   operacion={"operacion": self.nombre, "ganancias": por_escala, "bandas": bandas,
                                              "ganancia_aproximacion": self.ganancia_aproximacion})
        if self.ganancia_aproximacion != 1.0:
            nueva = nueva.reemplazar(aproximacion=ms.aproximacion * self.ganancia_aproximacion)
        return nueva
