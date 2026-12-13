"""
    Detectar y corregir píxeles muertos: valor anómalamente BAJO (típicamente 0 o un valor fijo) mientras
    su vecindad tiene señal. Es el caso opuesto de hot_pixels.py y comparte con él la detección por mediana local
    y por persistencia temporal (ver _comun.py).
"""
import numpy as np
from typing import Literal, Optional

from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.metodos.corrector.artefactos._comun import CorrectorPixelesAnomalos


@registrar_en("correccion", aplicacion_por_defecto="global")
class DeadPixels(CorrectorPixelesAnomalos):
    """
        Corrección de píxeles MUERTOS: píxeles del sensor que no responden (leen 0 o un valor fijo bajo) aunque
        sus vecinos reciban luz. Se detectan por ser mucho más oscuros que la mediana de su ventana.

        Si el sensor marca los muertos con un valor conocido (p. ej. 0), `valor_muerto` restringe la detección a los
        píxeles que valen exactamente eso o menos, lo que evita tocar zonas oscuras legítimas.

        Ventajas:
            - Con `valor_muerto` casi no hay falsos positivos, - modo temporal para defectos estables
        Desventajas:
            - En fondos muy oscuros la desviación robusta es ~0: use `delta_minimo` para exigir un apartamiento absoluto

        Usos típicos:
            - Cámaras con defectos de fabricación o envejecidas
    """
    nombre = "dead_pixels"
    signo = -1

    def __init__(self, tamano_ventana: int = 3, umbral_sigma: float = 5.0,
                 modo: Literal['mediana_local', 'temporal'] = 'mediana_local', persistencia: float = 0.8,
                 delta_minimo: float = 0.0, max_fraccion: float = 0.01, mapa_defectos: Optional[np.ndarray] = None,
                 valor_muerto: Optional[float] = None):
        """
            Args:
                valor_muerto: Valor con el que el sensor marca un píxel muerto (típico: 0). Si se da, solo los píxeles
                    con ese valor o menos pueden ser corregidos. None = solo el criterio por mediana local.
                (el resto de los argumentos: ver CorrectorPixelesAnomalos)
        """
        super().__init__(tamano_ventana, umbral_sigma, modo, persistencia, delta_minimo, max_fraccion, mapa_defectos)
        self.valor_muerto = valor_muerto

    def detectar_cuadro(self, cuadro: np.ndarray, mediana: np.ndarray) -> np.ndarray:
        mascara = super().detectar_cuadro(cuadro, mediana)
        return mascara & (cuadro <= self.valor_muerto) if self.valor_muerto is not None else mascara
