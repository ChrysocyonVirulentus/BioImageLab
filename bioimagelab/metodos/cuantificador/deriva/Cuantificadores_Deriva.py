"""
Cuantificadores_Deriva.py — Medir el desplazamiento (deriva) entre cuadros de un volumen.

    Deriva : por cada cuadro, cuánto se desplazó el CONTENIDO respecto de la referencia (en px, con subpíxel)

    Sirve para cuantificar la deriva de platina de un time-lapse o el corrimiento entre planos de un z-stack ANTES
    de decidir si corregirla (corrector/deformaciones/rigida.py) y para DEMOSTRAR que se corrigió (medirla de
    nuevo después: debe dar ~0). Es un cuantificador: no modifica la imagen, produce una TABLA.

SE CONECTA CON
    - corrector/deformaciones/registro_comun.py (estimar_traslacion, normalizar).
"""
import numpy as np
import pandas as pd
from typing import Literal

from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.metodos.corrector.deformaciones.registro_comun import estimar_traslacion, normalizar


@registrar_en("cuantificacion", aplicacion_por_defecto="global")
class Deriva:
    """
        Deriva (desplazamiento traslacional) de cada cuadro respecto de la referencia.

        Columnas: t, z, deriva_y, deriva_x (px; positivo = el contenido se movió hacia abajo / hacia la derecha),
        deriva_px (módulo). Con referencia 'anterior' cada cuadro se compara con el cuadro previo SIN corregir
        (deriva entre cuadros consecutivos); con las demás, contra la referencia.

        Usos típicos:
            - Decidir si hace falta registrar, - verificar el registro (la deriva posterior debe ser ~0)
    """
    nombre = "deriva"

    def __init__(self, eje: Literal['t', 'z'] = 't',
                 referencia: Literal['primero', 'media', 'mediana', 'anterior'] = 'primero',
                 upsample: int = 20, suavizado: float = 1.0):
        """
            Args:
                eje: Cuadros que se comparan: 't' (en el tiempo, por cada z) o 'z' (a lo largo de z, por cada t).
                referencia: 'primero', 'media', 'mediana' o 'anterior'.
                upsample: Precisión subpíxel (1/upsample px).
                suavizado: σ (px) del suavizado previo de las imágenes para estimar.
        """
        if eje not in ('t', 'z') or referencia not in ('primero', 'media', 'mediana', 'anterior') or upsample < 1 or suavizado < 0:
            raise ValueError("eje: 't'|'z'; referencia: 'primero'|'media'|'mediana'|'anterior'; upsample >= 1; suavizado >= 0")
        self.eje, self.referencia, self.upsample, self.suavizado = eje, referencia, upsample, suavizado

    def __call__(self, img: np.ndarray) -> pd.DataFrame:
        """
            Args:
                img: Volumen [T, Z, Y, X] de un canal (use tipo_aplicacion: global)
            Returns:
                DataFrame con una fila por cuadro (t, z, deriva_y, deriva_x, deriva_px)
        """
        if img.ndim != 4:
            raise ValueError(f"img debe ser [T,Z,Y,X] (4D; use tipo_aplicacion: global), tiene {img.ndim} dimensiones")
        datos = img.astype(np.float64)
        T, Z = datos.shape[:2]
        carriles = [[(t, z) for t in range(T)] for z in range(Z)] if self.eje == 't' else [[(t, z) for z in range(Z)] for t in range(T)]
        filas = []
        for carril in carriles:
            if len(carril) < 2:
                raise ValueError(f"se necesitan al menos 2 cuadros a lo largo de '{self.eje}' para medir la deriva")
            cuadros = [normalizar(datos[t, z], self.suavizado) for t, z in carril]
            fijo = (np.mean if self.referencia == 'media' else np.median)(np.stack(cuadros), axis=0) \
                if self.referencia in ('media', 'mediana') else cuadros[0]
            for i, (t, z) in enumerate(carril):
                if self.referencia == 'anterior':
                    ref = cuadros[i - 1] if i > 0 else cuadros[0]
                else:
                    ref = fijo
                correccion = estimar_traslacion(ref, cuadros[i], self.upsample) if not (i == 0 and self.referencia in ('primero', 'anterior')) else (0.0, 0.0)
                dy, dx = -correccion[0], -correccion[1]                     # el desplazamiento del contenido es el opuesto a la corrección
                filas.append({"t": t, "z": z, "deriva_y": dy, "deriva_x": dx, "deriva_px": float(np.hypot(dy, dx))})
        return pd.DataFrame(filas)
