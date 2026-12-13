"""
Cuantificadores_Multiescala.py — Estadísticos de una DESCOMPOSICIÓN multiescala (salida: TABLA).

    EstadisticosMultiescala : una fila por (corte, escala, banda): energía, energía relativa, media, desvío, máximo, esparsidad
    TexturaMultiescala      : una fila por corte con la "firma de textura" (energía media por escala y banda)

    Miden la descomposición sin modificarla, de modo que se pueden pedir en cualquier punto entre la descomposición y
    la reconstrucción (p. ej. antes y después de filtrar). Como toda TABLA, se persisten en tsv/csv y se pueden graficar
    a posteriori. Escala 0 / banda 'A' = la aproximación; escala 1 = la más fina.

SE CONECTA CON
    - nucleo/Multiescala.py (ResultadoMultiescala), servicio/Servicio_Pipeline.py (persistencia de tablas).
"""
import numpy as np
import pandas as pd

from bioimagelab.nucleo.Multiescala import ResultadoMultiescala
from bioimagelab.nucleo.Registro_Metodos import registrar_en


def _coeficientes(ms: ResultadoMultiescala):
    """(escala, banda, array [T,Z,C,h,w]) incluyendo la aproximación como escala 0, banda 'A'."""
    yield 0, "A", ms.aproximacion
    yield from ms.iterar()


def _nombre_canal(ms: ResultadoMultiescala, c: int) -> str:
    canales = ms.metadatos.get("canales")
    return canales[c] if canales else f"C{c}"


@registrar_en("cuantificacion")
class EstadisticosMultiescala:
    """
        Estadísticos por escala y banda de la descomposición.

        Columnas: t, z, canal, escala, banda, energia (Σc²), energia_relativa (fracción de la energía total del corte),
        media_abs, desvio, max_abs, esparsidad (fracción de coeficientes ~0).

        Usos: ver en qué escalas está la señal, cuantificar cuánto ruido removió un denoising (comparar antes/después),
        elegir el número de escalas, comparar condiciones por su distribución de energía.
    """
    nombre = "estadisticos_multiescala"

    def __init__(self, tolerancia_cero: float = 1e-8):
        """
            Args:
                tolerancia_cero: |c| menor o igual a este valor se cuenta como coeficiente nulo (esparsidad).
        """
        self.tolerancia_cero = tolerancia_cero

    def __call__(self, ms: ResultadoMultiescala) -> pd.DataFrame:
        """
            Args:
                ms: Descomposición multiescala
            Returns:
                DataFrame con una fila por (t, z, canal, escala, banda)
        """
        T, Z, C = ms.forma
        total = sum(np.sum(a ** 2, axis=(-2, -1)) for _, _, a in _coeficientes(ms))        # [T,Z,C]
        filas = []
        for escala, banda, a in _coeficientes(ms):
            energia = np.sum(a ** 2, axis=(-2, -1))
            media_abs = np.mean(np.abs(a), axis=(-2, -1))
            desvio = np.std(a, axis=(-2, -1))
            maximo = np.max(np.abs(a), axis=(-2, -1))
            esparsidad = np.mean(np.abs(a) <= self.tolerancia_cero, axis=(-2, -1))
            for t, z, c in np.ndindex(T, Z, C):
                filas.append({"t": t, "z": z, "canal": _nombre_canal(ms, c), "escala": escala, "banda": banda,
                              "energia": float(energia[t, z, c]),
                              "energia_relativa": float(energia[t, z, c] / total[t, z, c]) if total[t, z, c] > 0 else 0.0,
                              "media_abs": float(media_abs[t, z, c]), "desvio": float(desvio[t, z, c]),
                              "max_abs": float(maximo[t, z, c]), "esparsidad": float(esparsidad[t, z, c])})
        return pd.DataFrame(filas)


@registrar_en("cuantificacion")
class TexturaMultiescala:
    """
        Firma de textura multiescala: una fila por corte con la energía MEDIA (energía / nº de coeficientes) de cada
        banda de detalle, comparable entre escalas de distinto tamaño.

        Columnas: t, z, canal, energia_e{escala}_{banda}..., ratio_fino_grueso (energía media de la escala 1 sobre la
        de la escala más gruesa: alto = textura fina dominante), entropia_energia (dispersión de la energía entre bandas;
        alta = energía repartida, baja = concentrada en una banda) y energia_total_detalles.
    """
    nombre = "textura_multiescala"

    def __call__(self, ms: ResultadoMultiescala) -> pd.DataFrame:
        """
            Args:
                ms: Descomposición multiescala
            Returns:
                DataFrame con una fila por (t, z, canal)
        """
        T, Z, C = ms.forma
        medias = {(esc, nom): np.mean(a ** 2, axis=(-2, -1)) for esc, nom, a in ms.iterar()}      # energía media [T,Z,C]
        filas = []
        for t, z, c in np.ndindex(T, Z, C):
            fila = {"t": t, "z": z, "canal": _nombre_canal(ms, c)}
            valores = np.array([m[t, z, c] for m in medias.values()])
            for (esc, nom), m in medias.items():
                fila[f"energia_e{esc}_{nom}"] = float(m[t, z, c])
            fino = np.mean([m[t, z, c] for (e, _), m in medias.items() if e == 1])
            grueso = np.mean([m[t, z, c] for (e, _), m in medias.items() if e == ms.escalas])
            p = valores / valores.sum() if valores.sum() > 0 else np.full_like(valores, 1.0 / len(valores))
            fila["ratio_fino_grueso"] = float(fino / grueso) if grueso > 0 else float("nan")
            fila["entropia_energia"] = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
            fila["energia_total_detalles"] = float(valores.sum())
            filas.append(fila)
        return pd.DataFrame(filas)
