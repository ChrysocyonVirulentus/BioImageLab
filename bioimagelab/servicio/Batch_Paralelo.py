"""
Batch_Paralelo.py — Procesa varias imágenes A LA VEZ, cada una en un proceso aparte.

ROL
    `ejecutar_en_paralelo` reparte las imágenes entre N procesos ("trabajadores"). Cada imagen es
    independiente, así que no comparten memoria y no hacen falta locks ni monitores.

POR QUÉ PROCESOS Y NO HILOS
    - matplotlib guarda su configuración en variables globales: dos hilos dibujando a la vez se pisan el estilo.
    - en Python los hilos se turnan para ejecutar código (GIL): para cálculo puro ayudan poco.
    El costo: cada proceso tarda un poco en arrancar, así que con pocas imágenes livianas puede no convenir.

SE CONECTA CON
    - servicio/Servicio_Pipeline.py → `ejecutar_batch(..., procesos=N)` llama a esta función.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from bioimagelab.nucleo.Either_Result import ErrorPipeline

_servicio: Any = None      # el servicio de CADA proceso: se crea una vez y sirve para todas sus imágenes


def procesos_recomendados(maximo: int = 4) -> int:
    """Deja un núcleo libre para la computadora. Tope de 4: cada proceso tiene su imagen en memoria."""
    return max(1, min(maximo, (os.cpu_count() or 1) - 1))


def _preparar_proceso(config: Dict[str, Any]) -> None:
    """Se ejecuta una sola vez, cuando arranca cada proceso."""
    global _servicio
    import matplotlib
    matplotlib.use("Agg")                    # dibujar sin abrir ventanas
    from bioimagelab.servicio.Servicio_Pipeline import ServicioPipeline
    _servicio = ServicioPipeline(**config)


def _procesar_una(spec, ruta, modo, dir_salida):
    """Lo que hace un proceso con UNA imagen: lo mismo de siempre, `ejecutar`."""
    res = _servicio.ejecutar(spec, ruta, modo, dir_salida)
    # lo que se devuelve se copia de un proceso al otro: se manda solo lo liviano (los archivos ya están en disco)
    res.ejecucion = None
    res.errores = [replace(e, causa=None) for e in res.errores]
    return res


def ejecutar_en_paralelo(config: Dict[str, Any], spec, imagenes: Sequence[str | Path], modo,
                         dir_salida: Optional[str | Path], procesos: int) -> List:
    """Devuelve un ResultadoImagen por imagen, en el MISMO orden en que llegaron."""
    from bioimagelab.servicio.Servicio_Pipeline import ResultadoImagen
    procesos = min(procesos, len(imagenes))
    resultados = []
    with ProcessPoolExecutor(procesos, initializer=_preparar_proceso, initargs=(config,)) as grupo:
        tareas = [grupo.submit(_procesar_una, spec, ruta, modo, dir_salida) for ruta in imagenes]
        for ruta, tarea in zip(imagenes, tareas):
            try:
                resultados.append(tarea.result())          # espera a que termine esa imagen
            except Exception as e:                         # una que explota no frena a las demás
                error = ErrorPipeline(etapa="batch", mensaje=f"{type(e).__name__}: {e}")
                resultados.append(ResultadoImagen(Path(ruta), False, [error]))
    return resultados