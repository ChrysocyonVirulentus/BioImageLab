"""
Configuracion_Api.py — Las carpetas que usa la API, en un solo lugar.

Los routers leen estas constantes como `cfg.DIR_RESULTADOS` (y no con `from ... import DIR_RESULTADOS`)
para que los tests puedan cambiarlas por una carpeta temporal con monkeypatch.
"""
from pathlib import Path

DIR_WEB = Path(__file__).parent / "web"                           # el frontend estático
DIR_EJEMPLOS = Path(__file__).resolve().parents[2] / "ejemplos"   # pipelines de ejemplo
DIR_SUBIDAS = Path("salida_web") / "subidas"                      # imágenes recibidas, una carpeta por ejecución
DIR_RESULTADOS = Path("salida_web") / "resultados"                # lo que escribe el servicio, una carpeta por ejecución
DIR_ZIPS = Path("salida_web") / "zips"                            # los .zip de descarga, se generan a pedido