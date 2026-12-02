"""
Bitacora.py — Redacta el log.txt a partir de las cajas Either del pipeline.

ROL
    Convierte lo que pasó en cada nodo en un texto legible (PC o web) que responde, para cada fallo:
        QUÉ falló (mensaje) · EN QUÉ etapa/nodo · QUÉ contrato se rompió.
    La fuente de verdad son los `Err(ErrorPipeline)` y las bitácoras (`LogEvento`) que viajan dentro
    de cada caja; acá no se re-calcula nada.

SE CONECTA CON
    - nucleo/Either_Result.py (ErrorPipeline, LogEvento), motor/Ejecutor.py (ResultadoEjecucion),
      motor/Validacion.py (Diagnostico).
    - servicio/Servicio_Pipeline.py → escribe el texto en `<salida>/<imagen>/log.txt`.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

from bioimagelab.motor.Ejecutor import ResultadoEjecucion
from bioimagelab.motor.Validacion import Severidad
from bioimagelab.nucleo.Either_Result import ErrorPipeline, NivelLog

_LINEA = "=" * 78


def _fmt_error(e: ErrorPipeline) -> List[str]:
    out = [f"    etapa    : {e.etapa}"]
    if e.nodo:     out.append(f"    nodo     : {e.nodo}")
    if e.metodo:   out.append(f"    método   : {e.metodo}")
    out.append(f"    qué falló: {e.mensaje}")
    if e.contrato: out.append(f"    contrato : {e.contrato}")
    return out


def redactar(res: ResultadoEjecucion, nombre_pipeline: str, ruta_imagen: Optional[Path | str],
             archivos: Iterable[Path] = ()) -> str:
    L: List[str] = [_LINEA, f"LOG DE PIPELINE '{nombre_pipeline}'",
                    f"imagen : {ruta_imagen}", f"modo   : {res.modo.value}",
                    f"fecha  : {datetime.now().isoformat(timespec='seconds')}", _LINEA, ""]

    L.append("1) VERIFICACIÓN DEL DAG")
    L.append(f"   {len(res.grafo.nodos)} nodos · {len(res.grafo.aristas)} aristas · "
             f"splits: {res.grafo.splits() or '—'} · merges: {res.grafo.merges() or '—'}")
    if not res.diagnosticos:
        L.append("   [OK] el DAG es ejecutable: sin errores ni avisos")
    for d in res.diagnosticos:
        etiqueta = "ERROR" if d.severidad is Severidad.ERROR else "AVISO"
        L.append(f"   [{etiqueta}] {d.mensaje}")
        if d.nodo:     L.append(f"            nodo    : {d.nodo}")
        if d.contrato: L.append(f"            contrato: {d.contrato}")
    L.append("")

    L.append("2) EJECUCIÓN")
    avisos_vistos: set = set()   # la bitácora viaja heredada por los descendientes: cada aviso se muestra UNA vez
    if not res.ejecutado:
        L.append("   [NO EJECUTADO] modo estricto: el pipeline no validó, no se ejecutó ningún nodo.")
    for n in res.orden or list(res.cajas):
        caja = res.cajas.get(n)
        if caja is None:
            continue
        nodo = res.grafo.nodos[n]
        if caja.es_ok():
            L.append(f"   [OK]    {n}  ({nodo.clave_metodo})")
        else:
            L.append(f"   [ERROR] {n}  ({nodo.clave_metodo})")
            L.extend("  " + l for l in _fmt_error(caja.error))     # type: ignore[attr-defined]
        for ev in caja.bitacora:
            if ev.nivel is NivelLog.WARN and ev.mensaje not in avisos_vistos:
                avisos_vistos.add(ev.mensaje)
                L.append(f"           aviso: {ev.mensaje}")
    L.append("")

    if archivos:
        L.append("3) ARCHIVOS PRODUCIDOS")
        L.extend(f"   {a}" for a in archivos)
        L.append("")

    errores = res.errores()
    L.append(_LINEA)
    L.append("RESULTADO: OK" if res.ok() else f"RESULTADO: CON ERRORES ({len(errores)})")
    L.append(_LINEA)
    return "\n".join(L) + "\n"


def redactar_error_lectura(e: ErrorPipeline, nombre_pipeline: str, ruta_imagen) -> str:
    return "\n".join([_LINEA, f"LOG DE PIPELINE '{nombre_pipeline}'", f"imagen : {ruta_imagen}", _LINEA, "",
                      "[ERROR] no se pudo leer la imagen", *_fmt_error(e), "", "RESULTADO: CON ERRORES (1)"]) + "\n"
