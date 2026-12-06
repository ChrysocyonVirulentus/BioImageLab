"""
Ejecutor.py — Recorre el DAG en orden topológico ejecutando cada nodo dentro de una caja Either.

ROL
    Para cada nodo: junta las cajas de sus padres con `combinar` (si algún padre es Err, el nodo
    NO se ejecuta y hereda el fallo con la lista de dependencias rotas) y, si todas son Ok, llama al
    operador del Aplicador. El resultado de CADA nodo queda en `ResultadoEjecucion.cajas[id]`:
    de ahí salen las tablas a persistir y el log.txt.

    Comportamiento por modo (ver motor/Modos.py):
        ESTRICTO → si la validación estática tiene algún ERROR no se ejecuta ningún nodo.
        SUAVE    → los nodos con errores de validación quedan como Err; el resto corre.
        (TIEMPO_REAL lo maneja servicio/Sesion_Interactiva.py reutilizando `ejecutar` + `cache`.)

    `cache` (opcional) mapea huella-de-nodo → Resultado: si la huella no cambió, el nodo no se
    recalcula. Es lo que hace barato el modo paso a paso.

SE CONECTA CON
    - motor/Validacion.py, motor/Aplicador.py, motor/Grafo_Pipeline.py, nucleo/Either_Result.py.
    - servicio/Servicio_Pipeline.py → lo invoca por imagen (y en batch, una vez por imagen).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from bioimagelab.motor.Aplicador import crear_operador
from bioimagelab.motor.Grafo_Pipeline import GrafoPipeline, TipoNodo
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.motor.Validacion import Diagnostico, Severidad, validar
from bioimagelab.nucleo.Either_Result import (Err, ErrorPipeline, LogEvento, NivelLog, Ok, Resultado, combinar)
from bioimagelab.nucleo.Registro_Metodos import RegistroMetodos
from bioimagelab.nucleo.Tipos_Dato import BioImagenData, TipoDato


@dataclass
class ResultadoEjecucion:
    """Todo lo que pasó al ejecutar un pipeline sobre UNA imagen."""
    grafo:         GrafoPipeline
    modo:          ModoEjecucion
    diagnosticos:  List[Diagnostico]
    cajas:         Dict[str, Resultado] = field(default_factory=dict)
    orden:         List[str] = field(default_factory=list)
    ejecutado:     bool = False          # False = el modo estricto abortó antes de ejecutar

    def tablas(self) -> Dict[str, pd.DataFrame]:
        """Los DataFrames producidos (lo más importante: se persisten en csv/tsv)."""
        return {n: c.unwrap() for n, c in self.cajas.items()
                if c.es_ok() and isinstance(c.unwrap(), pd.DataFrame)}

    def errores(self) -> List[ErrorPipeline]:
        errs = [d.a_error() for d in self.diagnosticos if d.severidad is Severidad.ERROR]
        vistos = {(e.nodo, e.mensaje) for e in errs}
        for c in self.cajas.values():
            if c.es_err() and (c.error.nodo, c.error.mensaje) not in vistos:  # type: ignore[attr-defined]
                errs.append(c.error)  # type: ignore[attr-defined]
        return errs

    def figuras(self) -> Dict[str, Any]:
        """Las figuras de matplotlib producidas por nodos de gráficos (se persisten con el estilo elegido)."""
        return {n: c.unwrap() for n, c in self.cajas.items() if c.es_ok() and hasattr(c.unwrap(), "savefig")}

    def ok(self) -> bool:
        return self.ejecutado and not self.errores()


class Ejecutor:
    def __init__(self, registro: RegistroMetodos):
        self.registro = registro

    def ejecutar(self, grafo: GrafoPipeline, imagen: BioImagenData, modo: ModoEjecucion = ModoEjecucion.SUAVE,
                 cache: Optional[Dict[str, Resultado]] = None, estilo: Optional[Any] = None) -> ResultadoEjecucion:
        diags = validar(grafo, self.registro)
        res = ResultadoEjecucion(grafo, modo, diags)
        errores_por_nodo: Dict[str, List[Diagnostico]] = {}
        for d in diags:
            if d.severidad is Severidad.ERROR and d.nodo:
                errores_por_nodo.setdefault(d.nodo, []).append(d)
        hay_errores = any(d.severidad is Severidad.ERROR for d in diags)

        if modo is ModoEjecucion.ESTRICTO and hay_errores:
            for n, ds in errores_por_nodo.items():      # no se ejecuta nada; se registra qué contrato se rompió
                res.cajas[n] = Err(ds[0].a_error())
            return res

        topo = grafo.orden_topologico()
        if topo.es_err():                                # ciclo: no hay orden posible, ni en modo suave
            return res
        res.orden = topo.unwrap()
        memo: Dict[str, str] = {}
        for id_ in res.orden:
            nodo = grafo.nodos[id_]
            if nodo.tipo is TipoNodo.ENTRADA:
                res.cajas[id_] = Ok(imagen, (LogEvento("entrada", f"imagen '{imagen.ruta_origen}' cargada "
                                                                  f"{imagen.dims.shape}"),))
                continue
            if id_ in errores_por_nodo:
                res.cajas[id_] = Err(errores_por_nodo[id_][0].a_error())
                continue
            h = grafo.huella(id_, memo)
            if cache is not None and h in cache:
                res.cajas[id_] = cache[h]
                continue
            res.cajas[id_] = self._ejecutar_nodo(grafo, id_, res.cajas, estilo)
            if cache is not None and res.cajas[id_].es_ok():
                cache[h] = res.cajas[id_]
        res.ejecutado = True
        return res

    def _ejecutar_nodo(self, grafo: GrafoPipeline, id_: str, cajas: Dict[str, Resultado], estilo: Optional[Any] = None) -> Resultado:
        nodo = grafo.nodos[id_]
        meta = self.registro.metadatos(nodo.dominio, nodo.metodo)
        operador = crear_operador(meta, nodo=id_, params=nodo.params, canal=nodo.canal, aplicacion=nodo.aplicacion,
                                   estilo=estilo)
        entradas = {a.puerto: cajas[a.origen] for a in grafo.entradas_de(id_)}
        return combinar(entradas, lambda **kw: operador(kw), nodo=id_, etapa="ejecucion")
