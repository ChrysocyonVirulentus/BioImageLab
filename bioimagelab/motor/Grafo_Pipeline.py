"""
Grafo_Pipeline.py — El DAG: nodos, aristas y las consultas estructurales sobre él.

ROL
    Estructura de datos pura (sin ejecución, sin I/O). Un pipeline compilado ES un `GrafoPipeline`.

        Nodo   : una operación (ENTRADA o MÉTODO) con su contrato resuelto (puertos y tipo de salida).
        Arista : "la salida de `origen` alimenta el puerto `puerto` de `destino`".

    SPLIT y MERGE no son nodos especiales: salen de la topología.
        split = un nodo cuya salida alimenta a más de una arista   (`splits()`)
        merge = un nodo con más de un puerto alimentado            (`merges()`)
    Por eso el usuario casi nunca los pide: el constructor los infiere de los puertos del método
    (p. ej. un cuantificador necesita MASCARA e IMAGEN → es un merge).

SE CONECTA CON
    - especificacion/Constructor.py → arma el grafo desde un PipelineSpec.
    - motor/Validacion.py           → recorre el grafo comprobando que sea un DAG ejecutable.
    - motor/Ejecutor.py             → lo recorre en orden topológico ejecutando cada nodo.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Tuple

from bioimagelab.nucleo.Either_Result import ErrorPipeline, Err, Ok, Resultado
from bioimagelab.nucleo.Registro_Metodos import Puerto
from bioimagelab.nucleo.Tipos_Dato import TipoDato


class TipoNodo(Enum):
    ENTRADA = "entrada"   # inyecta la imagen leída
    METODO  = "metodo"    # aplica una función del registro


@dataclass(frozen=True)
class Nodo:
    """
    Una operación del DAG. `puertos` y `salida` son None si el método no pudo resolverse al compilar
    (modo suave: el nodo existe, queda marcado con `error_compilacion` y ejecutarlo da Err).
    """
    id:       str
    tipo:     TipoNodo
    dominio:  str = ""
    metodo:   str = ""
    params:   Mapping[str, Any] = field(default_factory=dict)
    canal:    Any = 0                      # int | lista | None (= todos)
    aplicacion: Optional[str] = None       # tipo_aplicacion del YAML
    etapa:    str = ""                     # etiqueta del bloque YAML (preprocesamiento, filtracion...)
    puertos:  Optional[Tuple[Puerto, ...]] = None
    salida:   Optional[TipoDato] = TipoDato.IMAGEN
    error_compilacion: str = ""
    anchor:   Optional[str] = None

    @property
    def clave_metodo(self) -> str:
        return f"{self.dominio}/{self.metodo}" if self.metodo else self.id

    def definicion(self) -> dict:
        """Lo que define el resultado del nodo (sin el id): base de la huella para cachear."""
        return {"d": self.dominio, "m": self.metodo, "p": dict(self.params), "c": self.canal, "a": self.aplicacion}


@dataclass(frozen=True)
class Arista:
    origen:  str
    destino: str
    puerto:  str            # nombre del puerto de destino ("img", "img_segmentada", ...)


class GrafoPipeline:
    """DAG mutable durante la construcción; se trata como inmutable una vez compilado."""

    def __init__(self, nombre: str = "pipeline"):
        self.nombre = nombre
        self.nodos: Dict[str, Nodo] = {}
        self.aristas: List[Arista] = []
        self.merges_declarados: List[Tuple[str, str, str]] = []   # (nombre, nodo_imagen, nodo_mascara) del YAML
        # Problemas detectados al CONSTRUIR (checkpoint inexistente, merge mal tipado...): (nodo, mensaje, contrato)
        self.errores_estructurales: List[Tuple[str, str, str]] = []

    # ---- construcción ------------------------------------------------
    def agregar_nodo(self, nodo: Nodo) -> None:
        if nodo.id in self.nodos:
            raise ValueError(f"nodo duplicado: '{nodo.id}'")
        self.nodos[nodo.id] = nodo

    def conectar(self, origen: str, destino: str, puerto: str) -> None:
        self.aristas.append(Arista(origen, destino, puerto))

    # ---- consultas ---------------------------------------------------
    def entradas_de(self, id_: str) -> List[Arista]:
        return [a for a in self.aristas if a.destino == id_]

    def salidas_de(self, id_: str) -> List[Arista]:
        return [a for a in self.aristas if a.origen == id_]

    def splits(self) -> List[str]:
        """Nodos cuya salida alimenta a ≥2 destinos distintos (bifurcaciones)."""
        return [n for n in self.nodos if len({a.destino for a in self.salidas_de(n)}) > 1]

    def merges(self) -> List[str]:
        """Nodos que reciben datos por ≥2 puertos (uniones)."""
        return [n for n in self.nodos if len(self.entradas_de(n)) > 1]

    def ancestros(self, id_: str) -> set:
        vistos: set = set()
        pila = [a.origen for a in self.entradas_de(id_)]
        while pila:
            n = pila.pop()
            if n not in vistos:
                vistos.add(n)
                pila.extend(a.origen for a in self.entradas_de(n))
        return vistos

    def orden_topologico(self) -> Resultado[List[str], ErrorPipeline]:
        """Algoritmo de Kahn. Si hay un ciclo, el Err nombra los nodos que lo forman (no es un DAG)."""
        grado = {n: 0 for n in self.nodos}
        for a in self.aristas:
            if a.origen in grado and a.destino in grado:
                grado[a.destino] += 1
        cola = sorted(n for n, g in grado.items() if g == 0)
        orden: List[str] = []
        while cola:
            n = cola.pop(0)
            orden.append(n)
            for a in self.salidas_de(n):
                if a.destino in grado:
                    grado[a.destino] -= 1
                    if grado[a.destino] == 0:
                        cola.append(a.destino)
        if len(orden) != len(self.nodos):
            ciclo = sorted(set(self.nodos) - set(orden))
            return Err(ErrorPipeline(etapa="compilacion", mensaje=f"el grafo tiene un ciclo; nodos involucrados: {ciclo}",
                                     contrato="el pipeline debe ser un grafo dirigido acíclico (DAG)"))
        return Ok(orden)

    def huella(self, id_: str, _memo: Optional[Dict[str, str]] = None) -> str:
        """
        Hash de Merkle del nodo: depende de su definición Y de la huella de sus ancestros directos.
        Si cambia un parámetro aguas arriba, cambian las huellas de todos los descendientes.
        Es lo que permite al modo tiempo real re-ejecutar solo lo afectado.
        """
        memo = _memo if _memo is not None else {}
        if id_ in memo:
            return memo[id_]
        n = self.nodos[id_]
        padres = sorted((a.puerto, self.huella(a.origen, memo)) for a in self.entradas_de(id_))
        h = hashlib.sha1(json.dumps([n.definicion(), padres], sort_keys=True, default=str).encode()).hexdigest()[:16]
        memo[id_] = h
        return h

    def resumen(self) -> str:
        """Texto legible del DAG (para el CLI y la bitácora)."""
        lineas = [f"Pipeline '{self.nombre}': {len(self.nodos)} nodos, {len(self.aristas)} aristas, "
                  f"{len(self.splits())} split(s), {len(self.merges())} merge(s)"]
        for n, nodo in self.nodos.items():
            ins = ", ".join(f"{a.puerto}←{a.origen}" for a in self.entradas_de(n)) or "—"
            sal = nodo.salida.value if nodo.salida else "?"
            lineas.append(f"  [{n}] {nodo.clave_metodo} → {sal}   entradas: {ins}")
        return "\n".join(lineas)
