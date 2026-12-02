"""
Constructor.py — PipelineSpec → GrafoPipeline (el "compilador").

ROL
    Recorre la especificación y arma el DAG. Es donde se INFIEREN los split y merge: cada método declara
    sus puertos (img, mascara, img_segmentada, ...) y el constructor los cablea con el productor más
    reciente de ese TIPO en la rama actual (el "entorno"):

        entorno = { IMAGEN: nodo, MASCARA: nodo, TABLA: nodo }       (por rama)

        - un método que produce MASCARA no reemplaza a la IMAGEN principal  → la imagen sigue disponible
          para otro consumidor: eso es un SPLIT implícito.
        - un método con dos puertos (mascara + imagen) toma cada uno del entorno → eso es un MERGE implícito.

    Un `split:` explícito del YAML copia el entorno de un checkpoint y trabaja en una rama aparte; un
    `merge:` explícito reenlaza imagen y máscara a checkpoints concretos. `entradas:` en un paso permite
    cablear a mano un puerto.

    NUNCA lanza: lo que no se puede resolver (método inexistente, checkpoint desconocido) queda anotado
    en el grafo y lo informa la validación — así el modo SUAVE puede compilar igual.

SE CONECTA CON
    - especificacion/Especificacion_Pipeline.py (entrada), motor/Grafo_Pipeline.py (salida),
      nucleo/Registro_Metodos.py (resuelve cada método y sus puertos).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from bioimagelab.especificacion.Especificacion_Pipeline import (BloqueSpec, ElementoSpec, MergeSpec, PasoSpec,
                                                                  PipelineSpec, SplitSpec)
from bioimagelab.motor.Grafo_Pipeline import GrafoPipeline, Nodo, TipoNodo
from bioimagelab.nucleo.Registro_Metodos import ErrorRegistro, RegistroMetodos
from bioimagelab.nucleo.Tipos_Dato import TipoDato, es_compatible

Entorno = Dict[TipoDato, str]   # tipo de dato → id del nodo que lo produjo más recientemente


@dataclass
class _Estado:
    """Posición actual en una rama: su entorno y el último nodo creado."""
    env:    Entorno
    ultimo: str


class Constructor:
    def __init__(self, registro: RegistroMetodos):
        self.registro = registro
        self._g = GrafoPipeline()
        self._checkpoints: Dict[str, Tuple[str, Entorno]] = {}

    # ---------------------------------------------------------------
    def construir(self, spec: PipelineSpec) -> GrafoPipeline:
        self._g = GrafoPipeline(spec.nombre)
        self._checkpoints = {}
        self._g.agregar_nodo(Nodo("entrada", TipoNodo.ENTRADA, salida=TipoDato.IMAGEN))
        estado = _Estado({TipoDato.IMAGEN: "entrada"}, "entrada")
        self._checkpoints["entrada"] = ("entrada", dict(estado.env))
        for el in spec.etapas:
            estado = self._elemento(el, estado)
        return self._g

    # ---------------------------------------------------------------
    def _elemento(self, el: ElementoSpec, estado: _Estado) -> _Estado:
        if isinstance(el, BloqueSpec):
            for paso in el.pasos:
                estado = self._paso(paso, estado, el.etiqueta)
            self._checkpoints[el.etiqueta] = (estado.ultimo, dict(estado.env))
            return estado
        if isinstance(el, SplitSpec):
            return self._split(el, estado)
        return self._merge(el, estado)

    def _split(self, sp: SplitSpec, estado: _Estado) -> _Estado:
        base = sp.desde or estado.ultimo
        if base not in self._checkpoints:
            self._g.errores_estructurales.append((sp.nombre, f"el split '{sp.nombre}' parte de un checkpoint "
                                                              f"inexistente: '{base}'",
                                                  f"`desde:` debe nombrar un anchor o bloque previo "
                                                  f"(disponibles: {sorted(self._checkpoints)})"))
            return estado
        nodo, env = self._checkpoints[base]
        rama = _Estado(dict(env), nodo)
        for el in sp.etapas:
            rama = self._elemento(el, rama)
        self._checkpoints[sp.nombre] = (rama.ultimo, dict(rama.env))
        return estado                      # el split no avanza la rama principal

    def _merge(self, m: MergeSpec, estado: _Estado) -> _Estado:
        faltan = [n for n in (m.imagen, m.mascara) if n not in self._checkpoints]
        if faltan:
            self._g.errores_estructurales.append((m.nombre, f"el merge '{m.nombre}' referencia checkpoints "
                                                            f"inexistentes: {faltan}",
                                                  f"imagen: y mascara: deben nombrar anchors previos "
                                                  f"(disponibles: {sorted(self._checkpoints)})"))
            return estado
        n_img, n_mask = self._checkpoints[m.imagen][0], self._checkpoints[m.mascara][0]
        for nombre, nodo, esperado in (("imagen", n_img, TipoDato.IMAGEN), ("mascara", n_mask, TipoDato.MASCARA)):
            salida = self._g.nodos[nodo].salida
            if salida is not None and not es_compatible(esperado, salida):
                self._g.errores_estructurales.append((m.nombre, f"merge '{m.nombre}': '{nombre}' apunta a '{nodo}' que "
                                                                f"entrega {salida.value.upper()}",
                                                      f"merge.{nombre} requiere {esperado.value.upper()}"))
        self._g.merges_declarados.append((m.nombre, n_img, n_mask))
        env = {TipoDato.IMAGEN: n_img, TipoDato.MASCARA: n_mask}
        self._checkpoints[m.nombre] = (n_mask, dict(env))
        return _Estado(env, estado.ultimo)

    # ---------------------------------------------------------------
    def _id_unico(self, base: str) -> str:
        if base not in self._g.nodos:
            return base
        i = 2
        while f"{base}_{i}" in self._g.nodos:
            i += 1
        return f"{base}_{i}"

    def _paso(self, p: PasoSpec, estado: _Estado, etiqueta: str) -> _Estado:
        meta, error = None, ""
        try:
            meta = self.registro.resolver(p.metodo, p.dominio)
        except ErrorRegistro as e:
            error = str(e)
        dominio = meta.dominio if meta else (p.dominio or "")
        id_ = self._id_unico(p.nombre or f"{dominio}_{p.metodo}".strip("_"))
        nodo = Nodo(id_, TipoNodo.METODO, dominio, meta.nombre if meta else p.metodo, dict(p.params), p.canal,
                    p.tipo_aplicacion, etiqueta, meta.puertos if meta else None,
                    meta.salida if meta else None, error, p.anchor)
        self._g.agregar_nodo(nodo)

        if meta:
            for puerto in meta.puertos:
                origen = self._origen(p, puerto.nombre, puerto.tipo, estado)
                if origen:
                    self._g.conectar(origen, id_, puerto.nombre)
            for k in p.entradas:   # puertos inexistentes: la validación lo reporta
                if k not in {pt.nombre for pt in meta.puertos}:
                    origen = self._resolver_ref(p.entradas[k], estado)
                    if origen:
                        self._g.conectar(origen, id_, k)

        env = dict(estado.env)
        salida = nodo.salida or TipoDato.IMAGEN      # irresoluble: se asume IMAGEN para que la cadena siga
        env[salida] = id_
        nuevo = _Estado(env, id_)
        if p.anchor:
            self._checkpoints[p.anchor] = (id_, dict(env))
        return nuevo

    def _origen(self, p: PasoSpec, puerto: str, tipo: TipoDato, estado: _Estado) -> Optional[str]:
        if puerto in p.entradas:
            return self._resolver_ref(p.entradas[puerto], estado)
        return estado.env.get(tipo)

    def _resolver_ref(self, ref: str, estado: _Estado) -> Optional[str]:
        if ref in self._checkpoints:
            return self._checkpoints[ref][0]
        if ref in self._g.nodos:
            return ref
        self._g.errores_estructurales.append((ref, f"entradas: referencia desconocida '{ref}'",
                                              f"debe ser un anchor, bloque o nodo previo ({sorted(self._checkpoints)})"))
        return None
