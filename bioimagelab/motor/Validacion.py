"""
Validacion.py — ¿Este grafo es un DAG ejecutable? Verificación estática (sin datos).

ROL
    Antes de tocar una sola imagen se comprueba:
      1. que el grafo sea acíclico (DAG);
      2. que cada método exista y sea ejecutable;
      3. que los `params:` sean válidos (nombres conocidos, obligatorios presentes);
      4. que cada puerto de cada nodo tenga origen y que el TIPO del origen sea compatible
         (el "contrato": un cuantificador exige MASCARA, no IMAGEN);
      5. avisos: ramas sin salida útil, estrategia de aplicación inválida.

    Devuelve una lista de `Diagnostico`; no lanza. El modo ESTRICTO aborta si hay alguno ERROR;
    el modo SUAVE los informa y sigue. Cada diagnóstico se convierte luego en un Err para el log.txt.

SE CONECTA CON
    - motor/Grafo_Pipeline.py, nucleo/Registro_Metodos.py, nucleo/Tipos_Dato.py (es_compatible).
    - motor/Ejecutor.py → decide según el modo qué hacer con los diagnósticos.
    - servicio/Bitacora.py → los vuelca al log.txt.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List

from bioimagelab.motor.Estrategias_Aplicacion import Aplicacion
from bioimagelab.motor.Grafo_Pipeline import GrafoPipeline, TipoNodo
from bioimagelab.nucleo.Either_Result import ErrorPipeline
from bioimagelab.nucleo.Registro_Metodos import ErrorRegistro, RegistroMetodos
from bioimagelab.nucleo.Tipos_Dato import TipoDato, es_compatible


class Severidad(Enum):
    ERROR = "error"
    WARN  = "warn"


@dataclass(frozen=True)
class Diagnostico:
    severidad: Severidad
    nodo:      str
    mensaje:   str
    contrato:  str = ""
    metodo:    str = ""

    def a_error(self) -> ErrorPipeline:
        return ErrorPipeline(etapa="compilacion", mensaje=self.mensaje, nodo=self.nodo,
                             contrato=self.contrato, metodo=self.metodo)


def validar(grafo: GrafoPipeline, registro: RegistroMetodos) -> List[Diagnostico]:
    d: List[Diagnostico] = []
    E, W = Severidad.ERROR, Severidad.WARN

    for nodo_, msg, contrato in grafo.errores_estructurales:
        d.append(Diagnostico(E, nodo_, msg, contrato))

    topo = grafo.orden_topologico()
    if topo.es_err():
        e = topo.error  # type: ignore[attr-defined]
        d.append(Diagnostico(E, "", e.mensaje, e.contrato))

    for id_, n in grafo.nodos.items():
        if n.tipo is TipoNodo.ENTRADA:
            continue
        if n.error_compilacion:
            d.append(Diagnostico(E, id_, n.error_compilacion, "el método debe existir en el registro", n.clave_metodo))
            continue
        try:
            meta = registro.metadatos(n.dominio, n.metodo)
        except ErrorRegistro as e:
            d.append(Diagnostico(E, id_, str(e), "el método debe existir en el registro", n.clave_metodo))
            continue
        if not meta.ejecutable:
            d.append(Diagnostico(E, id_, f"'{meta.clave}' no es ejecutable en un pipeline: {meta.motivo_no_ejecutable}",
                                 "el método debe poder ejecutarse sobre el DAG", meta.clave))
        # --- params ---
        validos = {p.nombre: p for p in (*meta.parametros, *meta.opciones_llamada)}
        reservados = {"estilo"} if meta.salida is TipoDato.FIGURA else set()   # estilo propio de un gráfico
        for k in n.params:
            if k not in validos and k not in reservados:
                d.append(Diagnostico(E, id_, f"parámetro desconocido '{k}' en '{meta.clave}'. Válidos: {sorted(validos | dict.fromkeys(reservados))}",
                                     "los params deben existir en __init__ o __call__", meta.clave))
        for nombre, p in validos.items():
            if p.requerido and nombre not in n.params:
                if nombre in meta.defaults_provisorios:         # corre con un valor provisorio + aviso
                    d.append(Diagnostico(W, id_, f"'{meta.clave}': no se indicó '{nombre}' y se usará el valor PROVISORIO "
                                                 f"{meta.defaults_provisorios[nombre]!r}. Ajústelo en params: según su imagen.",
                                         "parámetro obligatorio sin valor: se aplica un valor provisorio", meta.clave))
                else:
                    d.append(Diagnostico(E, id_, f"falta el parámetro obligatorio '{nombre}' de '{meta.clave}'",
                                         "todo parámetro sin valor por defecto debe indicarse en params:", meta.clave))
        # --- aplicación ---
        if n.aplicacion is not None:
            try:
                Aplicacion.desde_texto(n.aplicacion)
            except ValueError as e:
                d.append(Diagnostico(E, id_, str(e), "tipo_aplicacion válido", meta.clave))
        # --- contratos de puertos ---
        entradas = {a.puerto: a for a in grafo.entradas_de(id_)}
        for p in meta.puertos:
            a = entradas.get(p.nombre)
            if a is None:
                if p.requerido:
                    d.append(Diagnostico(E, id_, f"el puerto '{p.nombre}' de '{meta.clave}' espera {p.tipo.value.upper()} "
                                                 f"y ningún nodo anterior lo produce",
                                         f"puerto '{p.nombre}' requiere {p.tipo.value.upper()}", meta.clave))
                continue
            origen = grafo.nodos[a.origen]
            if origen.salida is None:
                continue   # origen irresoluble: ya está reportado en su propio nodo
            if not es_compatible(p.tipo, origen.salida):
                d.append(Diagnostico(E, id_, f"el puerto '{p.nombre}' espera {p.tipo.value.upper()} pero '{a.origen}' "
                                             f"entrega {origen.salida.value.upper()}",
                                     f"puerto '{p.nombre}' requiere {p.tipo.value.upper()}, recibió {origen.salida.value.upper()}",
                                     meta.clave))
        if meta.entradas_distintas:
            por_origen: Dict[str, List[str]] = {}
            for puerto_, ar in entradas.items():
                por_origen.setdefault(ar.origen, []).append(puerto_)
            for origen_, puertos_ in por_origen.items():
                if len(puertos_) > 1:
                    d.append(Diagnostico(E, id_, f"los puertos {puertos_} de '{meta.clave}' vienen del mismo nodo '{origen_}': "
                                                 f"el método combina dos imágenes distintas. Indique la segunda con `entradas: {{{puertos_[-1]}: <anchor>}}`",
                                         "las entradas de imagen deben provenir de nodos distintos", meta.clave))
        extra = set(entradas) - {p.nombre for p in meta.puertos}
        for e_ in sorted(extra):
            d.append(Diagnostico(E, id_, f"'{meta.clave}' no tiene un puerto '{e_}' (puertos: {[p.nombre for p in meta.puertos]})",
                                 "las entradas: del YAML deben nombrar puertos del método", meta.clave))

    # --- avisos: ramas muertas (nodos IMAGEN/MASCARA sin consumidores que no son el último) ---
    consumidos = {a.origen for a in grafo.aristas}
    finales = [n for n in grafo.nodos if n not in consumidos]
    for n in finales:
        nodo = grafo.nodos[n]
        if nodo.tipo is TipoNodo.METODO and nodo.salida is TipoDato.MULTIESCALA:
            d.append(Diagnostico(W, n, f"'{n}' produce una descomposición multiescala que nadie reconstruye ni mide: su "
                                       f"resultado NO vuelve al pipeline. Agregue un paso `reconstruir` (o uno de estadísticos)",
                                 "toda descomposición multiescala debe terminar en `reconstruir` o en una TABLA", nodo.clave_metodo))
        if nodo.tipo is TipoNodo.METODO and nodo.salida in (TipoDato.MASCARA,) and len(finales) > 1:
            d.append(Diagnostico(W, n, f"'{n}' produce una MASCARA que nadie consume (rama sin salida)",
                                 "toda rama debería terminar en una TABLA o FIGURA", nodo.clave_metodo))
    if not any(grafo.nodos[n].salida is TipoDato.TABLA for n in grafo.nodos):
        d.append(Diagnostico(W, "", "el pipeline no produce ninguna TABLA: no se persistirá ningún csv/tsv",
                             "se recomienda terminar en una cuantificación"))
    return d
