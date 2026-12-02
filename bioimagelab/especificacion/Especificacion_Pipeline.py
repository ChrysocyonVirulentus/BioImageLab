"""
Especificacion_Pipeline.py — La DESCRIPCIÓN declarativa de un pipeline (lo que dice el YAML).

ROL
    Dataclasses inmutables, sin lógica de ejecución. Son el punto de encuentro de las tres formas de
    definir un pipeline, que producen exactamente el mismo objeto:

        YAML escrito a mano ──┐
        CLI interactivo ──────┼──▶  PipelineSpec  ──▶  Constructor  ──▶  GrafoPipeline  ──▶  Ejecutor
        formulario web ───────┘          ▲
                                         └── Yaml_Pipeline.escribir_yaml(spec)  (el YAML sale de acá,
                                             por eso un pipeline armado en el CLI es reutilizable)

SE CONECTA CON
    - especificacion/Yaml_Pipeline.py → (de)serializa a YAML.
    - especificacion/Constructor.py   → compila a GrafoPipeline.
    - servicio/Sesion_Interactiva.py  → va agregando PasoSpec en tiempo real.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from bioimagelab.motor.Modos import ModoEjecucion


@dataclass(frozen=True)
class PasoSpec:
    """
    Una operación pedida por el usuario.

        metodo          : nombre en el registro (obligatorio).
        dominio         : si se omite, se busca por nombre (debe ser único en el catálogo).
        canal           : int | lista de int | None (todos los canales).
        tipo_aplicacion : estrategia de recorrido (global, por_corte_z, por_timepoint, ...).
        params          : parámetros del método (__init__ y opciones de __call__).
        anchor          : nombre de checkpoint para referenciar este punto desde split/merge/entradas.
        nombre          : id del nodo (por defecto dominio_metodo, con sufijo si se repite).
        entradas        : cableado EXPLÍCITO {puerto: checkpoint o nodo}; sobreescribe el cableado
                          automático (uso avanzado, "bajo su riesgo").
    """
    metodo:          str
    dominio:         Optional[str] = None
    canal:           Union[int, Tuple[int, ...], None] = 0
    tipo_aplicacion: Optional[str] = None
    params:          Mapping[str, Any] = field(default_factory=dict)
    anchor:          Optional[str] = None
    nombre:          Optional[str] = None
    entradas:        Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BloqueSpec:
    """Un grupo de pasos con una etiqueta legible (preprocesamiento, filtracion, ...). La etiqueta es
    además un checkpoint automático: apunta al último nodo del bloque."""
    etiqueta: str
    pasos:    Tuple[PasoSpec, ...]


@dataclass(frozen=True)
class SplitSpec:
    """Rama paralela que parte del checkpoint `desde`. No avanza la rama principal."""
    nombre: str
    desde:  Optional[str]
    etapas: Tuple["ElementoSpec", ...]


@dataclass(frozen=True)
class MergeSpec:
    """Declaración EXPLÍCITA de unión imagen + máscara (opcional: los puertos ya la infieren)."""
    nombre:     str
    imagen:     str
    mascara:    str
    estrategia: str = "imagen_mascara"


ElementoSpec = Union[BloqueSpec, SplitSpec, MergeSpec]


@dataclass(frozen=True)
class PipelineSpec:
    nombre:  str = "pipeline"
    modo:    ModoEjecucion = ModoEjecucion.SUAVE
    etapas:  Tuple[ElementoSpec, ...] = ()
    # Claves del YAML que el motor no interpreta (ruta_imagen, ruta_log, modo_qc...) se preservan
    # para no perder información al re-escribir el YAML.
    extras:  Dict[str, Any] = field(default_factory=dict)

    def con_paso(self, paso: PasoSpec, etiqueta: str = "pipeline") -> "PipelineSpec":
        """Agrega un paso al final (en un bloque propio salvo que el último bloque tenga la misma etiqueta)."""
        etapas = list(self.etapas)
        if etapas and isinstance(etapas[-1], BloqueSpec) and etapas[-1].etiqueta == etiqueta:
            etapas[-1] = replace(etapas[-1], pasos=etapas[-1].pasos + (paso,))
        else:
            etapas.append(BloqueSpec(etiqueta, (paso,)))
        return replace(self, etapas=tuple(etapas))

    def sin_ultimo_paso(self) -> "PipelineSpec":
        etapas = list(self.etapas)
        while etapas:
            ult = etapas[-1]
            if isinstance(ult, BloqueSpec) and ult.pasos:
                nuevos = ult.pasos[:-1]
                if nuevos:
                    etapas[-1] = replace(ult, pasos=nuevos)
                else:
                    etapas.pop()
                break
            etapas.pop()
        return replace(self, etapas=tuple(etapas))
