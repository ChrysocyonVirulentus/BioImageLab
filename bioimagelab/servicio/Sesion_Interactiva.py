"""
Sesion_Interactiva.py — Modo TIEMPO REAL: el usuario construye y ejecuta el pipeline paso a paso.

ROL
    No se conoce la estructura final: cada `agregar(paso)` (1) añade el paso a la especificación,
    (2) recompila el DAG, (3) lo valida y (4) ejecuta SOLO lo nuevo (las cajas ya calculadas se reusan
    por huella de Merkle: si no cambió un nodo ni sus ancestros, no se recalcula).

        - Si el paso falla (contrato roto o error de ejecución) se DESCARTA y se informa: el YAML
          de la sesión contiene únicamente pasos que ya se ejecutaron bien.
        - `deshacer()` quita el último paso; `cambiar_param()` re-ejecuta lo afectado.
        - `yaml()` / `guardar()` entregan el pipeline compatible con el modo estricto/suave, listo
          para compartir y reutilizar en batch.

SE CONECTA CON
    - especificacion/ (PipelineSpec, Constructor, Yaml_Pipeline), motor/Ejecutor.py (cache por huella),
      servicio/Servicio_Pipeline.py (registro y compilación).
    - cli/Aplicacion_Cli.py (REPL `construir`) y, a futuro, la web (un endpoint por operación).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

from bioimagelab.especificacion.Especificacion_Pipeline import BloqueSpec, PasoSpec, PipelineSpec
from bioimagelab.especificacion.Yaml_Pipeline import escribir_yaml
from bioimagelab.motor.Ejecutor import ResultadoEjecucion
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.nucleo.Either_Result import ErrorPipeline, Resultado
from bioimagelab.nucleo.Tipos_Dato import BioImagenData
from bioimagelab.servicio.Servicio_Pipeline import ServicioPipeline


class SesionInteractiva:
    def __init__(self, servicio: ServicioPipeline, imagen: BioImagenData, nombre: str = "sesion"):
        self.servicio = servicio
        self.imagen = imagen
        self.spec = PipelineSpec(nombre=nombre, modo=ModoEjecucion.TIEMPO_REAL)
        self._cache: Dict[str, Resultado] = {}
        self.ultimo: Optional[ResultadoEjecucion] = None

    # ---- operaciones ------------------------------------------------------
    def _probar(self, candidata: PipelineSpec) -> ResultadoEjecucion:
        grafo, _ = self.servicio.compilar(candidata)
        return self.servicio._ejecutor.ejecutar(grafo, self.imagen, ModoEjecucion.ESTRICTO, self._cache)

    def agregar(self, paso: PasoSpec, etiqueta: str = "pipeline") -> List[ErrorPipeline]:
        """Devuelve [] si el paso se aceptó; si no, la lista de errores (y el paso se descarta)."""
        candidata = self.spec.con_paso(paso, etiqueta)
        res = self._probar(candidata)
        if not res.ok():
            return res.errores() or [ErrorPipeline(etapa="sesion", mensaje="el paso no pudo ejecutarse")]
        self.spec, self.ultimo = candidata, res
        return []

    def deshacer(self) -> bool:
        if not self.spec.etapas:
            return False
        self.spec = self.spec.sin_ultimo_paso()
        self.ultimo = self._probar(self.spec) if self.spec.etapas else None
        return True

    def cambiar_param(self, nodo: str, clave: str, valor) -> List[ErrorPipeline]:
        """Modifica un parámetro de un paso ya existente (por id de nodo) y re-ejecuta lo afectado."""
        grafo, _ = self.servicio.compilar(self.spec)
        if nodo not in grafo.nodos:
            return [ErrorPipeline(etapa="sesion", mensaje=f"nodo '{nodo}' inexistente (hay: {list(grafo.nodos)})")]
        n = grafo.nodos[nodo]
        etapas, hecho = [], False
        for el in self.spec.etapas:
            if isinstance(el, BloqueSpec) and not hecho:
                pasos = []
                for p in el.pasos:
                    if not hecho and p.metodo == n.metodo and dict(p.params) == dict(n.params) and p.canal == n.canal:
                        p, hecho = replace(p, params={**p.params, clave: valor}), True
                    pasos.append(p)
                el = replace(el, pasos=tuple(pasos))
            etapas.append(el)
        candidata = replace(self.spec, etapas=tuple(etapas))
        res = self._probar(candidata)
        if not res.ok():
            return res.errores()
        self.spec, self.ultimo = candidata, res
        return []

    # ---- salida -------------------------------------------------------------
    def yaml(self) -> str:
        return escribir_yaml(self.spec)

    def guardar(self, ruta: str | Path) -> Path:
        escribir_yaml(self.spec, ruta)
        return Path(ruta)

    def resumen(self) -> str:
        grafo, _ = self.servicio.compilar(self.spec)
        return grafo.resumen()
