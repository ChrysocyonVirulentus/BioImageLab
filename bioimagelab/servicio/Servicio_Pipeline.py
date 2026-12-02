"""
Servicio_Pipeline.py — LA fachada. CLI y web son clientes finos de esta clase.

ROL
    Reúne todo el recorrido en operaciones de alto nivel, devolviendo siempre objetos serializables o
    Resultados (nunca imprime, nunca llama a sys.exit): por eso sirve igual para una terminal, un
    notebook o una API HTTP.

        catalogo()/documentar()   → qué funciones hay y cómo se usan
        compilar(spec)            → DAG + diagnósticos (sin ejecutar)
        ejecutar(spec, imagen)    → una imagen: lee, ejecuta según el modo, persiste tablas, escribe log.txt
        ejecutar_batch(spec, ..)  → muchas imágenes; una que falla NO frena a las demás

    Persistencia por imagen:   <salida>/<pipeline>/<imagen>/
                                   <nodo>.tsv|csv     ← cada TABLA producida (lo más importante)
                                   pipeline.yaml      ← el pipeline exacto usado (reproducible)
                                   log.txt            ← qué falló, en qué etapa, qué contrato se rompió

SE CONECTA CON
    - todas las capas: nucleo/, motor/, especificacion/, entrada_salida/.
    - cli/Aplicacion_Cli.py y api/Esqueleto_Api.py (los clientes).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from bioimagelab.entrada_salida.Escritores import guardar_tabla
from bioimagelab.entrada_salida.Lectores import leer_imagen
from bioimagelab.especificacion.Constructor import Constructor
from bioimagelab.especificacion.Especificacion_Pipeline import PipelineSpec
from bioimagelab.especificacion.Yaml_Pipeline import escribir_yaml
from bioimagelab.motor.Ejecutor import Ejecutor, ResultadoEjecucion
from bioimagelab.motor.Grafo_Pipeline import GrafoPipeline
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.motor.Validacion import Diagnostico, validar
from bioimagelab.nucleo.Either_Result import ErrorPipeline
from bioimagelab.nucleo.Registro_Metodos import MetadatosMetodo, RegistroMetodos, cargar_metodos
from bioimagelab.servicio import Bitacora


@dataclass
class ResultadoImagen:
    """Resultado de procesar UNA imagen (serializable con `a_dict`)."""
    ruta:       Path
    ok:         bool
    errores:    List[ErrorPipeline] = field(default_factory=list)
    tablas:     List[Path] = field(default_factory=list)
    log:        Optional[Path] = None
    ejecucion:  Optional[ResultadoEjecucion] = None

    def a_dict(self) -> dict:
        return {"imagen": str(self.ruta), "ok": self.ok, "tablas": [str(t) for t in self.tablas],
                "log": str(self.log) if self.log else None,
                "errores": [{"etapa": e.etapa, "nodo": e.nodo, "metodo": e.metodo,
                             "mensaje": e.mensaje, "contrato": e.contrato} for e in self.errores]}


class ServicioPipeline:
    def __init__(self, registro: Optional[RegistroMetodos] = None, dir_salida: str | Path = "salida",
                 formato_tabla: str = "tsv"):
        self.registro = registro or cargar_metodos()
        self.dir_salida = Path(dir_salida)
        self.formato_tabla = formato_tabla
        self._ejecutor = Ejecutor(self.registro)

    # ---- catálogo -------------------------------------------------------
    def catalogo(self, dominio: Optional[str] = None) -> List[MetadatosMetodo]:
        return self.registro.listar(dominio)

    def documentar(self, nombre: str, dominio: Optional[str] = None) -> MetadatosMetodo:
        return self.registro.resolver(nombre, dominio)

    # ---- compilación ----------------------------------------------------
    def compilar(self, spec: PipelineSpec) -> Tuple[GrafoPipeline, List[Diagnostico]]:
        grafo = Constructor(self.registro).construir(spec)
        return grafo, validar(grafo, self.registro)

    # ---- ejecución ------------------------------------------------------
    def ejecutar(self, spec: PipelineSpec, ruta_imagen: str | Path, modo: Optional[ModoEjecucion] = None,
                 dir_salida: Optional[str | Path] = None) -> ResultadoImagen:
        modo = modo or spec.modo
        ruta = Path(ruta_imagen)
        destino = Path(dir_salida or self.dir_salida) / spec.nombre / ruta.stem
        destino.mkdir(parents=True, exist_ok=True)
        escribir_yaml(spec, destino / "pipeline.yaml")

        leida = leer_imagen(ruta)
        if leida.es_err():
            e = leida.error                                                 # type: ignore[attr-defined]
            log = destino / "log.txt"
            log.write_text(Bitacora.redactar_error_lectura(e, spec.nombre, ruta), encoding="utf-8")
            return ResultadoImagen(ruta, False, [e], [], log)

        grafo, _ = self.compilar(spec)
        res = self._ejecutor.ejecutar(grafo, leida.unwrap(), modo)
        tablas: List[Path] = []
        for nodo, df in res.tablas().items():                               # cada DataFrame se persiste
            tablas.append(guardar_tabla(df, destino / nodo, self.formato_tabla))
        log = destino / "log.txt"
        log.write_text(Bitacora.redactar(res, spec.nombre, ruta, tablas), encoding="utf-8")
        return ResultadoImagen(ruta, res.ok(), res.errores(), tablas, log, res)

    def ejecutar_batch(self, spec: PipelineSpec, imagenes: Iterable[str | Path], modo: Optional[ModoEjecucion] = None,
                       dir_salida: Optional[str | Path] = None) -> List[ResultadoImagen]:
        """Semántica de batch (la mónada List): cada imagen es independiente; se acumulan TODOS los resultados."""
        return [self.ejecutar(spec, r, modo, dir_salida) for r in imagenes]

    @staticmethod
    def leer_lista_imagenes(archivo: str | Path, base: Optional[str | Path] = None) -> List[Path]:
        """Archivo de texto con una imagen por línea (# comentarios y líneas vacías se ignoran)."""
        archivo = Path(archivo)
        base = Path(base) if base else archivo.parent
        rutas = []
        for linea in archivo.read_text(encoding="utf-8").splitlines():
            linea = linea.split("#", 1)[0].strip()
            if linea:
                p = Path(linea)
                rutas.append(p if p.is_absolute() else base / p)
        return rutas
