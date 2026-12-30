"""
Servicio_Pipeline.py — LA fachada. CLI y web son clientes finos de esta clase.

ROL
    Reúne todo el recorrido en operaciones de alto nivel, devolviendo siempre objetos serializables o
    Resultados (nunca imprime, nunca llama a sys.exit): por eso sirve igual para una terminal, un
    notebook o una API HTTP.

        catalogo()/documentar()   → qué funciones hay y cómo se usan
        graficar(tabla, tipo)     → un gráfico a partir de una tabla .tsv/.csv YA persistida (sin re-ejecutar nada)
        compilar(spec)            → DAG + diagnósticos (sin ejecutar)
        ejecutar(spec, imagen)    → una imagen: lee, ejecuta según el modo, persiste tablas, escribe log.txt
        ejecutar_batch(spec, ..)  → muchas imágenes; una que falla NO frena a las demás

    Persistencia por imagen:   <salida>/<pipeline>/<imagen>/
                                   <nodo>.tsv|csv     ← cada TABLA producida (lo más importante)
                                   <nodo>.png|jpg|svg ← figuras de los nodos de gráficos (formato y dpi a elección)
                                   qc_pasos_N.png + qc_pasos.tsv ← control de calidad visual (si se activó)
                                   pipeline.yaml      ← el pipeline exacto usado (reproducible)
                                   log.txt            ← qué falló, en qué etapa, qué contrato se rompió

SE CONECTA CON
    - todas las capas: nucleo/, motor/, especificacion/, entrada_salida/.
    - servicio/Batch_Paralelo.py → procesa varias imágenes a la vez.
    - cli/Aplicacion_Cli.py y api/Esqueleto_Api.py (los clientes).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from bioimagelab.entrada_salida.Escritores import guardar_figura, guardar_tabla
from bioimagelab.entrada_salida.Tablas import leer_tabla
from bioimagelab.estetica.Estilo_Grafico import EstiloGrafico
from bioimagelab.estetica.Registro_Estilos import Referencia, cargar_estilo
from bioimagelab.entrada_salida.Lectores import leer_imagen
from bioimagelab.especificacion.Constructor import Constructor
from bioimagelab.especificacion.Especificacion_Pipeline import PipelineSpec
from bioimagelab.especificacion.Yaml_Pipeline import escribir_yaml
from bioimagelab.motor.Ejecutor import Ejecutor, ResultadoEjecucion
from bioimagelab.motor.Grafo_Pipeline import GrafoPipeline
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.motor.Validacion import Diagnostico, validar
from bioimagelab.nucleo.Either_Result import Err, ErrorPipeline, Ok, Resultado, intentar
from bioimagelab.nucleo.Registro_Metodos import MetadatosMetodo, RegistroMetodos, cargar_metodos
from bioimagelab.nucleo.Tipos_Dato import TipoDato
from bioimagelab.servicio import Bitacora
from bioimagelab.servicio.Batch_Paralelo import ejecutar_en_paralelo
from bioimagelab.servicio.Control_Calidad import ConfigQC, generar_qc, guardar_qc


@dataclass
class ResultadoImagen:
    """Resultado de procesar UNA imagen (serializable con `a_dict`)."""
    ruta:       Path
    ok:         bool
    errores:    List[ErrorPipeline] = field(default_factory=list)
    tablas:     List[Path] = field(default_factory=list)
    figuras:    List[Path] = field(default_factory=list)
    qc:         List[Path] = field(default_factory=list)
    log:        Optional[Path] = None
    ejecucion:  Optional[ResultadoEjecucion] = None

    def a_dict(self) -> dict:
        return {"imagen": str(self.ruta), "ok": self.ok, "tablas": [str(t) for t in self.tablas],
                "figuras": [str(f) for f in self.figuras], "qc": [str(q) for q in self.qc],
                "log": str(self.log) if self.log else None,
                "errores": [{"etapa": e.etapa, "nodo": e.nodo, "metodo": e.metodo,
                             "mensaje": e.mensaje, "contrato": e.contrato} for e in self.errores]}


class ServicioPipeline:
    def __init__(self, registro: Optional[RegistroMetodos] = None, dir_salida: str | Path = "salida",
                 formato_tabla: str = "tsv", estilo: Referencia = None,
                 formatos_figura: Sequence[str] = ("png",), dpi_figura: Optional[int] = None):
        self.registro = registro or cargar_metodos()
        self.dir_salida = Path(dir_salida)
        self.formato_tabla = formato_tabla
        self.estilo = estilo                        # estilo por defecto de las figuras (preset, ruta o dict)
        self.formatos_figura = tuple(formatos_figura)
        self.dpi_figura = dpi_figura                # None = el dpi del estilo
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
    def _estilo_y_figuras(self, spec: PipelineSpec, estilo: Referencia, formatos, dpi) -> Tuple[EstiloGrafico, Tuple[str, ...], Optional[int]]:
        """Resuelve estilo, formatos y dpi de las figuras. Prioridad: argumento > YAML (`estilo:`, `figuras:`) > servicio."""
        est = cargar_estilo(estilo or spec.extras.get("estilo") or self.estilo).unwrap()
        fig = spec.extras.get("figuras") or {}
        fmts = tuple(formatos or fig.get("formatos") or self.formatos_figura)
        return est, fmts, dpi or fig.get("dpi") or self.dpi_figura

    def ejecutar(self, spec: PipelineSpec, ruta_imagen: str | Path, modo: Optional[ModoEjecucion] = None,
                 dir_salida: Optional[str | Path] = None, estilo: Referencia = None,
                 formatos_figura: Optional[Sequence[str]] = None, dpi: Optional[int] = None,
                 qc: Any = None) -> ResultadoImagen:
        """`qc`: True / dict / ConfigQC para generar el control de calidad visual (por defecto: lo que diga el YAML)."""
        modo = modo or spec.modo
        est, formatos, dpi = self._estilo_y_figuras(spec, estilo, formatos_figura, dpi)
        cfg_qc = qc if isinstance(qc, ConfigQC) else ConfigQC.desde_dict(spec.extras.get("qc") if qc is None else qc)
        ruta = Path(ruta_imagen)
        destino = Path(dir_salida or self.dir_salida) / spec.nombre / ruta.stem
        destino.mkdir(parents=True, exist_ok=True)
        escribir_yaml(spec, destino / "pipeline.yaml")

        leida = leer_imagen(ruta)
        if leida.es_err():
            e = leida.error                                                 # type: ignore[attr-defined]
            log = destino / "log.txt"
            log.write_text(Bitacora.redactar_error_lectura(e, spec.nombre, ruta), encoding="utf-8")
            return ResultadoImagen(ruta, False, [e], [], [], [], log)

        grafo, _ = self.compilar(spec)
        res = self._ejecutor.ejecutar(grafo, leida.unwrap(), modo, estilo=est)
        tablas: List[Path] = []
        for nodo, df in res.tablas().items():                               # cada DataFrame se persiste
            tablas.append(guardar_tabla(df, destino / nodo, self.formato_tabla))
        figuras = self._guardar_figuras(res, destino, formatos, dpi or est.layout.dpi)
        archivos_qc: List[Path] = []
        if cfg_qc.activar and res.ejecutado:
            r_qc = generar_qc(res, cfg_qc, est)
            if r_qc.es_ok():
                archivos_qc = guardar_qc(r_qc.unwrap(), destino, formatos, dpi or est.layout.dpi, self.formato_tabla)
            else:
                res.cajas["control_calidad"] = r_qc                          # el fallo del QC queda en el log
        log = destino / "log.txt"
        log.write_text(Bitacora.redactar(res, spec.nombre, ruta, [*tablas, *figuras, *archivos_qc]), encoding="utf-8")
        return ResultadoImagen(ruta, res.ok(), res.errores(), tablas, figuras, archivos_qc, log, res)

    @staticmethod
    def _guardar_figuras(res, destino: Path, formatos, dpi: int) -> List[Path]:
        import matplotlib.pyplot as plt
        out: List[Path] = []
        for nodo, fig in res.figuras().items():
            out += guardar_figura(fig, destino / nodo, formatos, dpi)
            plt.close(fig)
        return out

    def _ejecutar_y_soltar(self, spec, ruta, modo, dir_salida):
        """Procesa una imagen y suelta lo pesado: las tablas y figuras ya estan en disco."""
        res = self.ejecutar(spec, ruta, modo, dir_salida)
        res.ejecucion = None
        return res

    def ejecutar_batch(self, spec: PipelineSpec, imagenes: Iterable[str | Path], modo: Optional[ModoEjecucion] = None,
                       dir_salida: Optional[str | Path] = None, procesos: int = 1,
                       umbral_s: float = 8.0) -> List[ResultadoImagen]:
        """
        Semántica de batch (la mónada List): cada imagen es independiente; se acumulan TODOS los resultados.

        `procesos`: cuántas imágenes a la vez (1 = de a una). La primera se procesa sola y se mide cuánto tarda:
        si a las demás les faltan menos de `umbral_s` segundos, siguen de a una (arrancar procesos costaría más).
        Las que se procesan en paralelo vuelven con `ejecucion` en None.
        """
        imagenes = list(imagenes)
        sin_repetir = len({Path(r).stem for r in imagenes}) == len(imagenes)   # mismo nombre = misma carpeta de salida
        if procesos <= 1 or len(imagenes) < 3 or not sin_repetir:
            return [self._ejecutar_y_soltar(spec, r, modo, dir_salida) for r in imagenes]

        inicio = time.perf_counter()
        primera = self._ejecutar_y_soltar(spec, imagenes[0], modo, dir_salida)
        falta = (time.perf_counter() - inicio) * (len(imagenes) - 1)
        if falta < umbral_s:
            return [primera] + [self._ejecutar_y_soltar(spec, r, modo, dir_salida) for r in imagenes[1:]]

        config = {"dir_salida": self.dir_salida, "formato_tabla": self.formato_tabla, "estilo": self.estilo,
                  "formatos_figura": self.formatos_figura, "dpi_figura": self.dpi_figura}
        return [primera] + ejecutar_en_paralelo(config, spec, imagenes[1:], modo, dir_salida, procesos)

    # ---- gráficos a posteriori ---------------------------------------------------------
    def graficar(self, tabla: str | Path | Any, tipo: str, params: Optional[Dict[str, Any]] = None,
                 estilo: Referencia = None, formatos: Optional[Sequence[str]] = None, dpi: Optional[int] = None,
                 dir_salida: Optional[str | Path] = None, nombre: Optional[str] = None) -> Resultado[List[Path], ErrorPipeline]:
        """
        Grafica una TABLA ya persistida (.tsv/.csv) o un DataFrame con un método del dominio `graficos`, sin
        re-ejecutar ningún pipeline. Es la misma función que usa un nodo de gráfico dentro del DAG.

            tabla   : ruta a .tsv/.csv (o DataFrame)
            tipo    : nombre del gráfico (histograma_intensidad, boxplot_canales, scatter_features...)
            params  : parámetros del gráfico (columna, bins, x, y, hue...)
            estilo  : preset / ruta .json / dict {base:..., overrides} / EstiloGrafico
            formatos: png, jpg, svg, pdf (uno o varios);  dpi: resolución de los rasterizados
        """
        import pandas as pd
        from bioimagelab.motor.Aplicador import crear_operador
        try:
            meta = self.registro.metadatos("graficos", tipo)
        except Exception as e:                                            # ErrorRegistro: trae sugerencias
            return Err(ErrorPipeline(etapa="graficar", mensaje=str(e), contrato="el gráfico debe existir en el dominio `graficos`"))
        if meta.puertos[0].tipo is not TipoDato.TABLA:
            return Err(ErrorPipeline(etapa="graficar", metodo=meta.clave,
                                     mensaje=f"'{tipo}' grafica imágenes, no tablas: úselo dentro de un pipeline",
                                     contrato="`graficar` solo admite gráficos de TABLA"))
        if isinstance(tabla, pd.DataFrame):
            df, origen = tabla, Path(nombre or "tabla")
        else:
            leida = leer_tabla(tabla)
            if leida.es_err():
                return Err(leida.error)                                   # type: ignore[attr-defined]
            df, origen = leida.unwrap(), Path(tabla)
        est = cargar_estilo(estilo or self.estilo)
        if est.es_err():
            return Err(est.error)                                         # type: ignore[attr-defined]
        est = est.unwrap()
        r = crear_operador(meta, nodo=meta.nombre, params=params or {}, estilo=est)({meta.puertos[0].nombre: df})
        if r.es_err():
            return Err(r.error)                                           # type: ignore[attr-defined]
        destino = Path(dir_salida) if dir_salida else origen.parent
        base = destino / f"{nombre or origen.stem}__{meta.nombre}"
        import matplotlib.pyplot as plt
        fig = r.unwrap()
        try:
            return Ok(guardar_figura(fig, base, tuple(formatos or self.formatos_figura), dpi or self.dpi_figura or est.layout.dpi))
        except (ValueError, OSError) as e:
            return Err(ErrorPipeline(etapa="graficar", metodo=meta.clave, mensaje=str(e), causa=e))
        finally:
            plt.close(fig)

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