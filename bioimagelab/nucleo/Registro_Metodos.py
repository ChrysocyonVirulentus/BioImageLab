"""
Registro_Metodos.py — El catálogo de funciones agnósticas y su metadato de contrato.

ROL
    Reemplaza a gestorLab/Registro_Metodos.py + los 8 controladores por métodos. Cada clase
    de `metodos/` se registra con `@registrar_en("dominio")` (igual que antes: las funciones
    NO cambian) y el registro INFIERE por introspección, sin tocar la clase:

        - puertos de entrada : qué datos fluyen hacia el método (img, mascara, datos, ...)
        - tipo de salida     : IMAGEN / MASCARA / TABLA
        - parámetros         : los de __init__ (lo que se escribe bajo `params:` en el YAML)
        - resumen            : primera línea del docstring (lo que muestra el CLI)

    Con ese metadato el motor construye, valida y ejecuta cualquier método con UN SOLO
    Aplicador genérico, y el CLI/web pueden listar y documentar el catálogo sin importar
    cada clase a mano.

SE CONECTA CON
    - metodos/**            → cada clase decorada se auto-registra al importarse.
    - motor/Aplicador.py    → pide (dominio, nombre) → clase + puertos + salida.
    - motor/Validacion.py   → usa los puertos para comprobar contratos entre nodos.
    - cli/Trie_Prefijos.py  → se alimenta de `registro_metodos.todos()` para autocompletar.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from bioimagelab.nucleo.Tipos_Dato import TipoDato

# ---------------------------------------------------------------------
# Convención de nombres de parámetros de __call__ → tipo de dato del puerto.
# (Se puede forzar por clase con @registrar_en(..., puertos={...}, salida=...)).
# ---------------------------------------------------------------------
_PUERTO_POR_NOMBRE: Dict[str, TipoDato] = {
    "img": TipoDato.IMAGEN, "img_procesada": TipoDato.IMAGEN, "marcador": TipoDato.IMAGEN,
    "mascara": TipoDato.MASCARA, "img_segmentada": TipoDato.MASCARA,
    "semillas": TipoDato.MASCARA, "marcadores": TipoDato.MASCARA, "marcadores_manual": TipoDato.MASCARA,
    "datos": TipoDato.TABLA,
    "ms": TipoDato.MULTIESCALA, "ms_b": TipoDato.MULTIESCALA,     # descomposiciones multiescala (nucleo/Multiescala.py)
}


# Parámetros obligatorios de __call__ que son ARRAYS y por ahora no tienen origen en el DAG
# (haría falta una segunda imagen de entrada, p. ej. la PSF de una deconvolución).
_NO_EXPRESABLES_EN_YAML = {"psf"}

# Parámetros de __call__ que el MOTOR inyecta (no se escriben en el YAML): el estilo de los gráficos.
_PARAMS_INYECTADOS = {"estetica"}


@dataclass(frozen=True)
class Puerto:
    nombre:    str
    tipo:      TipoDato
    requerido: bool = True


@dataclass(frozen=True)
class ParametroInit:
    nombre:  str
    default: Any = inspect.Parameter.empty

    @property
    def requerido(self) -> bool:
        return self.default is inspect.Parameter.empty


@dataclass(frozen=True)
class MetadatosMetodo:
    dominio:    str
    nombre:     str
    clase:      type
    puertos:    Tuple[Puerto, ...]
    salida:     TipoDato
    parametros: Tuple[ParametroInit, ...]
    opciones_llamada: Tuple[ParametroInit, ...]
    resumen:    str
    doc:        str
    ejecutable: bool = True
    motivo_no_ejecutable: str = ""
    entrada_nativa: bool = False   # el método exige el dtype original (uint8/uint16): no castear a float64
    # Valores PROVISORIOS de parámetros obligatorios: permiten ejecutar el método en cualquier DAG sin que el usuario
    # los indique; usarlos genera un AVISO en el log (ver motor/Aplicador.py y motor/Validacion.py).
    defaults_provisorios: Mapping[str, Any] = field(default_factory=dict)
    aplicacion_por_defecto: Optional[str] = None   # estrategia si el YAML no indica `tipo_aplicacion` (p. ej. 'global' para métodos que necesitan el volumen)
    entradas_distintas: bool = False   # sus puertos de imagen deben venir de nodos distintos (p. ej. fusión de dos imágenes)

    @property
    def clave(self) -> str:
        return f"{self.dominio}/{self.nombre}"


def _inferir(dominio: str, clase: type, puertos_forzados: Optional[Dict[str, TipoDato]],
             salida_forzada: Optional[TipoDato], entrada_nativa: bool = False,
             no_ejecutable: str = "", defaults_provisorios: Optional[Mapping[str, Any]] = None,
             entradas_distintas: bool = False, aplicacion_por_defecto: Optional[str] = None) -> MetadatosMetodo:
    nombre = getattr(clase, "nombre", clase.__name__)
    doc = inspect.getdoc(clase) or ""
    resumen = next((l.strip() for l in doc.splitlines() if l.strip()), "(sin documentación)")

    # parámetros de __init__
    params: List[ParametroInit] = []
    try:
        for p in list(inspect.signature(clase.__init__).parameters.values())[1:]:
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            params.append(ParametroInit(p.name, p.default))
    except (TypeError, ValueError):
        pass

    # puertos de __call__
    puertos: List[Puerto] = []
    opciones: List[ParametroInit] = []   # parámetros de __call__ que NO son flujo de datos
    desconocidos: List[str] = []
    ret = ""
    llamada = getattr(clase, "__call__", None)
    if llamada is None or llamada is type.__call__:
        return MetadatosMetodo(dominio, nombre, clase, (), salida_forzada or TipoDato.TABLA, tuple(params), (),
                               resumen, doc, False, "la clase no define __call__ (API fit/predict sin adaptador todavía)")
    sig = inspect.signature(llamada)
    ret = str(sig.return_annotation) if sig.return_annotation is not inspect.Signature.empty else ""
    for p in list(sig.parameters.values())[1:]:
        tipo = (puertos_forzados or {}).get(p.name) or _PUERTO_POR_NOMBRE.get(p.name)
        req = p.default is inspect.Parameter.empty
        if tipo is not None:
            puertos.append(Puerto(p.name, tipo, req))
        elif p.name in _PARAMS_INYECTADOS:
            continue
        elif p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            # Opción de llamada (modo, angulo, por_region...): se escribe bajo `params:` en el YAML.
            opciones.append(ParametroInit(p.name, p.default))
            if req and p.name in _NO_EXPRESABLES_EN_YAML:
                desconocidos.append(p.name)

    if salida_forzada is not None:
        salida = salida_forzada
    elif dominio == "segmentacion":
        salida = TipoDato.MASCARA
    elif dominio == "graficos":
        salida = TipoDato.FIGURA
    elif dominio == "cuantificacion" or "DataFrame" in ret:
        salida = TipoDato.TABLA
    else:
        salida = TipoDato.IMAGEN

    ejecutable, motivo = True, ""
    if no_ejecutable:           # declarado a mano en @registrar_en(..., no_ejecutable="motivo")
        ejecutable, motivo = False, no_ejecutable
    if desconocidos:
        ejecutable = False
        motivo = f"requiere entradas tipo array sin origen en el DAG todavía: {desconocidos}"
    if not puertos:
        ejecutable, motivo = False, "no se pudo inferir ningún puerto de entrada"
    return MetadatosMetodo(dominio, nombre, clase, tuple(puertos), salida, tuple(params), tuple(opciones),
                           resumen, doc, ejecutable, motivo, entrada_nativa, dict(defaults_provisorios or {}), aplicacion_por_defecto, entradas_distintas)


class ErrorRegistro(KeyError):
    """Método o dominio inexistente / ambiguo (el mensaje incluye sugerencias)."""


class RegistroMetodos:
    """Singleton ligero: dominio → nombre → MetadatosMetodo."""

    def __init__(self):
        self._tabla: Dict[str, Dict[str, MetadatosMetodo]] = {}
        self.fallos_importacion: Dict[str, str] = {}

    # --- alta ---------------------------------------------------------
    def registrar(self, dominio: str, clase: type, puertos=None, salida=None, entrada_nativa: bool = False,
                  no_ejecutable: str = "", defaults_provisorios=None, entradas_distintas: bool = False,
                  aplicacion_por_defecto: Optional[str] = None) -> type:
        meta = _inferir(dominio, clase, puertos, salida, entrada_nativa, no_ejecutable, defaults_provisorios, entradas_distintas,
                        aplicacion_por_defecto)
        self._tabla.setdefault(dominio, {})[meta.nombre] = meta
        return clase

    # --- consulta -----------------------------------------------------
    def dominios(self) -> List[str]:
        return sorted(self._tabla)

    def listar(self, dominio: Optional[str] = None) -> List[MetadatosMetodo]:
        doms = [dominio] if dominio else self.dominios()
        return [m for d in doms for m in sorted(self._tabla.get(d, {}).values(), key=lambda m: m.nombre)]

    def todos(self) -> List[MetadatosMetodo]:
        return self.listar()

    def metadatos(self, dominio: str, nombre: str) -> MetadatosMetodo:
        try:
            return self._tabla[dominio][nombre]
        except KeyError:
            raise ErrorRegistro(self._mensaje_no_encontrado(dominio, nombre)) from None

    def obtener(self, dominio: str, nombre: str) -> type:
        """Compatibilidad con la API anterior: devuelve la clase."""
        return self.metadatos(dominio, nombre).clase

    def resolver(self, nombre: str, dominio: Optional[str] = None) -> MetadatosMetodo:
        """Busca por nombre; si no se da dominio, exige que el nombre sea único en todo el catálogo."""
        if dominio:
            return self.metadatos(dominio, nombre)
        candidatos = [m for m in self.todos() if m.nombre == nombre]
        if len(candidatos) == 1:
            return candidatos[0]
        if not candidatos:
            raise ErrorRegistro(self._mensaje_no_encontrado("*", nombre))
        raise ErrorRegistro(f"Método '{nombre}' ambiguo; indicá `dominio:` entre "
                            f"{[m.dominio for m in candidatos]}")

    def _mensaje_no_encontrado(self, dominio: str, nombre: str) -> str:
        import difflib
        if dominio != "*" and dominio not in self._tabla:
            sug = difflib.get_close_matches(dominio, self.dominios(), n=3)
            return f"Dominio '{dominio}' inexistente. ¿Quisiste decir {sug or self.dominios()}?"
        nombres = [m.nombre for m in self.listar(None if dominio == "*" else dominio)]
        sug = [n for n in nombres if n.startswith(nombre)][:5] or difflib.get_close_matches(nombre, nombres, n=3)
        return f"Método '{nombre}' inexistente en '{dominio}'. ¿Quisiste decir {sug}?" if sug \
            else f"Método '{nombre}' inexistente en '{dominio}'."


registro_metodos = RegistroMetodos()


def registrar_en(dominio: str, *, puertos: Optional[Dict[str, TipoDato]] = None,
                 salida: Optional[TipoDato] = None, entrada_nativa: bool = False, no_ejecutable: str = "",
                 defaults_provisorios: Optional[Mapping[str, Any]] = None, entradas_distintas: bool = False,
                 aplicacion_por_defecto: Optional[str] = None):
    """
    Decorador de clase. Uso idéntico al anterior:

        @registrar_en("filtracion")
        class Gaussiano: ...

    Los kwargs opcionales fuerzan lo que la inferencia no acierta; `entrada_nativa=True` marca los métodos
    que exigen uint8/uint16 (CLAHE, ecualización) para que el Aplicador no los castee a float64;
    `no_ejecutable="motivo"` los deja en el catálogo pero fuera de los pipelines (el validador explica por qué);
    `defaults_provisorios={"sigma": 1.0}` da un valor de reserva a parámetros OBLIGATORIOS para que el método corra en
    cualquier DAG (con un aviso en el log: el usuario debe ajustarlo); `entradas_distintas=True` exige que sus
    puertos de imagen vengan de nodos distintos (fusiones); `aplicacion_por_defecto="global"` hace que el método reciba el
    volumen [T,Z,Y,X] completo cuando el YAML no indica `tipo_aplicacion` (correcciones que necesitan contexto entre cortes).
    """
    def _dec(clase: type) -> type:
        return registro_metodos.registrar(dominio, clase, puertos, salida, entrada_nativa, no_ejecutable,
                                          defaults_provisorios, entradas_distintas, aplicacion_por_defecto)
    return _dec


def cargar_metodos() -> RegistroMetodos:
    """
    Importa todos los módulos de `bioimagelab.metodos` para que se auto-registren.
    Un módulo roto NO tira abajo el catálogo: se anota en `fallos_importacion` y el CLI lo informa.
    """
    import bioimagelab.metodos as pkg
    for info in pkgutil.walk_packages(pkg.__path__, prefix=pkg.__name__ + "."):
        if info.name in registro_metodos.fallos_importacion:
            continue
        try:
            importlib.import_module(info.name)
        except Exception as e:  # noqa: BLE001  (frontera de plugins)
            registro_metodos.fallos_importacion[info.name] = f"{type(e).__name__}: {e}"
    return registro_metodos
