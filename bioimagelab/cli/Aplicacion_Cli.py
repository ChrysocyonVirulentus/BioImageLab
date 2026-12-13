"""
Aplicacion_Cli.py — Línea de comandos `bioimagen`. Cliente FINO de servicio/Servicio_Pipeline.py.

ROL
    Solo traduce argumentos → llamadas al servicio y resultados → texto. No contiene lógica de
    negocio: la futura web consumirá las mismas funciones del servicio.

    bioimagen metodos [prefijo] [--dominio D]     lista el catálogo (usa el trie de prefijos)
    bioimagen ayuda <metodo>                      documentación básica: qué hace, puertos, parámetros
    bioimagen autocompletar <prefijo>             sugerencias (para integrarlo con el shell)
    bioimagen validar pipeline.yaml               ¿es un DAG ejecutable? (no ejecuta)
    bioimagen ejecutar pipeline.yaml --imagen X | --lista lista.txt [--modo estricto|suave]
                       [--qc] [--formato-figura png,svg] [--dpi 300] [--estilo matrix] [flags de estilo]
    bioimagen graficar tabla.tsv [...] --tipo histograma_intensidad [--param columna=area] [--estilo ...]
                       [--formato png,jpg,svg] [--dpi 300]       gráficos a partir de tablas YA persistidas
    bioimagen estilos [listar|mostrar|guardar|exportar]       presets, estilos propios (JSON) y exportación
                       a matplotlib/seaborn, ggplot (R), gnuplot y web (CSS/JS)
    bioimagen construir --imagen X [--guardar p.yaml]   modo TIEMPO REAL (REPL con Tab)

SE CONECTA CON
    - servicio/Servicio_Pipeline.py, servicio/Sesion_Interactiva.py, cli/Trie_Prefijos.py,
      especificacion/Yaml_Pipeline.py.
"""
from __future__ import annotations

import argparse
import shlex
import sys
import textwrap
from pathlib import Path
from typing import List, Optional

import yaml

from bioimagelab.cli.Trie_Prefijos import IndiceCatalogo
from bioimagelab.entrada_salida.Lectores import leer_imagen
from bioimagelab.estetica.Registro_Estilos import (EXTENSION_EXPORTACION, FORMATOS_EXPORTACION, cargar_estilo, exportar_estilo,
                                                    guardar_estilo, listar_estilos)
from bioimagelab.especificacion.Especificacion_Pipeline import PasoSpec
from bioimagelab.especificacion.Yaml_Pipeline import leer_yaml
from bioimagelab.motor.Modos import ModoEjecucion
from bioimagelab.motor.Validacion import Severidad
from bioimagelab.nucleo.Registro_Metodos import ErrorRegistro, MetadatosMetodo
from bioimagelab.servicio.Servicio_Pipeline import ServicioPipeline
from bioimagelab.servicio.Sesion_Interactiva import SesionInteractiva


# ---------------------------------------------------------------------
# Presentación
# ---------------------------------------------------------------------
def formatear_ayuda(m: MetadatosMetodo) -> str:
    L = [f"{m.clave}  →  {m.salida.value.upper()}", f"  {m.resumen}", ""]
    L.append("  Entradas (puertos del DAG):")
    L += [f"    - {p.nombre}: {p.tipo.value.upper()}{'' if p.requerido else '  (opcional)'}" for p in m.puertos] or ["    —"]
    ps = [*m.parametros, *m.opciones_llamada]
    L.append("  Parámetros (bajo `params:`):")
    for p in ps:
        if p.requerido and p.nombre in m.defaults_provisorios:
            L.append(f"    - {p.nombre}  (obligatorio; si no se indica en un pipeline se usa el valor provisorio "
                     f"{m.defaults_provisorios[p.nombre]!r} y se avisa en el log: ajústelo según su imagen)")
        else:
            L.append(f"    - {p.nombre}" + ("  (obligatorio)" if p.requerido else f" = {p.default!r}"))
    if not ps:
        L.append("    —")
    if not m.ejecutable:
        L.append(f"\n  ⚠ no ejecutable en pipelines todavía: {m.motivo_no_ejecutable}")
    return "\n".join(L)


def _parsear_paso(linea: str) -> PasoSpec:
    """`dominio/metodo canal=0 tipo_aplicacion=global radio=5` → PasoSpec (los valores se tipan con YAML)."""
    toks = shlex.split(linea)
    if not toks:
        raise ValueError("falta el método")
    ref, kv = toks[0], toks[1:]
    dominio, _, nombre = ref.rpartition("/")
    reservados = {"canal": 0, "tipo_aplicacion": None, "anchor": None, "nombre": None}
    campos, params = dict(reservados), {}
    for t in kv:
        if "=" not in t:
            raise ValueError(f"se esperaba clave=valor, recibido '{t}'")
        k, v = t.split("=", 1)
        val = yaml.safe_load(v)
        (campos if k in reservados else params)[k] = val
    return PasoSpec(metodo=nombre, dominio=dominio or None, params=params, **campos)


# ---------------------------------------------------------------------
# Flags de estilo (compartidos por ejecutar, graficar y estilos)
# ---------------------------------------------------------------------
_FLAGS_ESTILO = {            # flag → override de EstiloGrafico.con_overrides
    "--fuente": "fuente", "--tamano-titulo": "tamano_titulo", "--tamano-subtitulo": "tamano_subtitulo",
    "--tamano-ejes": "tamano_ejes", "--tamano-ticks": "tamano_ticks", "--tamano-leyenda": "tamano_leyenda",
    "--paleta": "paleta", "--fondo": "fondo", "--texto": "texto", "--cmap": "cmap", "--figsize": "figsize",
}


def _agregar_flags_estilo(sp) -> None:
    g = sp.add_argument_group("estilo de los gráficos")
    g.add_argument("--estilo", help="preset (ver `bioimagen estilos`), ruta a un .json de estilo")
    for flag in _FLAGS_ESTILO:
        g.add_argument(flag, help=f"override: {_FLAGS_ESTILO[flag]}")
    g.add_argument("--set", action="append", default=[], metavar="seccion.campo=valor",
                   help="override genérico (repetible), p. ej. --set fuentes.peso_titulo=normal")


def _estilo_desde_args(a):
    """Referencia de estilo para el servicio: None si no se pidió nada, o {base: ..., overrides}."""
    over = {clave: getattr(a, flag.lstrip("-").replace("-", "_")) for flag, clave in _FLAGS_ESTILO.items()
            if getattr(a, flag.lstrip("-").replace("-", "_"), None) is not None}
    for kv in getattr(a, "set", None) or []:
        k, _, v = kv.partition("=")
        over[k.strip()] = yaml.safe_load(v)
    if not over:
        return getattr(a, "estilo", None)
    return {"base": getattr(a, "estilo", None) or "base", **over}


def _lista_csv(texto):
    return [t.strip() for t in texto.split(",") if t.strip()] if texto else None


def _kv(pares):
    out = {}
    for par in pares or []:
        k, _, v = par.partition("=")
        out[k.strip()] = yaml.safe_load(v)
    return out


# ---------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------
def cmd_metodos(a, srv: ServicioPipeline, out) -> int:
    idx = IndiceCatalogo(srv.registro)
    ms = idx.metodos(a.prefijo)
    if a.dominio:
        ms = [m for m in ms if m.dominio == a.dominio]
    for m in ms:
        marca = " " if m.ejecutable else "✗"
        print(f"{marca} {m.clave:45s} {m.resumen[:70]}", file=out)
    print(f"\n{len(ms)} método(s). ✗ = aún sin adaptador para pipelines.", file=out)
    for k, v in srv.registro.fallos_importacion.items():
        print(f"aviso: módulo no cargado {k}: {v[:90]}", file=out)
    return 0


def cmd_ayuda(a, srv, out) -> int:
    try:
        print(formatear_ayuda(srv.documentar(a.metodo.rpartition("/")[2], a.metodo.rpartition("/")[0] or None)), file=out)
        return 0
    except ErrorRegistro as e:
        print(f"error: {e}", file=out)
        return 2


def cmd_autocompletar(a, srv, out) -> int:
    for s in IndiceCatalogo(srv.registro).completar(a.prefijo):
        print(s, file=out)
    return 0


def _cargar_spec(ruta, out):
    r = leer_yaml(ruta)
    if r.es_err():
        print(f"error de YAML: {r.error.mensaje}", file=out)   # type: ignore[attr-defined]
        return None
    return r.unwrap()


def cmd_validar(a, srv, out) -> int:
    spec = _cargar_spec(a.pipeline, out)
    if spec is None:
        return 2
    grafo, diags = srv.compilar(spec)
    print(grafo.resumen(), file=out)
    for d in diags:
        print(f"[{d.severidad.value.upper()}] {d.nodo or '-'}: {d.mensaje}" + (f"\n        contrato: {d.contrato}" if d.contrato else ""), file=out)
    errores = [d for d in diags if d.severidad is Severidad.ERROR]
    print("DAG ejecutable" if not errores else f"{len(errores)} error(es): el modo estricto no lo ejecutaría", file=out)
    return 0 if not errores else 1


def cmd_ejecutar(a, srv, out) -> int:
    spec = _cargar_spec(a.pipeline, out)
    if spec is None:
        return 2
    srv.dir_salida, srv.formato_tabla = Path(a.salida), a.formato
    modo = ModoEjecucion.desde_texto(a.modo) if a.modo else spec.modo
    if a.lista:
        imagenes = srv.leer_lista_imagenes(a.lista, a.dir_imagenes)
    else:
        imagenes = [a.imagen or spec.extras.get("ruta_imagen")]
    if not imagenes or imagenes[0] is None:
        print("error: indicá --imagen, --lista o `ruta_imagen:` en el YAML", file=out)
        return 2
    qc = None
    if a.qc:
        qc = {"activar": True, **({"canal": yaml.safe_load(a.qc_canal)} if a.qc_canal is not None else {}),
              "t": a.qc_t, "z": a.qc_z}
    estilo = _estilo_desde_args(a)
    res = [srv.ejecutar(spec, img, modo, estilo=estilo, formatos_figura=_lista_csv(a.formato_figura), dpi=a.dpi, qc=qc)
           for img in imagenes]
    for r in res:
        print(f"[{'OK ' if r.ok else 'ERR'}] {r.ruta.name}  → {r.log}", file=out)
        for e in r.errores[:3]:
            print(f"       {e.nodo or e.etapa}: {e.mensaje[:110]}", file=out)
        for ruta in [*r.figuras, *r.qc]:
            print(f"       + {ruta}", file=out)
    print(f"\n{sum(r.ok for r in res)}/{len(res)} imágenes sin errores", file=out)
    return 0 if all(r.ok for r in res) else 1


def cmd_graficar(a, srv, out) -> int:
    """Gráficos a partir de tablas YA persistidas: no re-ejecuta ningún pipeline."""
    params = _kv(a.param)
    if a.titulo:
        params["titulo"] = a.titulo
    estilo = _estilo_desde_args(a)
    codigo = 0
    for tabla in a.tablas:
        r = srv.graficar(tabla, a.tipo, params, estilo, _lista_csv(a.formato), a.dpi, a.salida)
        if r.es_ok():
            for ruta in r.unwrap():
                print(f"[OK ] {tabla} → {ruta}", file=out)
        else:
            e = r.error                                                     # type: ignore[attr-defined]
            print(f"[ERR] {tabla}: {e.mensaje}" + (f"\n      contrato: {e.contrato}" if e.contrato else ""), file=out)
            codigo = 1
    return codigo


def cmd_estilos(a, srv, out) -> int:
    accion = a.accion or "listar"
    if accion == "listar":
        for i in listar_estilos():
            print(f"{i.nombre:24s} [{i.origen:7s}] {i.descripcion}", file=out)
        return 0
    if accion == "mostrar":
        base = cargar_estilo(a.nombre)
    else:                                   # guardar / exportar: preset `nombre` + los flags de estilo como overrides
        ref = _estilo_desde_args(a)
        over = {k: v for k, v in ref.items() if k != "base"} if isinstance(ref, dict) else {}
        base = cargar_estilo({"base": a.nombre, **over})
    if base.es_err():
        print(f"error: {base.error.mensaje}", file=out)                     # type: ignore[attr-defined]
        return 2
    est = base.unwrap()
    if accion == "mostrar":
        print(est.a_json(), file=out)
    elif accion == "guardar":
        ruta = guardar_estilo(est, nombre=a.como or a.nombre, ruta=a.salida)
        print(f"estilo guardado en {ruta}", file=out)
    elif accion == "exportar":
        texto = exportar_estilo(est, a.a, a.terminal)
        if a.salida:
            from pathlib import Path as _P
            _P(a.salida).write_text(texto, encoding="utf-8")
            print(f"exportado a {a.salida}", file=out)
        else:
            print(texto, file=out)
    return 0


def cmd_construir(a, srv, out, entrada=input) -> int:
    """REPL de tiempo real: cada línea agrega un paso, lo ejecuta y muestra el resultado."""
    leida = leer_imagen(a.imagen)
    if leida.es_err():
        print(f"error: {leida.error.mensaje}", file=out)  # type: ignore[attr-defined]
        return 2
    img = leida.unwrap()
    ses = SesionInteractiva(srv, img, a.nombre)
    idx = IndiceCatalogo(srv.registro)
    _activar_tab(idx)
    print(f"Imagen {img.dims.shape} canales {list(img.canales)}. Comandos: <dominio/metodo> [k=v ...] · ver · deshacer · "
          f"ayuda <metodo> · yaml · guardar <ruta> · salir", file=out)
    while True:
        try:
            linea = entrada("bioimagen> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not linea:
            continue
        cmd, _, resto = linea.partition(" ")
        if cmd in ("salir", "exit", "q"):
            break
        elif cmd == "ver":
            print(ses.resumen(), file=out)
        elif cmd == "yaml":
            print(ses.yaml(), file=out)
        elif cmd == "deshacer":
            print("paso deshecho" if ses.deshacer() else "nada que deshacer", file=out)
        elif cmd == "guardar":
            print(f"guardado en {ses.guardar(resto.strip() or a.guardar or 'pipeline.yaml')}", file=out)
        elif cmd == "ayuda":
            print(f"→ {formatear_ayuda(srv.documentar(resto.rpartition('/')[2], resto.rpartition('/')[0] or None))}"
                  if resto else "uso: ayuda <metodo>", file=out)
        else:
            try:
                errs = ses.agregar(_parsear_paso(linea))
            except (ValueError, ErrorRegistro) as e:
                print(f"error: {e}", file=out)
                continue
            if errs:
                for e in errs:
                    print(f"✗ paso descartado — {e.mensaje}" + (f"\n  contrato: {e.contrato}" if e.contrato else ""), file=out)
            else:
                ult = list(ses.ultimo.cajas)[-1]
                v = ses.ultimo.cajas[ult].unwrap()
                print(f"✓ {ult}: " + (f"tabla {v.shape}\n{v.head(5)}" if hasattr(v, "head") else f"{v.rol.value} {v.dims.shape}"), file=out)
    if a.guardar:
        print(f"guardado en {ses.guardar(a.guardar)}", file=out)
    return 0


def _activar_tab(idx: IndiceCatalogo) -> None:
    try:
        import readline
    except ImportError:      # Windows sin pyreadline: el REPL funciona igual, sin Tab
        return
    def completer(texto, estado):
        opciones = idx.completar(texto)
        return opciones[estado] if estado < len(opciones) else None
    readline.set_completer(completer)
    readline.set_completer_delims(" \t\n=")
    readline.parse_and_bind("tab: complete")


# ---------------------------------------------------------------------
def crear_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bioimagen", description="Pipelines DAG de procesamiento de bioimágenes")
    sub = p.add_subparsers(dest="comando", required=True)
    s = sub.add_parser("metodos", help="listar el catálogo"); s.add_argument("prefijo", nargs="?", default=""); s.add_argument("--dominio")
    s = sub.add_parser("ayuda", help="documentación de un método"); s.add_argument("metodo")
    s = sub.add_parser("autocompletar", help="sugerencias por prefijo"); s.add_argument("prefijo")
    s = sub.add_parser("validar", help="verificar que el pipeline sea un DAG ejecutable"); s.add_argument("pipeline")
    s = sub.add_parser("ejecutar", help="ejecutar un pipeline YAML")
    s.add_argument("pipeline"); s.add_argument("--imagen"); s.add_argument("--lista"); s.add_argument("--dir-imagenes")
    s.add_argument("--modo", choices=["estricto", "suave"]); s.add_argument("--salida", default="salida")
    s.add_argument("--formato", choices=["tsv", "csv"], default="tsv", help="formato de las TABLAS")
    s.add_argument("--formato-figura", help="formatos de las figuras, separados por coma (png,jpg,svg,pdf)")
    s.add_argument("--dpi", type=int, help="resolución de las figuras (por defecto la del estilo)")
    s.add_argument("--qc", action="store_true", help="generar el control de calidad visual de cada paso")
    s.add_argument("--qc-canal"); s.add_argument("--qc-t", type=int, default=0); s.add_argument("--qc-z", type=int, default=0)
    _agregar_flags_estilo(s)
    s = sub.add_parser("graficar", help="graficar tablas .tsv/.csv ya persistidas")
    s.add_argument("tablas", nargs="+"); s.add_argument("--tipo", required=True, help="gráfico del dominio `graficos`")
    s.add_argument("--param", action="append", default=[], metavar="clave=valor", help="parámetro del gráfico (repetible)")
    s.add_argument("--titulo"); s.add_argument("--formato", default="png", help="png,jpg,svg,pdf (separados por coma)")
    s.add_argument("--dpi", type=int); s.add_argument("--salida", help="carpeta de salida (por defecto, junto a la tabla)")
    _agregar_flags_estilo(s)
    s = sub.add_parser("estilos", help="presets y estilos de gráficos (JSON)")
    ss = s.add_subparsers(dest="accion")
    ss.add_parser("listar")
    x = ss.add_parser("mostrar"); x.add_argument("nombre")
    x = ss.add_parser("guardar", help="guarda un estilo propio (preset + flags) como JSON")
    x.add_argument("nombre", help="preset base"); x.add_argument("--como", help="nombre del estilo nuevo"); x.add_argument("--salida", help="ruta .json (por defecto, carpeta del usuario)")
    _agregar_flags_estilo(x)
    x = ss.add_parser("exportar", help="traduce un estilo a otra herramienta")
    x.add_argument("nombre"); x.add_argument("--a", required=True, choices=FORMATOS_EXPORTACION)
    x.add_argument("--terminal", default="pngcairo", choices=["pngcairo", "svg", "pdfcairo"], help="solo gnuplot")
    x.add_argument("--salida"); _agregar_flags_estilo(x)
    s = sub.add_parser("construir", help="modo tiempo real: armar y ejecutar paso a paso")
    s.add_argument("--imagen", required=True); s.add_argument("--guardar"); s.add_argument("--nombre", default="sesion")
    return p


def main(argv: Optional[List[str]] = None, out=None) -> int:
    out = out or sys.stdout
    import matplotlib
    matplotlib.use("Agg")            # el CLI escribe archivos: sin ventanas
    a = crear_parser().parse_args(argv)
    srv = ServicioPipeline()
    cmds = {"metodos": cmd_metodos, "ayuda": cmd_ayuda, "autocompletar": cmd_autocompletar, "validar": cmd_validar,
            "ejecutar": cmd_ejecutar, "graficar": cmd_graficar, "estilos": cmd_estilos,
            "construir": cmd_construir}
    return cmds[a.comando](a, srv, out)


if __name__ == "__main__":
    sys.exit(main())
