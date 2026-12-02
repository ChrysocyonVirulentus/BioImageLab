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
    res = srv.ejecutar_batch(spec, imagenes, modo)
    for r in res:
        print(f"[{'OK ' if r.ok else 'ERR'}] {r.ruta.name}  → {r.log}", file=out)
        for e in r.errores[:3]:
            print(f"       {e.nodo or e.etapa}: {e.mensaje[:110]}", file=out)
    print(f"\n{sum(r.ok for r in res)}/{len(res)} imágenes sin errores", file=out)
    return 0 if all(r.ok for r in res) else 1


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
    s.add_argument("--formato", choices=["tsv", "csv"], default="tsv")
    s = sub.add_parser("construir", help="modo tiempo real: armar y ejecutar paso a paso")
    s.add_argument("--imagen", required=True); s.add_argument("--guardar"); s.add_argument("--nombre", default="sesion")
    return p


def main(argv: Optional[List[str]] = None, out=None) -> int:
    out = out or sys.stdout
    a = crear_parser().parse_args(argv)
    srv = ServicioPipeline()
    cmds = {"metodos": cmd_metodos, "ayuda": cmd_ayuda, "autocompletar": cmd_autocompletar, "validar": cmd_validar,
            "ejecutar": cmd_ejecutar, "construir": cmd_construir}
    return cmds[a.comando](a, srv, out)


if __name__ == "__main__":
    sys.exit(main())
