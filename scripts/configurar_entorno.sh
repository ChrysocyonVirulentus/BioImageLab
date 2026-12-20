#!/usr/bin/env bash
# =============================================================================
#  configurar_entorno.sh — Prepara UNA VEZ el entorno virtual de BioImageLab,
#  incluida la parte de Java de los bioformatos (.czi .lif .nd2 .oib .oif .lsm).
#
#  Uso (desde la raíz del repo):
#      bash scripts/configurar_entorno.sh                  # crea/usa .venv_bioimagelab e instala todo
#      bash scripts/configurar_entorno.sh ~/envs/bil       # otro venv
#      bash scripts/configurar_entorno.sh --ayuda
#
#  Qué hace:
#   1. Crea el venv si no existe (python3 -m venv) y actualiza pip.
#   2. Instala BioImageLab en modo editable con los extras elegidos (+ python-multipart).
#   3. Agrega un bloque ENTRE MARCAS al final de <venv>/bin/activate que exporta, solo
#      mientras el venv está activo (y las quita en `deactivate`):
#         CJDK_CACHE_DIR  → dónde se guarda el JRE que baja cjdk   (por defecto <venv>/java/cjdk)
#         JGO_CACHE_DIR   → dónde se guardan los .jar de Bio-Formats (por defecto <venv>/java/jgo)
#         (opcional) JAVA_HOME y PATH si se pasa --java-home
#   4. Pre-descarga el JRE para poder leer bioformatos después sin sorpresas.
#
#  Es idempotente: se puede volver a correr; reemplaza su bloque sin duplicarlo.
#
#  IMPORTANTE sobre Java: bioio-bioformats usa scyjava, que por defecto (fetch="always")
#  DESCARGA y cachea su propio JRE (Zulu 11) con cjdk e IGNORA el Java del sistema y JAVA_HOME.
#  Por eso NO hace falta instalar Java. Las variables que importan son las de caché de arriba.
# =============================================================================
set -euo pipefail

VENV=""; EXTRAS="web,multiescala,bioformatos,dev"; INSTALAR=1; DESCARGAR=1; JAVA_HOME_USUARIO=""
MARCA_INI="# >>> bioimagelab (scripts/configurar_entorno.sh) >>>"
MARCA_FIN="# <<< bioimagelab (scripts/configurar_entorno.sh) <<<"

ayuda() { sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; cat <<'A'

Opciones:
  [RUTA_VENV]          carpeta del venv (por defecto: el venv activo, o ./.venv_bioimagelab)
  --extras LISTA       extras de pip separados por coma (por defecto: web,multiescala,bioformatos,dev;
                       otros: svs). Usar --extras "" para instalar solo el núcleo
  --sin-instalar       no ejecuta pip (solo configura las variables en el venv existente)
  --sin-descarga       no pre-descarga el JRE (se bajará en la primera lectura de un bioformato)
  --java-home RUTA     usa además un JDK del sistema: exporta JAVA_HOME y antepone RUTA/bin al PATH.
                       OJO: BioImageLab lo ignora salvo que scyjava se configure con fetch="auto"/"never"
  -h, --ayuda          esta ayuda
A
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --extras) EXTRAS="${2-}"; shift 2 ;;
    --sin-instalar) INSTALAR=0; shift ;;
    --sin-descarga) DESCARGAR=0; shift ;;
    --java-home) JAVA_HOME_USUARIO="${2-}"; shift 2 ;;
    -h|--ayuda|--help) ayuda; exit 0 ;;
    -*) echo "opción desconocida: $1" >&2; ayuda; exit 2 ;;
    *) VENV="$1"; shift ;;
  esac
done

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -z "$VENV" ]] && VENV="${VIRTUAL_ENV:-$RAIZ/.venv_bioimagelab}"
VENV="$(mkdir -p "$(dirname "$VENV")" && cd "$(dirname "$VENV")" && pwd)/$(basename "$VENV")"

if [[ -n "$JAVA_HOME_USUARIO" && ! -x "$JAVA_HOME_USUARIO/bin/java" ]]; then
  echo "error: $JAVA_HOME_USUARIO/bin/java no existe o no es ejecutable" >&2; exit 2
fi

# 1) venv ---------------------------------------------------------------------
if [[ ! -f "$VENV/bin/activate" ]]; then
  echo "→ creando venv en $VENV"
  python3 -m venv "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -c 'import sys; assert sys.version_info >= (3,10), "se necesita Python >= 3.10"'

# 2) instalación --------------------------------------------------------------
if [[ $INSTALAR -eq 1 ]]; then
  echo "→ instalando BioImageLab (extras: ${EXTRAS:-ninguno})"
  "$PY" -m pip install --upgrade pip
  destino="$RAIZ"; [[ -n "$EXTRAS" ]] && destino="$RAIZ[$EXTRAS]"
  "$PY" -m pip install -e "$destino"
  "$PY" -m pip install python-multipart   # lo exige FastAPI para subir imágenes (falta en el extra [web])
fi

# 3) variables dentro del venv ------------------------------------------------
ACT="$VENV/bin/activate"
# quitar un bloque anterior (idempotente)
if grep -qF "$MARCA_INI" "$ACT"; then
  sed -i "\|$MARCA_INI|,\|$MARCA_FIN|d" "$ACT"
fi
{
  echo ""
  echo "$MARCA_INI"
  echo '_bil_guardar() { eval "_BIL_OLD_$1=\"\${$1-}\"; _BIL_SET_$1=\"\${$1+x}\""; }'
  echo '_bil_guardar CJDK_CACHE_DIR; _bil_guardar JGO_CACHE_DIR; _bil_guardar JAVA_HOME; _bil_guardar PATH'
  echo 'export CJDK_CACHE_DIR="${CJDK_CACHE_DIR:-$VIRTUAL_ENV/java/cjdk}"'
  echo 'export JGO_CACHE_DIR="${JGO_CACHE_DIR:-$VIRTUAL_ENV/java/jgo}"'
  if [[ -n "$JAVA_HOME_USUARIO" ]]; then
    echo "export JAVA_HOME=\"$JAVA_HOME_USUARIO\""
    echo 'export PATH="$JAVA_HOME/bin:$PATH"'
  fi
  cat <<'B'
if [ -n "${BASH_VERSION-}" ] && declare -f deactivate >/dev/null 2>&1; then
  eval "_bil_deactivate_orig() $(declare -f deactivate | tail -n +2)"
  deactivate() {
    for _v in CJDK_CACHE_DIR JGO_CACHE_DIR JAVA_HOME PATH; do
      eval "_s=\${_BIL_SET_$_v-}; _o=\${_BIL_OLD_$_v-}"
      if [ -n "$_s" ]; then export "$_v=$_o"; else unset "$_v"; fi
      unset "_BIL_OLD_$_v" "_BIL_SET_$_v"
    done
    unset _v _s _o
    unset -f _bil_guardar
    _bil_deactivate_orig "$@"
    unset -f _bil_deactivate_orig
  }
fi
B
  echo "$MARCA_FIN"
} >> "$ACT"
echo "→ variables agregadas a $ACT"

# 4) pre-descarga del JRE -----------------------------------------------------
if [[ $DESCARGAR -eq 1 ]]; then
  echo "→ descargando el JRE (cjdk, Zulu 11) a $VENV/java/cjdk (necesita internet; se hace una sola vez)"
  if CJDK_CACHE_DIR="$VENV/java/cjdk" "$PY" -c '
import cjdk
print("JRE listo en:", cjdk.java_home(vendor="zulu-jre", version="11"))'; then
    echo "   (los .jar de Bio-Formats se bajan solos la primera vez que se lea un .czi/.lif/.nd2…)"
  else
    echo "aviso: no se pudo pre-descargar el JRE (¿sin internet?). Se reintentará en la primera lectura de un bioformato." >&2
  fi
fi

cat <<FIN

Listo. Para usarlo:
    source "$VENV/bin/activate"
    bioimagen metodos | head
    echo "\$CJDK_CACHE_DIR"        # → $VENV/java/cjdk
FIN
