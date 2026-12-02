"""
Lectores.py — De un archivo en disco a un `BioImagenData` 5D [T,Z,C,Y,X].

ROL
    Un lector por familia de formato, registrados por extensión. Agregar un formato nuevo =
    escribir una clase con `extensiones` y `leer`, y decorarla con `@lector`. Ningún otro archivo cambia.

        .ics / .ids    → LectorICS         (nativo, sin Java: parsea el encabezado ICS v1/v2)
        .svs           → LectorSVS         (histología de gigapíxeles: lee UN nivel de la pirámide, vía tiffslide)
        .tif/.tiff     → LectorTiff        (tifffile)
        .png/.jpg/...  → LectorEstandar    (OpenCV)
        otros bioformatos (.czi, .lif, .nd2...) → LectorBioIO (opcional, requiere `bioio`)

    `leer_imagen(ruta)` elige por extensión y devuelve Resultado: un archivo ilegible es un Err con
    el motivo, nunca una excepción (importa en batch: una imagen mala no frena a las demás).

SE CONECTA CON
    - nucleo/Tipos_Dato.py (BioImagenData) y nucleo/Either_Result.py (Resultado).
    - servicio/Servicio_Pipeline.py → lee cada imagen del batch.

SOBRE .svs
    Una lámina completa no entra en RAM. El lector abre el nivel de la pirámide más fino cuyo lado
    mayor no supere `max_lado` (por defecto 4096 px) y devuelve RGB como 3 canales. El procesamiento
    por teselas del nivel 0 es trabajo futuro (el contrato de lector ya lo permite: devolver un
    BioImagenData perezoso).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, List, Protocol, Tuple

import numpy as np

from bioimagelab.nucleo.Either_Result import Err, ErrorPipeline, Ok, Resultado, intentar
from bioimagelab.nucleo.Tipos_Dato import BioImagenData, Dimensiones, TipoDato


class Lector(Protocol):
    extensiones: Tuple[str, ...]
    def leer(self, ruta: Path) -> BioImagenData: ...


_LECTORES: Dict[str, Lector] = {}


def lector(clase):
    """Decorador de clase: instancia y registra el lector para cada una de sus extensiones."""
    inst = clase()
    for ext in inst.extensiones:
        _LECTORES[ext.lower()] = inst
    return clase


def extensiones_soportadas() -> List[str]:
    return sorted(_LECTORES)


def leer_imagen(ruta: str | Path) -> Resultado[BioImagenData, ErrorPipeline]:
    ruta = Path(ruta)
    if not ruta.exists():
        return Err(ErrorPipeline(etapa="lectura", mensaje=f"no existe el archivo: {ruta}", ruta=ruta,
                                 contrato="la imagen de entrada debe existir"))
    lec = _LECTORES.get(ruta.suffix.lower())
    if lec is None:
        return Err(ErrorPipeline(etapa="lectura", ruta=ruta,
                                 mensaje=f"formato '{ruta.suffix}' sin lector. Soportados: {extensiones_soportadas()}",
                                 contrato="la extensión debe tener un lector registrado"))
    return intentar(lec.leer, etapa="lectura", metodo=type(lec).__name__, ruta=ruta)(ruta)


# =====================================================================
# ICS / IDS  (Image Cytometry Standard)  — lector nativo
# =====================================================================
@lector
class LectorICS:
    """
    ICS v1 = `.ics` (texto) + `.ids` (binario crudo). ICS v2 = datos dentro del `.ics` tras la línea `end`.
    Se interpretan: layout.order, layout.sizes, layout.significant_bits, representation.byte_order,
    representation.format y representation.sign.
    """
    extensiones = (".ics", ".ids")

    def leer(self, ruta: Path) -> BioImagenData:
        ics = ruta.with_suffix(".ics") if ruta.suffix.lower() == ".ids" else ruta
        ids = ruta.with_suffix(".ids") if ruta.suffix.lower() == ".ics" else ruta
        if not ics.exists():
            raise FileNotFoundError(f"falta el encabezado {ics.name}")
        crudo = ics.read_bytes()
        marcador = re.search(rb"\r?\nend\r?\n", crudo)
        texto = crudo[: marcador.start()] if marcador else crudo
        cab = self._parsear(texto.decode("latin-1"))
        if ids.exists() and ids != ics:
            datos = ids.read_bytes()
        elif marcador:
            datos = crudo[marcador.end():]
        else:
            raise FileNotFoundError(f"falta el archivo de datos {ids.name}")
        return self._construir(cab, datos, ruta)

    @staticmethod
    def _parsear(texto: str) -> Dict[str, List[str]]:
        cab: Dict[str, List[str]] = {}
        for linea in texto.splitlines():
            partes = linea.strip().split()
            if len(partes) >= 2:
                cab[".".join(partes[:2])] = partes[2:]
        return cab

    @staticmethod
    def _construir(cab: Dict[str, List[str]], datos: bytes, ruta: Path) -> BioImagenData:
        orden = cab["layout.order"]            # ej. ['bits','ch','x','y']  (más rápido → más lento)
        tamanios = [int(v) for v in cab["layout.sizes"]]
        bits = tamanios[0]
        ejes, dims = orden[1:], tamanios[1:]
        fmt = (cab.get("representation.format") or ["integer"])[0]
        signo = (cab.get("representation.sign") or ["unsigned"])[0]
        orden_bytes = (cab.get("representation.byte_order") or ["1"])[0]
        little = orden_bytes.split()[0] == "1"
        if fmt == "real":
            dtype = np.dtype({32: "f4", 64: "f8"}[bits])
        else:
            dtype = np.dtype(f"{'u' if signo == 'unsigned' else 'i'}{bits // 8}")
        dtype = dtype.newbyteorder("<" if little else ">")
        n = int(np.prod(dims))
        arr = np.frombuffer(datos, dtype=dtype, count=n)
        if arr.size != n:
            raise ValueError(f"el archivo de datos tiene {arr.size} elementos y el encabezado declara {n}")
        arr = arr.reshape(tuple(reversed(dims)))          # el eje más rápido queda al final
        ejes_np = list(reversed(ejes))                    # nombres alineados con las dims de numpy
        nombres = {"x": "X", "y": "Y", "z": "Z", "t": "T", "ch": "C", "c": "C"}
        mapa = {nombres.get(e.lower(), None): i for i, e in enumerate(ejes_np)}
        for e in ejes_np:                                 # ejes no reconocidos (dim_0...) → se tratan como Z
            if nombres.get(e.lower()) is None:
                raise ValueError(f"eje ICS no soportado: '{e}' (order={orden})")
        for faltante in "TZCYX":
            if faltante not in mapa:                      # eje ausente: se agrega de tamaño 1
                arr = arr[..., np.newaxis]
                mapa[faltante] = arr.ndim - 1
        arr5 = np.transpose(arr, [mapa[k] for k in "TZCYX"])
        T, Z, C, Y, X = arr5.shape
        return BioImagenData(np.ascontiguousarray(arr5.astype(arr5.dtype.newbyteorder("="))),
                             Dimensiones(T, Z, C, Y, X), tuple(f"C{i}" for i in range(C)), ruta,
                             {"formato": "ICS", "encabezado": cab}, True, TipoDato.IMAGEN)


# =====================================================================
# SVS (y otras láminas piramidales)  — tiffslide
# =====================================================================
@lector
class LectorSVS:
    extensiones = (".svs",)
    max_lado = 4096

    def leer(self, ruta: Path) -> BioImagenData:
        try:
            import tiffslide
        except ImportError as e:
            raise ImportError("leer .svs requiere `pip install tiffslide`") from e
        with tiffslide.TiffSlide(str(ruta)) as sl:
            nivel = sl.level_count - 1
            for i, (w, h) in enumerate(sl.level_dimensions):      # el más fino que entra en max_lado
                if max(w, h) <= self.max_lado:
                    nivel = i
                    break
            w, h = sl.level_dimensions[nivel]
            rgb = np.asarray(sl.read_region((0, 0), nivel, (w, h)).convert("RGB"))
            meta = {"formato": "SVS", "nivel_leido": nivel, "dimensiones_nivel0": sl.dimensions,
                    "dimensiones_nivel": (w, h), "niveles": sl.level_count,
                    "mpp": (sl.properties.get("tiffslide.mpp-x"), sl.properties.get("tiffslide.mpp-y"))}
        datos = np.transpose(rgb, (2, 0, 1))[np.newaxis, np.newaxis]     # [1,1,3,Y,X]
        T, Z, C, Y, X = datos.shape
        return BioImagenData(np.ascontiguousarray(datos), Dimensiones(T, Z, C, Y, X), ("R", "G", "B"), ruta,
                             meta, True, TipoDato.IMAGEN)


# =====================================================================
# TIFF y formatos estándar
# =====================================================================
@lector
class LectorTiff:
    extensiones = (".tif", ".tiff")

    def leer(self, ruta: Path) -> BioImagenData:
        import tifffile
        a = tifffile.imread(str(ruta))
        if a.ndim == 2:                                   # [Y,X]
            a5 = a[None, None, None]
        elif a.ndim == 3 and a.shape[-1] in (3, 4) and a.shape[0] > 4:   # RGB(A) [Y,X,C]
            a5 = np.transpose(a, (2, 0, 1))[None, None]
        elif a.ndim == 3:                                 # pila [Z,Y,X]
            a5 = a[None, :, None]
        elif a.ndim == 4:                                 # [Z,C,Y,X]
            a5 = a[None]
        elif a.ndim == 5:                                 # [T,Z,C,Y,X]
            a5 = a
        else:
            raise ValueError(f"TIFF con {a.ndim} dimensiones no soportado")
        T, Z, C, Y, X = a5.shape
        return BioImagenData(np.ascontiguousarray(a5), Dimensiones(T, Z, C, Y, X), tuple(f"C{i}" for i in range(C)),
                             ruta, {"formato": "TIFF"}, False, TipoDato.IMAGEN)


@lector
class LectorEstandar:
    extensiones = (".png", ".jpg", ".jpeg", ".bmp")

    def leer(self, ruta: Path) -> BioImagenData:
        import cv2
        a = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError("OpenCV no pudo decodificar el archivo")
        a5 = a[None, None, None] if a.ndim == 2 else np.transpose(a[..., ::-1] if a.shape[2] == 3 else a, (2, 0, 1))[None, None]
        T, Z, C, Y, X = a5.shape
        return BioImagenData(np.ascontiguousarray(a5), Dimensiones(T, Z, C, Y, X), tuple(f"C{i}" for i in range(C)),
                             ruta, {"formato": ruta.suffix.lstrip(".").upper()}, False, TipoDato.IMAGEN)


@lector
class LectorBioIO:
    """Fallback para bioformatos (.czi, .lif, .nd2, .oib...) si `bioio` está instalado."""
    extensiones = (".czi", ".lif", ".nd2", ".oib", ".oif", ".lsm")

    def leer(self, ruta: Path) -> BioImagenData:
        try:
            from bioio import BioImage
        except ImportError as e:
            raise ImportError("este formato requiere `pip install bioio bioio-bioformats` (y Java)") from e
        img = BioImage(str(ruta))
        a5 = np.asarray(img.get_image_data("TZCYX"))
        T, Z, C, Y, X = a5.shape
        return BioImagenData(a5, Dimensiones(T, Z, C, Y, X), tuple(f"C{i}" for i in range(C)), ruta,
                             {"formato": "bioio"}, True, TipoDato.IMAGEN)
