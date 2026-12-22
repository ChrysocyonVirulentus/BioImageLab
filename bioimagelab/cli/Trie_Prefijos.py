"""
Trie_Prefijos.py — Árbol de prefijos (trie) explícito para el autocompletado del CLI.

ROL
    Estructura de datos pura y genérica: guarda cadenas (con un valor asociado opcional) y responde en
    O(L) —L = largo del prefijo— a "¿qué palabras empiezan con...?". No sabe nada de bioimágenes.

        insertar(palabra, valor)     alta                          O(L)
        buscar(palabra)              búsqueda exacta               O(L)
        con_prefijo(prefijo, n)      todas las palabras con ese prefijo (orden alfabético)
        prefijo_comun(prefijo)       el prefijo más largo no ambiguo ("fft_p" → "fft_pasa")
        eliminar(palabra)            baja, podando ramas vacías

    `IndiceCatalogo` (abajo) es el adaptador: llena un trie con el catálogo de métodos para que el CLI
    complete `dominio/metodo`, `metodo` y los dominios, y para que `ayuda` muestre el resumen.

SE CONECTA CON
    - nucleo/Registro_Metodos.py (fuente de los nombres) → IndiceCatalogo.
    - cli/Aplicacion_Cli.py → comandos `metodos`, `autocompletar` y el Tab del modo interactivo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from bioimagelab.nucleo.Registro_Metodos import MetadatosMetodo, RegistroMetodos


@dataclass
class NodoTrie:
    """Un carácter del árbol. `hijos` mapea carácter → NodoTrie; `es_fin` marca fin de palabra."""
    hijos:  Dict[str, "NodoTrie"] = field(default_factory=dict)
    es_fin: bool = False
    valor:  Any = None


class TriePrefijos:
    def __init__(self) -> None:
        self._raiz = NodoTrie()
        self._n = 0

    def __len__(self) -> int:
        return self._n

    def __contains__(self, palabra: str) -> bool:
        nodo = self._nodo(palabra)
        return nodo is not None and nodo.es_fin

    # ---- alta / baja ----------------------------------------------------
    def insertar(self, palabra: str, valor: Any = None) -> None:
        nodo = self._raiz
        for ch in palabra:
            nodo = nodo.hijos.setdefault(ch, NodoTrie())
        if not nodo.es_fin:
            self._n += 1
        nodo.es_fin, nodo.valor = True, valor

    def eliminar(self, palabra: str) -> bool:
        camino: List[Tuple[NodoTrie, str]] = []
        nodo = self._raiz
        for ch in palabra:
            if ch not in nodo.hijos:
                return False
            camino.append((nodo, ch))
            nodo = nodo.hijos[ch]
        if not nodo.es_fin:
            return False
        nodo.es_fin, nodo.valor = False, None
        self._n -= 1
        for padre, ch in reversed(camino):          # poda: borra ramas que quedaron sin palabras
            hijo = padre.hijos[ch]
            if hijo.hijos or hijo.es_fin:
                break
            del padre.hijos[ch]
        return True

    # ---- consulta -------------------------------------------------------
    def _nodo(self, prefijo: str) -> Optional[NodoTrie]:
        nodo = self._raiz
        for ch in prefijo:
            nodo = nodo.hijos.get(ch)  # type: ignore[assignment]
            if nodo is None:
                return None
        return nodo

    def buscar(self, palabra: str) -> Optional[Any]:
        nodo = self._nodo(palabra)
        return nodo.valor if nodo is not None and nodo.es_fin else None

    def con_prefijo(self, prefijo: str, limite: Optional[int] = None) -> List[Tuple[str, Any]]:
        nodo = self._nodo(prefijo)
        if nodo is None:
            return []
        out: List[Tuple[str, Any]] = []
        for p in self._recorrer(nodo, prefijo):
            out.append(p)
            if limite is not None and len(out) >= limite:
                break
        return out

    def _recorrer(self, nodo: NodoTrie, acumulado: str) -> Iterator[Tuple[str, Any]]:
        if nodo.es_fin:
            yield acumulado, nodo.valor
        for ch in sorted(nodo.hijos):
            yield from self._recorrer(nodo.hijos[ch], acumulado + ch)

    def prefijo_comun(self, prefijo: str) -> str:
        """Extiende `prefijo` mientras el camino no se bifurque ni termine una palabra (lo que hace Tab)."""
        nodo = self._nodo(prefijo)
        if nodo is None:
            return prefijo
        while len(nodo.hijos) == 1 and not nodo.es_fin:
            ch, nodo = next(iter(nodo.hijos.items()))
            prefijo += ch
        return prefijo


class IndiceCatalogo:
    """Trie del catálogo: claves `dominio/metodo`, `metodo` (si es único) y `dominio/`."""

    def __init__(self, registro: RegistroMetodos):
        self.trie = TriePrefijos()
        conteo: Dict[str, int] = {}
        for m in registro.todos():
            conteo[m.nombre] = conteo.get(m.nombre, 0) + 1
        for m in registro.todos():
            self.trie.insertar(m.clave, m)
            if conteo[m.nombre] == 1:
                self.trie.insertar(m.nombre, m)
        for d in registro.dominios():
            self.trie.insertar(f"{d}/", d)

    def completar(self, prefijo: str, limite: Optional[int] = None) -> List[str]:
        return [k for k, _ in self.trie.con_prefijo(prefijo, limite)]

    def metodos(self, prefijo: str = "", limite: Optional[int] = None) -> List[MetadatosMetodo]:
        """Métodos (sin duplicar el alias corto) cuyo `dominio/metodo` o nombre empieza con `prefijo`."""
        vistos, out = set(), []
        for _, v in self.trie.con_prefijo(prefijo, None):
            if isinstance(v, MetadatosMetodo) and v.clave not in vistos:
                vistos.add(v.clave)
                out.append(v)
        out.sort(key=lambda m: m.clave)
        return out[:limite] if limite else out
