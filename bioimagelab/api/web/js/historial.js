// historial.js — La lista de ejecuciones anteriores, con "Ver", "Reusar" y "Borrar" (con confirmación en la fila).

import * as api from "./api.js";
import { dibujarPasos } from "./armador.js";
import { guardarEstado, pasos } from "./estado.js";
import { mostrarResultados } from "./resultados.js";
import { $, mostrarEstado } from "./util.js";

export async function cargarHistorial() {
  const lista = await api.obtenerHistorial();
  const ul = $("historial");
  ul.innerHTML = "";
  $("sin-historial").style.display = lista.length ? "none" : "block";
  for (const e of lista) ul.appendChild(filaDeEjecucion(e));
}

// Una fila: "fecha · pipeline · N imagen(es)  ok  [Ver] [Reusar] [Borrar]"
function filaDeEjecucion(e) {
  const li = document.createElement("li");
  const texto = document.createElement("span");
  texto.textContent = `${e.fecha.replace("T", " ")} · ${e.pipeline} · ${e.imagenes} imagen(es)`;
  const estado = document.createElement("span");
  estado.style.flex = "0";
  estado.className = e.ok ? "ok" : "mal";
  estado.textContent = e.ok ? "ok" : "errores";

  const ver = document.createElement("button");
  ver.textContent = "Ver";
  ver.addEventListener("click", async () => {
    await mostrarResultados(await api.obtenerEjecucion(e.id));
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  const reusar = document.createElement("button");
  reusar.textContent = "Reusar";
  reusar.title = "Carga en el editor el pipeline con el que se hizo esta ejecución";
  reusar.addEventListener("click", () => reusarPipeline(e.id));

  const borrar = document.createElement("button");
  borrar.textContent = "Borrar";
  // Confirmación dentro de la misma fila (en vez del cartel del navegador): "¿Borrar? Sí / No"
  const confirmar = document.createElement("span");
  confirmar.className = "confirmar";
  confirmar.style.display = "none";
  confirmar.innerHTML = `<span>¿Borrar? No se puede deshacer.</span>
    <button class="peligro">Sí, borrar</button> <button>Cancelar</button>`;
  const [si, no] = confirmar.querySelectorAll("button");
  borrar.addEventListener("click", () => { borrar.style.display = "none"; confirmar.style.display = "inline-flex"; });
  no.addEventListener("click", () => { confirmar.style.display = "none"; borrar.style.display = ""; });
  si.addEventListener("click", async () => {
    const r = await api.borrarEjecucion(e.id);
    if (!r.ok) { mostrarEstado("No se pudo borrar la ejecución.", "mal"); return; }
    cargarHistorial();
  });

  li.append(texto, estado, ver, reusar, borrar, confirmar);
  return li;
}

// Pone en el editor el YAML de una ejecución anterior, para repetirla con otras imágenes.
async function reusarPipeline(id) {
  const d = await api.obtenerEjecucion(id);
  if (!d.yaml) {    // ejecuciones hechas antes de que se guardara el YAML
    mostrarEstado("Esta ejecución es anterior a la función \"Reusar\": no tiene el pipeline guardado.", "mal");
    window.scrollTo({ top: 0, behavior: "smooth" });
    return;
  }
  $("yaml").value = d.yaml;
  pasos.length = 0;           // el YAML ya no viene del armador: se vacía la lista de pasos
  dibujarPasos();
  guardarEstado();
  $("validar").click();       // lo valida y muestra el resultado
  queueMicrotask(() => {
    document.dispatchEvent(new CustomEvent("bioimagelab:pipeline-actualizado", { detail: { origen: "reusar", id } }));
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}