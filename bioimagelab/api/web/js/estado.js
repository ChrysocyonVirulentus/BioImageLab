// estado.js — Lo que la página recuerda: los pasos del armador y el trabajo guardado en el navegador
// (localStorage), más bajar y subir el YAML como archivo.

import { $, mostrarEstado } from "./util.js";

// Los pasos agregados en el armador: {metodo, dominio, canal, params}. Se comparte con armador.js.
export const pasos = [];

// Recordar el trabajo entre recargas de la página (queda en este navegador, no en el servidor)
const CLAVE = "bioimagelab-estado";

export function guardarEstado() {
  try {
    localStorage.setItem(CLAVE, JSON.stringify({
      yaml: $("yaml").value, pasos, nombre: $("nombre-pipeline").value,
    }));
  } catch { /* sin localStorage (modo privado, etc.): no se recuerda, no pasa nada */ }
}

// Carga lo guardado en el editor y en `pasos`. Quien la llama dibuja los pasos después.
export function recuperarEstado() {
  try {
    const e = JSON.parse(localStorage.getItem(CLAVE) || "null");
    if (!e) return;
    $("yaml").value = e.yaml || "";
    $("nombre-pipeline").value = e.nombre || "mi_pipeline";
    pasos.push(...(e.pasos || []));
  } catch { /* estado roto: se arranca de cero */ }
}

// Bajar: el texto del editor se descarga como <nombre_pipeline>.yaml
export function bajarYaml() {
  const texto = $("yaml").value;
  if (!texto.trim()) { mostrarEstado("No hay ningún pipeline para bajar.", "mal"); return; }
  const m = texto.match(/^nombre_pipeline:\s*(\S+)/m);
  const nombre = (m ? m[1] : "pipeline") + ".yaml";
  const url = URL.createObjectURL(new Blob([texto], { type: "text/yaml" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = nombre;
  a.click();
  URL.revokeObjectURL(url);
}

// Subir: el archivo elegido va al editor. `alCargar` se llama después (para vaciar el armador y validar).
export async function subirYaml(alCargar) {
  const archivo = $("archivo-yaml").files[0];
  if (!archivo) return;
  $("yaml").value = await archivo.text();
  $("archivo-yaml").value = "";   // así se puede volver a subir el mismo archivo
  alCargar();
}