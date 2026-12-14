// api.js — TODAS las llamadas al servidor, en un solo lugar.
// Si un endpoint cambia de nombre, se cambia acá y el resto de la página no se entera.

const json = (r) => r.json();
const enviarJson = (url, cuerpo) => fetch(url, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(cuerpo),
});

// ---- catálogo y pipelines ----
export const obtenerEjemplos = () => fetch("/ejemplos").then(json);
export const obtenerCatalogo = () => fetch("/metodos").then(json);
// Devuelve la Response entera: el armador necesita saber si dio 404.
export const obtenerMetodo = (dominio, nombre) =>
  fetch(`/metodos/${encodeURIComponent(dominio)}/${encodeURIComponent(nombre)}`);
export const validarYaml = (yaml) => enviarJson("/validar", { yaml }).then(json);
// Devuelve la Response entera: si falla, el armador muestra un mensaje.
export const yamlDesdePasos = (nombre, pasos) => enviarJson("/yaml/pasos", { nombre, pasos });

// ---- ejecuciones ----
// Devuelve la Response entera: hay que mirar r.ok para los errores 400/422.
export const ejecutar = (formulario) => fetch("/ejecuciones", { method: "POST", body: formulario });
export const obtenerHistorial = () => fetch("/ejecuciones").then(json);
export const obtenerEjecucion = (id) => fetch(`/ejecuciones/${id}`).then(json);
export const borrarEjecucion = (id) => fetch(`/ejecuciones/${id}`, { method: "DELETE" });

// ---- archivos ----
export const leerTexto = (url) => fetch(url).then((r) => r.text());