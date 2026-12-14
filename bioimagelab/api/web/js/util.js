// util.js — Funciones chicas que usan todos los demás archivos.

export const $ = (id) => document.getElementById(id);

// El cartel de abajo de los botones Validar / Ejecutar. clase: "ok" (verde), "mal" (rojo) o "" (normal).
export function mostrarEstado(texto, clase = "") {
  $("estado").className = "mensaje " + clase;
  $("estado").textContent = texto;
}

// Convierte lo que escribe el usuario al tipo correcto: "5" → 5, "true" → true, "C3" → "C3".
export function valor(texto) {
  const t = texto.trim();
  if (t === "") return undefined;
  if (/^(true|false)$/i.test(t)) return t.toLowerCase() === "true";
  try { return JSON.parse(t); } catch { return t; }
}

const tallo = (n) => n.replace(/\.[^.]+$/, "");     // "a.ics" → "a"

// Los .ids que vinieron sin su .ics (mismo nombre). Sin el .ics el lector no puede abrir la imagen.
export function idsSinIcs(nombres) {
  const conIcs = new Set(nombres.filter((n) => /\.ics$/i.test(n)).map(tallo));
  return nombres.filter((n) => /\.ids$/i.test(n) && !conIcs.has(tallo(n)));
}

// El espejo: los .ics que vinieron sin su .ids (el encabezado sin los píxeles).
export function icsSinIds(nombres) {
  const conIds = new Set(nombres.filter((n) => /\.ids$/i.test(n)).map(tallo));
  return nombres.filter((n) => /\.ics$/i.test(n) && !conIds.has(tallo(n)));
}