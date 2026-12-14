// errores.js — Traduce los errores técnicos a frases entendibles para quien no programa.
// Son funciones puras (texto entra, texto sale): no tocan la página.

// Error de un paso al EJECUTAR. Si no reconoce el error, da una explicación general;
// el detalle técnico se muestra igual abajo.
export function explicarError(e) {
  const m = e.mensaje;
  const paso = e.nodo ? `el paso "${e.nodo}"` : "un paso";
  let r;
  if (/dependencias fallidas/.test(m))               // va primero: el mensaje incluye el error del paso anterior
    return `No se pudo hacer ${paso} porque falló un paso anterior (mirá el primer error de la lista).`;
  if ((r = m.match(/falta el archivo de datos (.+)/)))
    return `Falta el archivo ${r[1]}. Subí el .ics junto con su .ids.`;
  if ((r = m.match(/falta el encabezado (.+)/)))
    return `Falta el archivo ${r[1]}. Subí el .ics junto con su .ids.`;
  if ((r = m.match(/Canal (\S+) no existe\. Canales disponibles: (\[.*?\])/)))
    return `La imagen no tiene el canal ${r[1]} (tiene ${r[2]}). Revisá el canal en ${paso}.`;
  if (/vac[ií]a|no contiene píxeles de objeto/.test(m))
    return `La segmentación no encontró ningún objeto, así que ${paso} no tuvo nada que medir. ` +
           "Probá con otro canal o con otro método de segmentación.";
  if (e.etapa === "lectura")
    return "No se pudo abrir la imagen. Revisá que el archivo no esté dañado y que su formato sea compatible.";
  return `Falló ${paso}.`;
}

// Error al LEER el YAML (antes de ejecutar): el lector avisa en inglés y una línea más abajo del problema
// real, porque recién se da cuenta al leer la siguiente. Se explica y se deja el original como detalle.
export function explicarErrorYaml(m) {
  const r = m.match(/line (\d+), column (\d+)/);
  const donde = r ? `cerca de la línea ${r[1]}` : "en el YAML";
  let que = "Revisá la sangría (los espacios del principio) y que no falten dos puntos (:).";
  if (/mapping values are not allowed/.test(m))
    que = `Revisá que no falten dos puntos (:) en esa línea o en la de arriba (línea ${r ? r[1] - 1 : "anterior"}).`;
  else if (/could not find expected ':'/.test(m))
    que = "Falta un dos puntos (:) entre un nombre y su valor.";
  else if (/found character '\\t'/.test(m))
    que = "Hay un TAB: en YAML la sangría va con espacios, no con tabulaciones.";
  return `Hay un error de formato ${donde}. ${que}\n\nDetalle técnico: ${m.split("\n")[0]}`;
}