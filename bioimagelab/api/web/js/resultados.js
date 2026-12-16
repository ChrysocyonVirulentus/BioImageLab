// resultados.js — Muestra el resultado de una ejecución: tablas combinadas, y por cada imagen
// sus errores, figuras, tablas y log.

import { leerTexto } from "./api.js";
import { explicarError } from "./errores.js";
import { $ } from "./util.js";

// d = {id, fecha, pipeline, ok, imagenes: [...], combinadas: [...]}  (lo que devuelve POST /ejecuciones)
export async function mostrarResultados(d) {
  let html = `<p>Pipeline <b>${d.pipeline}</b> · ${d.imagenes.length} imagen(es) · ${d.fecha.replace("T", " ")}</p>
    <p><a href="/ejecuciones/${d.id}/zip" download>Descargar todo (.zip)</a></p>`;

  // Combinar tiene sentido si hay tablas de al menos 2 imágenes; con una sola, repetiría lo de abajo.
  const conTablas = d.imagenes.filter((img) => img.tablas.length).length;
  if (d.combinadas.length && conTablas >= 2) {
    html += "<h3>Tablas combinadas (todas las imágenes)</h3>";
    const fallidas = d.imagenes.filter((img) => !img.ok).map((img) => img.imagen);
    if (fallidas.length) {
      html += `<p class="aviso">Ojo: ${fallidas.length} de ${d.imagenes.length} imágenes tuvieron errores ` +
              `(${fallidas.join(", ")}). Sus resultados pueden faltar o estar incompletos en estas tablas.</p>`;
    }
    for (const t of d.combinadas) {
      html += `<p><a href="${t.url}" download>${t.nombre}</a></p>` + await tablaHtml(t.url);
    }
  }

  for (const [i, img] of d.imagenes.entries()) {
    const estado = img.ok ? "" : ' <span class="mal">(con errores)</span>';
    html += `<details class="imagen-res" ${i === 0 ? "open" : ""}><summary>${img.imagen}${estado}</summary>`;
    html += await htmlDeImagen(img);
    html += "</details>";
  }
  $("resultados").innerHTML = html;
}

// El detalle de UNA imagen: errores, figuras, tablas y log.
async function htmlDeImagen(img) {
  let html = "";
  if (img.errores.length) {
    html += "<h3>Errores</h3><ul>" +
      img.errores.map((e) => `<li><span class="mal">${explicarError(e)}</span>
        <div class="tecnico">Detalle técnico: [${e.etapa}] ${e.nodo ?? ""}: ${e.mensaje}</div></li>`).join("") + "</ul>";
  }
  const imgs = [...img.figuras, ...img.qc].filter((f) => /\.(png|jpg)$/i.test(f.nombre));
  if (imgs.length) {
    html += "<h3>Figuras</h3><div class='figuras'>" +
      imgs.map((f) => `<figure><a href="${f.url}" target="_blank"><img src="${f.url}" alt="${f.nombre}" loading="lazy" decoding="async"></a>
                       <figcaption>${f.nombre}</figcaption></figure>`).join("") + "</div>";
  }
  if (img.tablas.length) {
    html += "<h3>Tablas</h3>";
    for (const t of img.tablas) {
      html += `<p><a href="${t.url}" download>${t.nombre}</a></p>` + await tablaHtml(t.url);
    }
  }
  if (img.log) html += `<h3>Log</h3><p><a href="${img.log.url}" target="_blank">${img.log.nombre}</a></p>`;
  return html;
}

// Muestra las primeras filas de un .tsv/.csv como tabla HTML.
async function tablaHtml(url, maxFilas = 10) {
  const texto = await leerTexto(url);
  const sep = url.endsWith(".csv") ? "," : "\t";
  const filas = texto.trim().split("\n").map((l) => l.split(sep));
  if (!filas.length) return "";
  const [cab, ...resto] = filas;
  const cuerpo = resto.slice(0, maxFilas).map((f) => "<tr>" + f.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("");
  const mas = resto.length > maxFilas ? `<p class="vacio">… y ${resto.length - maxFilas} filas más</p>` : "";
  return "<table><tr>" + cab.map((c) => `<th>${c}</th>`).join("") + "</tr>" + cuerpo + "</table>" + mas;
}