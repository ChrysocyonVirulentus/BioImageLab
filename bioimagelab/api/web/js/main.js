// main.js — Arranca la página: carga los datos iniciales y conecta cada botón con su función.
// Lo que hace cada parte está en su propio archivo:
//   api.js         todas las llamadas al servidor
//   armador.js     el armador de pipelines paso a paso
//   resultados.js  mostrar el resultado de una ejecución
//   historial.js   la lista de ejecuciones anteriores
//   errores.js     traducir errores técnicos a frases entendibles
//   estado.js      recordar el trabajo (localStorage) y bajar/subir el YAML
//   util.js        funciones chicas que usan todos

import * as api from "./api.js";
import {
  cargarCatalogo,
  configurarCallbackPasos,
  dibujarPasos,
  editarPasoEnFicha,
  iniciarArmador,
} from "./armador.js";
import { DAGVisualizador, switch_pipeline_visualizacion } from "./dag_visualizador.js";
import { explicarErrorYaml } from "./errores.js";
import { bajarYaml, guardarEstado, pasos, recuperarEstado, subirYaml } from "./estado.js";
import { cargarHistorial } from "./historial.js";
import { mostrarResultados } from "./resultados.js";
import { $, icsSinIds, idsSinIcs, mostrarEstado } from "./util.js";

let ejemplos = [];
let modoVisualizacion = "yaml"; // "yaml" | "dag"
let erroresValidacionActual = 0;
let dag = null;

// ===================== Pipelines de ejemplo =====================
async function cargarEjemplos() {
  ejemplos = await api.obtenerEjemplos();
  $("ejemplo").innerHTML = ejemplos.map((e, i) => `<option value="${i}">${e.nombre}</option>`).join("");
  if (ejemplos.length && !$("yaml").value) $("yaml").value = ejemplos[0].yaml;
}

function alElegirEjemplo(ev) {
  const e = ejemplos[ev.target.value];
  if (!e) return;
  $("yaml").value = e.yaml;
  vaciarArmador();             // el YAML ya no viene del armador: se vacía la lista de pasos
}

// Cuando el YAML viene de otro lado (un ejemplo o un archivo subido), el armador queda vacío.
function vaciarArmador() {
  pasos.length = 0;
  dibujarPasos();
  guardarEstado();
  sincronizarDagSiActivo();
}

// ===================== DAG visualizador =====================
function contextoDag() {
  return {
    yamlEl: $("yaml"),
    dagEl: $("dag-contenedor"),
    visualizador: dag,
    pasos,
    errores: erroresValidacionActual,
  };
}

function sincronizarDagSiActivo() {
  if (dag && modoVisualizacion === "dag") {
    dag.sincronizarDesdePasos(pasos, erroresValidacionActual, $("yaml")?.value || "");
  }
}

// ===================== Validar =====================
async function validar() {
  const d = await api.validarYaml($("yaml").value);
  if (d.valido) {
    erroresValidacionActual = 0;
    mostrarEstado("El pipeline es válido.", "ok");
  } else if (d.errores) {                                      // el YAML ni siquiera se pudo leer
    erroresValidacionActual = d.errores.length;
    mostrarEstado(d.errores.map(explicarErrorYaml).join("\n\n"), "mal");
  } else {
    const diags = d.diagnosticos || [];
    erroresValidacionActual = diags.filter((x) => x.severidad === "error").length;
    const lista = diags.map((x) => `[${x.severidad}] ${x.nodo ?? ""} ${x.mensaje}`);
    mostrarEstado("Problemas:\n" + lista.join("\n"), "mal");
  }
  sincronizarDagSiActivo();
}

// ===================== Ejecutar =====================
async function ejecutar() {
  const archivos = $("archivos").files;
  if (!archivos.length) { mostrarEstado("Elegí una imagen primero.", "mal"); return; }
  const nombres = [...archivos].map((a) => a.name);
  const sinIcs = idsSinIcs(nombres), sinIds = icsSinIds(nombres);
  if (sinIcs.length || sinIds.length) {
    const lineas = [];
    if (sinIcs.length) lineas.push("Falta el .ics de: " + sinIcs.join(", ") + ".");
    if (sinIds.length) lineas.push("Falta el .ids de: " + sinIds.join(", ") + ".");
    mostrarEstado(lineas.join("\n") + "\nSeleccioná el .ics y el .ids juntos (Ctrl + click).", "mal");
    return;
  }

  const form = new FormData();
  form.append("yaml", $("yaml").value);
  for (const a of archivos) form.append("archivos", a);

  const cuantas = [...archivos].filter((a) => !/\.ids$/i.test(a.name)).length;
  $("ejecutar").disabled = true;
  mostrarEstado(cuantas > 1 ? `Ejecutando ${cuantas} imágenes… (puede tardar un poco)` : "Ejecutando… (puede tardar un poco)");
  try {
    const r = await api.ejecutar(form);
    const d = await r.json();
    if (!r.ok) {
      const det = d.detail;
      const texto = typeof det !== "string" ? det.mensaje + ":\n" + det.errores.join("\n")
                  : det.startsWith("no se pudo leer el YAML") ? explicarErrorYaml(det) : det;
      mostrarEstado(texto, "mal");
      return;
    }
    mostrarEstado(d.ok ? "Listo." : "Terminó con errores (mirá el detalle de cada imagen).", d.ok ? "ok" : "mal");
    await mostrarResultados(d);
    cargarHistorial();
  } catch (e) {
    mostrarEstado("No se pudo contactar a la API: " + e, "mal");
  } finally {
    $("ejecutar").disabled = false;
  }
}

// ===================== Conectar botones y arrancar =====================
const contenedorDag = $("dag-contenedor");
const contenedorFicha = $("ficha");
if (contenedorDag && contenedorFicha) {
  dag = new DAGVisualizador(contenedorDag, contenedorFicha, {
    onCambiarPasos: async () => {
      dibujarPasos();
      guardarEstado();
      await validar();
    },
    onSeleccionarArista: (indice) => editarPasoEnFicha(indice),
  });
  configurarCallbackPasos(() => sincronizarDagSiActivo());
}

$("switch-vista")?.addEventListener("click", () => {
  modoVisualizacion = modoVisualizacion === "yaml" ? "dag" : "yaml";
  switch_pipeline_visualizacion(modoVisualizacion, contextoDag());
});

document.addEventListener("bioimagelab:pipeline-actualizado", sincronizarDagSiActivo);

$("ejemplo").addEventListener("change", alElegirEjemplo);
$("validar").addEventListener("click", validar);
$("ejecutar").addEventListener("click", ejecutar);
$("bajar-yaml").addEventListener("click", bajarYaml);
$("subir-yaml").addEventListener("click", () => $("archivo-yaml").click());   // abre el selector (oculto)
$("archivo-yaml").addEventListener("change", () => subirYaml(() => { vaciarArmador(); validar(); }));
$("yaml").addEventListener("input", guardarEstado);   // también lo que se edita a mano
iniciarArmador();

recuperarEstado();
dibujarPasos();
cargarEjemplos();
cargarCatalogo();
cargarHistorial();