// armador.js — El armador de pipelines: buscar un método, completar su ficha y agregarlo como paso.
// Cada cambio regenera el YAML con la API y lo valida.

import * as api from "./api.js";
import { guardarEstado, pasos } from "./estado.js";
import { $, mostrarEstado, valor } from "./util.js";

let catalogo = [];      // todos los métodos (GET /metodos)
let elegido = null;     // ficha del método elegido en el buscador
// Agregar callback opcional para avisar a main.js / DAGVisualizador cuando cambia el pipeline
let alCambiarPasos = () => {};

// Métodos que cambian el tipo de la imagen y la dejan con UN solo canal, renombrado "C<n>".
const CONVERSIONES = ["to_uint8", "to_uint16"];

export async function cargarCatalogo() {
  catalogo = await api.obtenerCatalogo();
  const lista = $("lista-metodos");
  for (const m of catalogo) {
    const op = document.createElement("option");
    op.value = m.dominio + "/" + m.nombre;
    op.label = m.resumen;
    lista.appendChild(op);
  }
}

// Conecta el buscador y el nombre del pipeline. Lo llama main.js una vez al arrancar.
export function iniciarArmador() {
  $("buscar").addEventListener("input", alEscribirEnBuscador);
  $("nombre-pipeline").addEventListener("change", () => { if (pasos.length) actualizarPipeline(); });
}

// Se dispara con cada letra; recién cuando lo escrito coincide con un método de la lista, se muestra su ficha.
async function alEscribirEnBuscador() {
  const texto = $("buscar").value.trim();
  const m = catalogo.find((x) => x.dominio + "/" + x.nombre === texto);
  if (!m || (elegido && elegido.dominio + "/" + elegido.nombre === texto)) return;
  const ficha = $("ficha");
  ficha.innerHTML = "";
  elegido = null;
  const r = await api.obtenerMetodo(m.dominio, m.nombre);
  if (!r.ok) { ficha.innerHTML = '<div class="ficha mal">No existe ese método. Elegilo de la lista.</div>'; return; }
  elegido = await r.json();
  mostrarFicha(elegido);
}

function mostrarFicha(m) {
  const caja = document.createElement("div");
  caja.className = "ficha";

  const titulo = document.createElement("div");
  titulo.innerHTML = `<b class="codigo"></b> → devuelve <b></b>`;
  titulo.children[0].textContent = m.dominio + "/" + m.nombre;
  titulo.children[1].textContent = m.salida;
  caja.appendChild(titulo);

  const resumen = document.createElement("div");
  resumen.className = "vacio";
  resumen.textContent = m.resumen;
  caja.appendChild(resumen);

  caja.appendChild(campo("canal", "canal", canalSugerido(), "número (3) o nombre (C3)"));
  if (hayConversion()) {
    const aviso = document.createElement("div");
    aviso.className = "vacio";
    aviso.textContent = "Ojo: después de to_uint8 / to_uint16 la imagen queda con un solo canal, " +
                        "que se llama C + el número (por ejemplo C3). Por eso te lo completamos así.";
    caja.appendChild(aviso);
  }
  for (const p of m.parametros) {
    const ayuda = p.requerido ? "obligatorio" : "por defecto: " + p.default;
    caja.appendChild(campo("param-" + p.nombre, p.nombre, "", ayuda));
  }

  const boton = document.createElement("button");
  boton.textContent = "Agregar paso";
  boton.className = "principal";
  boton.style.marginTop = "10px";
  boton.addEventListener("click", agregarPaso);
  caja.appendChild(boton);

  const error = document.createElement("div");
  error.id = "error-paso";
  error.className = "mal";
  caja.appendChild(error);

  $("ficha").appendChild(caja);
}

function hayConversion() {
  return pasos.some((p) => CONVERSIONES.includes(p.metodo));
}

// El canal que conviene para el próximo paso: el del último paso, pero si hubo una conversión
// sobre el canal 3, a partir de ahí el canal se llama "C3".
function canalSugerido() {
  let canal = "0";
  for (const p of pasos) {
    if (CONVERSIONES.includes(p.metodo) && typeof p.canal === "number") canal = "C" + p.canal;
    else canal = String(p.canal);
  }
  return canal;
}

function campo(id, etiqueta, valorInicial, ayuda) {
  const fila = document.createElement("div");
  fila.className = "campo";
  const lab = document.createElement("label");
  lab.htmlFor = id;
  lab.textContent = etiqueta;
  const inp = document.createElement("input");
  inp.type = "text";
  inp.id = id;
  inp.value = valorInicial;
  inp.placeholder = ayuda;
  fila.append(lab, inp);
  return fila;
}

function agregarPaso() {
  const error = $("error-paso");
  const canal = valor($("canal").value);
  if (canal === undefined) { error.textContent = "Poné un canal (por ejemplo 0, 3 o C3)."; return; }
  const params = {};
  for (const p of elegido.parametros) {
    const v = valor($("param-" + p.nombre).value);
    if (v === undefined && p.requerido) { error.textContent = `Falta el parámetro obligatorio "${p.nombre}".`; return; }
    if (v !== undefined) params[p.nombre] = v;
  }
  const paso = { metodo: elegido.nombre, dominio: elegido.dominio, canal };
  if (Object.keys(params).length) paso.params = params;
  pasos.push(paso);
  $("buscar").value = "";
  $("ficha").innerHTML = "";
  elegido = null;
  actualizarPipeline();
}

export function dibujarPasos() {
  const lista = $("pasos");
  lista.innerHTML = "";
  $("sin-pasos").style.display = pasos.length ? "none" : "block";
  pasos.forEach((p, i) => {
    const li = document.createElement("li");
    const texto = document.createElement("span");
    const extra = p.params ? " · " + JSON.stringify(p.params) : "";
    texto.textContent = `${p.dominio}/${p.metodo} · canal ${JSON.stringify(p.canal)}${extra}`;
    li.appendChild(texto);
    li.appendChild(botonPaso("↑", "Subir paso", () => mover(i, -1), i === 0));
    li.appendChild(botonPaso("↓", "Bajar paso", () => mover(i, 1), i === pasos.length - 1));
    li.appendChild(botonPaso("✕", "Borrar paso", () => { pasos.splice(i, 1); actualizarPipeline(); }, false));
    lista.appendChild(li);
  });
}

function botonPaso(simbolo, nombre, accion, oculto) {
  const b = document.createElement("button");
  b.textContent = simbolo;
  b.setAttribute("aria-label", nombre);
  b.style.visibility = oculto ? "hidden" : "visible";
  b.addEventListener("click", accion);
  return b;
}

function mover(i, delta) {
  const j = i + delta;
  [pasos[i], pasos[j]] = [pasos[j], pasos[i]];
  actualizarPipeline();
}

// Del DAG-Visualizador

export function configurarCallbackPasos(fn) {
  alCambiarPasos = fn || (() => {});
}

// Reutilizar la ficha existente para editar un paso ya agregado (sin duplicar lógica)
export function editarPasoEnFicha(indice) {
  const p = pasos[indice];
  if (!p) return;
  $("buscar").value = `${p.dominio}/${p.metodo}`;
  alEscribirEnBuscador().then(() => {
    const canalInp = $("canal");
    if (canalInp) canalInp.value = String(p.canal ?? "");
    if (p.params) {
      for (const [k, v] of Object.entries(p.params)) {
        const inp = $("param-" + k);
        if (inp) inp.value = typeof v === "string" ? v : JSON.stringify(v);
      }
    }
  });
}

// Cada cambio en los pasos: se regenera el YAML con la API y se valida.
async function actualizarPipeline() {
  dibujarPasos();
  if (!pasos.length) { $("yaml").value = ""; mostrarEstado(""); guardarEstado(); return; }
  const r = await api.yamlDesdePasos($("nombre-pipeline").value.trim() || "mi_pipeline", pasos);
  if (!r.ok) { mostrarEstado("No se pudo generar el YAML (revisá los valores de los pasos).", "mal"); return; }
  $("yaml").value = (await r.json()).yaml;
  guardarEstado();
  $("validar").click();
  alCambiarPasos();
}