// dag_visualizador.js — Vista y editor espacial del pipeline (nodos = estado del dato, aristas = método).
// Mantiene el YAML como fuente de verdad: si hay `pasos` del armador los usa; si no, extrae
// un borrador de etapas desde el texto YAML para mostrar el DAG completo.

export class DAGVisualizador {
  constructor(contenedorGrafo, contenedorInspector, callbacks) {
    this.contenedorGrafo = contenedorGrafo;
    this.contenedorInspector = contenedorInspector;
    this.onCambiarPasos = callbacks.onCambiarPasos;
    this.onSeleccionarArista = callbacks.onSeleccionarArista || (() => {});

    this.nodos = new Map();     // id -> { id, etiqueta, tipoDato, x, y, fijado }
    this.aristas = [];          // { id, indicePaso, desde, hacia, paso }
    this.salud = "verde";       // "verde" | "amarillo" | "rojo"
    this.pasosActuales = [];
    this.arrastrando = null;    // { id, dx, dy }

    this._iniciarDrag();
  }

  /**
   * Reconstruye el grafo desde `pasos` o, si está vacío, desde `yamlTexto`.
   */
  sincronizarDesdePasos(pasos, erroresValidacion = 0, yamlTexto = "") {
    const fuente = pasos && pasos.length ? pasos : extraerPasosDesdeYaml(yamlTexto);
    this.pasosActuales = fuente;
    this._construirGrafoTopologico(fuente);
    this.autoLayoutTopDown();
    this.salud = this._calcularSalud(erroresValidacion);
    this.renderizar();
  }

  autoLayoutTopDown() {
    const ancho = Math.max(this.contenedorGrafo.clientWidth || 640, 400);
    const centroX = ancho / 2;
    const pasoY = 120;
    let i = 0;

    for (const nodo of this.nodos.values()) {
      if (!nodo.fijado) {
        nodo.x = centroX;
        nodo.y = 55 + i * pasoY;
      }
      i++;
    }
  }

  moverNodo(id, x, y) {
    const n = this.nodos.get(id);
    if (!n) return;
    n.x = x;
    n.y = y;
    n.fijado = true;
    this.renderizar();
  }

  _construirGrafoTopologico(pasos) {
    const previos = this.nodos;
    this.nodos = new Map();
    this.aristas = [];

    const crearNodo = (id, etiqueta, tipoDato) => {
      const anterior = previos.get(id);
      this.nodos.set(id, {
        id,
        etiqueta,
        tipoDato,
        x: anterior ? anterior.x : 0,
        y: anterior ? anterior.y : 0,
        fijado: anterior ? anterior.fijado : false,
      });
    };

    crearNodo("n0", "Imagen inicial", "IMAGEN");

    pasos.forEach((p, idx) => {
      const desde = `n${idx}`;
      const hacia = `n${idx + 1}`;
      const dominio = p.dominio || "etapa";
      const tipo = dominio === "segmentacion" ? "MASCARA"
                 : dominio === "cuantificacion" ? "TABLA"
                 : dominio === "graficos" ? "FIGURA"
                 : p.tipo === "merge" ? "IMAGEN"
                 : "IMAGEN";
      crearNodo(hacia, `${tipo} (paso ${idx + 1})`, tipo);

      this.aristas.push({
        id: `a${idx}`,
        indicePaso: idx,
        desde,
        hacia,
        paso: p,
      });
    });
  }

  _calcularSalud(erroresValidacion) {
    if (erroresValidacion > 0) return "rojo";
    const splits = this.pasosActuales.filter((p) => p.tipo === "split").length;
    const merges = this.pasosActuales.filter((p) => p.tipo === "merge").length;
    if (splits > merges) return "amarillo";
    return "verde";
  }

  renderizar() {
    const altura = Math.max(320, this.nodos.size * 125 + 40);
    const ancho = Math.max(this.contenedorGrafo.clientWidth || 640, 400);

    this.contenedorGrafo.dataset.salud = this.salud;

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${ancho} ${altura}`);
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", String(altura));
    svg.classList.add("dag-svg");

    const defs = document.createElementNS(svgNS, "defs");
    const marker = document.createElementNS(svgNS, "marker");
    marker.setAttribute("id", "dag-flecha");
    marker.setAttribute("markerWidth", "10");
    marker.setAttribute("markerHeight", "7");
    marker.setAttribute("refX", "9");
    marker.setAttribute("refY", "3.5");
    marker.setAttribute("orient", "auto");
    const poly = document.createElementNS(svgNS, "polygon");
    poly.setAttribute("points", "0 0, 10 3.5, 0 7");
    poly.setAttribute("class", "dag-flecha-punta");
    marker.appendChild(poly);
    defs.appendChild(marker);
    svg.appendChild(defs);

    for (const a of this.aristas) {
      const o = this.nodos.get(a.desde);
      const d = this.nodos.get(a.hacia);
      if (!o || !d) continue;

      const g = document.createElementNS(svgNS, "g");
      g.classList.add("dag-arista");
      g.addEventListener("click", () => this.onSeleccionarArista(a.indicePaso));

      const line = document.createElementNS(svgNS, "line");
      line.setAttribute("x1", String(o.x));
      line.setAttribute("y1", String(o.y + 22));
      line.setAttribute("x2", String(d.x));
      line.setAttribute("y2", String(d.y - 26));
      line.setAttribute("marker-end", "url(#dag-flecha)");

      const label = document.createElementNS(svgNS, "text");
      label.setAttribute("x", String((o.x + d.x) / 2 + 14));
      label.setAttribute("y", String((o.y + d.y) / 2));
      label.textContent = a.paso.dominio ? `${a.paso.dominio}/${a.paso.metodo}` : a.paso.metodo;

      g.append(line, label);
      svg.appendChild(g);
    }

    for (const n of this.nodos.values()) {
      const g = document.createElementNS(svgNS, "g");
      g.classList.add("dag-nodo");
      g.dataset.nodoId = n.id;
      g.setAttribute("transform", `translate(${n.x}, ${n.y})`);

      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("x", "-95");
      rect.setAttribute("y", "-22");
      rect.setAttribute("width", "190");
      rect.setAttribute("height", "44");
      rect.setAttribute("rx", "8");

      const text = document.createElementNS(svgNS, "text");
      text.setAttribute("text-anchor", "middle");
      text.setAttribute("dominant-baseline", "central");
      text.textContent = n.etiqueta;

      g.append(rect, text);
      svg.appendChild(g);
    }

    this.contenedorGrafo.innerHTML = "";
    this.contenedorGrafo.appendChild(svg);
  }

  _iniciarDrag() {
    const puntoSvg = (ev) => {
      const svg = this.contenedorGrafo.querySelector("svg");
      if (!svg) return { x: 0, y: 0 };
      const r = svg.getBoundingClientRect();
      return { x: ev.clientX - r.left, y: ev.clientY - r.top };
    };

    this.contenedorGrafo.addEventListener("pointerdown", (ev) => {
      const g = ev.target.closest(".dag-nodo");
      if (!g) return;
      const id = g.dataset.nodoId;
      const nodo = this.nodos.get(id);
      if (!nodo) return;
      const p = puntoSvg(ev);
      this.arrastrando = { id, dx: nodo.x - p.x, dy: nodo.y - p.y };
      g.setPointerCapture?.(ev.pointerId);
    });

    this.contenedorGrafo.addEventListener("pointermove", (ev) => {
      if (!this.arrastrando) return;
      const p = puntoSvg(ev);
      this.moverNodo(this.arrastrando.id, p.x + this.arrastrando.dx, p.y + this.arrastrando.dy);
    });

    window.addEventListener("pointerup", () => {
      this.arrastrando = null;
    });
  }
}

function extraerPasosDesdeYaml(yamlTexto) {
  if (!yamlTexto || !yamlTexto.trim()) return [];
  const pasos = [];
  let dominioActual = "";

  for (const linea of yamlTexto.split(/\r?\n/)) {
    const bloqueMatch = linea.match(/^\s*-\s+([a-zA-Z0-9_]+)\s*:\s*(.*)$/);
    if (bloqueMatch) {
      const clave = bloqueMatch[1];
      const resto = bloqueMatch[2].trim();
      if (clave === "split") {
        pasos.push({ dominio: "split", metodo: "split", canal: "", tipo: "split" });
        dominioActual = "split";
        continue;
      }
      if (clave === "merge") {
        const nombreMatch = resto.match(/nombre\s*:\s*([a-zA-Z0-9_-]+)/);
        pasos.push({ dominio: "merge", metodo: nombreMatch ? nombreMatch[1] : "merge", canal: "", tipo: "merge" });
        dominioActual = "merge";
        continue;
      }
      dominioActual = clave;
    }

    const metodoMatch = linea.match(/metodo\s*:\s*([a-zA-Z0-9_.-]+)/);
    if (metodoMatch) {
      const canalMatch = linea.match(/canal\s*:\s*([a-zA-Z0-9_.-]+)/);
      const domMatch = linea.match(/dominio\s*:\s*([a-zA-Z0-9_.-]+)/);
      pasos.push({
        dominio: domMatch ? domMatch[1] : (dominioActual || "pipeline"),
        metodo: metodoMatch[1],
        canal: canalMatch ? canalMatch[1] : "",
      });
    }
  }
  return pasos;
}

export function switch_pipeline_visualizacion(modo, ctx) {
  const esDag = modo === "dag";
  ctx.yamlEl.hidden = esDag;
  ctx.dagEl.hidden = !esDag;
  if (esDag) {
    const yamlTexto = ctx.yamlEl && "value" in ctx.yamlEl ? ctx.yamlEl.value : "";
    ctx.visualizador.sincronizarDesdePasos(ctx.pasos, ctx.errores || 0, yamlTexto);
  }
}