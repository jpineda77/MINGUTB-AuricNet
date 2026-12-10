/* app.js — interfaz del servidor local.
 *
 * Aqui el modelo corre en Python, del otro lado de /api/predecir. Este archivo
 * solo arma la peticion y dibuja la respuesta, de modo que no hay ninguna
 * logica de senal duplicada: lo que se muestra es exactamente lo que calculo el
 * mismo codigo que produjo las metricas del documento.
 *
 * La contrapartida de esa via es lo que la version autonoma en HTML no puede
 * hacer: leer DICOM y digitalizar un ECG impreso en PDF o en foto.
 */
'use strict';

const $ = s => document.querySelector(s);
const nf = (v, d) => Number(v).toLocaleString('es-CO',
  { minimumFractionDigits: d, maximumFractionDigits: d });

/* Significado y numero de decimales de cada descriptor de HRV. Los tres
 * marcados son los mas discriminativos de los trece. */
const SIGNIFICADO = {
  n_latidos:            ['Latidos detectados en los 10 s', 0, false],
  frecuencia_cardiaca:  ['Frecuencia cardiaca, en latidos por minuto', 1, false],
  rr_medio:             ['Duración media del intervalo RR, en ms', 1, false],
  sdnn:                 ['Desviación de los intervalos RR: dispersión global', 1, true],
  rmssd:                ['Diferencia media entre latidos consecutivos', 1, true],
  pnn50:                ['Fracción de intervalos que cambian más de 50 ms', 3, true],
  cv_rr:                ['Dispersión relativa (SDNN ÷ RR medio)', 3, false],
  entropia_shannon_rr:  ['Reparto de los RR entre 8 rangos: 0 regular, 1 caótico', 3, false],
  entropia_muestral:    ['Impredecibilidad de la serie RR', 3, false],
  poincare_sd1:         ['Dispersión latido a latido (corto plazo)', 1, false],
  poincare_sd2:         ['Dispersión a largo plazo', 1, false],
  poincare_ratio:       ['SD1 ÷ SD2: cerca de 1, nube difusa (fibrilación)', 3, true],
  indice_irregularidad: ['Cambio típico entre latidos, relativo al RR medio', 3, false],
};

let ultimo = null;          // ultima respuesta, para redibujar al cambiar de tamaño

// ------------------------------------------------------------------- estado
function mensaje(txt, cargando) {
  const e = $('#estado');
  $('#estado_txt').textContent = txt;
  e.querySelector('.giro').style.display = cargando === false ? 'none' : 'block';
  e.classList.add('visible');
  if (cargando === false) setTimeout(() => e.classList.remove('visible'), 2400);
}
function ocultarMensaje() { $('#estado').classList.remove('visible'); }

function avisos(lista) {
  const c = $('#avisos');
  c.innerHTML = '';
  for (const a of lista) {
    if (!a.html) continue;
    const d = document.createElement('div');
    d.className = 'aviso ' + (a.tipo || 'info');
    d.innerHTML = a.html;
    c.appendChild(d);
  }
}

// -------------------------------------------------------------------- envio
async function enviar(file) {
  mensaje(`Analizando ${file.name}…`);
  const datos = new FormData();
  datos.append('archivo', file);

  let r, cuerpo;
  try {
    r = await fetch('/api/predecir', { method: 'POST', body: datos });
    cuerpo = await r.json();
  } catch (err) {
    ocultarMensaje();
    avisos([{ tipo: 'mal', html:
      `No se pudo contactar el servidor: ${err.message}. ¿Sigue corriendo ` +
      `<code>python -m webapp.app</code>?` }]);
    return;
  }
  ocultarMensaje();

  if (!r.ok) {
    $('#resultado').hidden = true;
    avisos([{ tipo: 'mal', html: cuerpo.error || `Error ${r.status}.` }]);
    return;
  }
  ultimo = cuerpo;
  render(cuerpo);
}

// ------------------------------------------------------------------- pintado
function render(d) {
  const lista = [{ tipo: 'info', html:
    `<b>${d.archivo}</b> · formato ${d.formato}.` }];
  if (d.aviso) lista.push({ tipo: 'ojo', html: d.aviso });
  avisos(lista);

  $('#resultado').hidden = false;

  // ---------------------------------------------------- origen del archivo
  const sello = $('#sello_formato');
  sello.textContent = d.formato;
  sello.className = 'sello ' + d.formato.toLowerCase();

  $('#t_dicom').hidden = !d.dicom;
  if (d.dicom) pintarMeta('#meta_dicom', [
    ['Clase SOP', d.dicom.sop_class],
    ['Equipo', d.dicom.equipo],
    ['Frecuencia original', d.dicom.fs_original + ' Hz'],
    ['Duración original', d.dicom.duracion_original_s + ' s'],
    ['Canales en el archivo', d.dicom.canales_archivo],
    ['Derivaciones presentes', (d.dicom.derivaciones_presentes || []).join(', ') || '—'],
    ['Derivaciones derivadas', (d.dicom.derivaciones_derivadas || []).join(', ') || '—'],
    ['Derivaciones ausentes', (d.dicom.derivaciones_ausentes || []).join(', ') || 'ninguna'],
    ['Unidades', d.dicom.unidades],
  ]);

  $('#t_imagen').hidden = !d.imagen;
  if (d.imagen) {
    $('#sello_imagen').textContent = d.imagen.origen || 'imagen';
    pintarMeta('#meta_imagen', [
      ['Formato detectado', d.imagen.layout],
      ['Escala', d.imagen.px_por_mm + ' px/mm'],
      ['Confianza de la extracción', d.imagen.confianza],
      ['Tira de ritmo', d.imagen.tira_ritmo || 'no detectada'],
      ['Tiempo continuo real', d.imagen.duracion_util_s + ' s'],
      ['Segundos por derivación', resumirSegundos(d.imagen.segundos_por_derivacion)],
      ['Derivaciones extraídas', (d.imagen.derivaciones_extraidas || []).length],
      ['Derivaciones ausentes', (d.imagen.derivaciones_ausentes || []).join(', ') || 'ninguna'],
    ]);
    // La ausencia de tira de ritmo es la diferencia entre un resultado con
    // reservas y uno que no significa nada: se dice aqui y no en una nota al pie.
    $('#aviso_imagen').innerHTML = d.imagen.tira_ritmo
      ? `<div class="aviso ojo">Las medidas de RR se calculan sobre la tira de
         ritmo (${d.imagen.tira_ritmo}), que sí tiene tiempo continuo real, pero
         arrastran el error de la digitalización.</div>`
      : `<div class="aviso mal">No se detectó tira de ritmo en la hoja. Ninguna
         derivación tiene los 10 s continuos que el modelo necesita: se repiten
         los 2,5 s del formato 3×4, con la periodicidad artificial que eso
         implica. <b>El resultado no es interpretable.</b></div>`;
    if (d.imagen.preview_png_b64) {
      $('#preview').src = 'data:image/png;base64,' + d.imagen.preview_png_b64;
      $('#preview').hidden = false;
    } else { $('#preview').hidden = true; }
  }

  // ---------------------------------------------------------------- veredicto
  const p = d.prediccion;
  const positivo = p.clase_indice === 1;

  $('#prob').textContent = p.probabilidad >= 0.9995 ? '>0,999'
    : p.probabilidad < 0.0005 ? '<0,001' : nf(p.probabilidad, 3);
  const arco = $('#arco'), largo = 2 * Math.PI * 55;
  arco.style.strokeDashoffset = String(largo * (1 - Math.min(p.probabilidad, 1)));
  arco.style.stroke = positivo ? 'var(--rojo)' : 'var(--verde)';

  const cl = $('#clase');
  cl.textContent = p.clase;
  cl.className = 'clase ' + (positivo ? 'si' : 'no');

  const pTexto = p.probabilidad < 1e-4 ? 'menor que 0,0001'
               : p.probabilidad > 1 - 1e-4 ? 'mayor que 0,9999'
               : nf(p.probabilidad, 4);
  $('#expl').innerHTML =
    `La probabilidad de «${p.clases[1]}» (${pTexto}) está ` +
    `<b>por ${positivo ? 'encima' : 'debajo'}</b> del umbral ${nf(p.umbral, 4)}, ` +
    `de modo que el modelo clasifica el registro como «${p.clase}».`;

  const lleno = $('#lleno');
  lleno.style.width = (Math.min(p.probabilidad, 1) * 100) + '%';
  lleno.style.background = positivo ? 'var(--rojo)' : 'var(--verde)';
  $('#marca_umbral').style.left = (p.umbral * 100) + '%';
  $('#pie_umbral').textContent = 'umbral ' + nf(p.umbral, 3);

  const fr = $('#fragil');
  fr.hidden = p.margen >= 0.05;
  if (!fr.hidden) {
    fr.innerHTML = `<b>Decisión frágil.</b> La probabilidad queda a ` +
      `${nf(p.margen, 4)} del umbral. Un cambio menor en la señal —otro latido ` +
      `detectado, un artefacto— puede llevarla al otro lado. Este resultado no ` +
      `sostiene por sí solo ninguna conclusión.`;
  }

  $('#ficha').innerHTML = [
    ['Modelo', d.modelo.nombre],
    ['Derivaciones', Array.isArray(d.modelo.derivaciones)
      ? d.modelo.derivaciones.join(', ') : d.modelo.derivaciones],
    ['Corrida', `<code>${d.modelo.run}</code>`],
    ['Umbral', `${nf(p.umbral, 4)} (Youden sobre validación)`],
    ['Margen al umbral', nf(p.margen, 4)],
  ].map(([k, v]) => `<span><b>${k}:</b> ${v}</span>`).join('');

  // Por que este modelo y no el otro. Sin esto, que la aplicacion cambie de
  // modelo segun el formato del archivo parece arbitrario.
  $('#motivo_modelo').textContent = 'Elección del modelo — ' + d.modelo.motivo + '.';

  // ------------------------------------------------------------------ hrv
  const cuerpo = $('#tabla_hrv tbody');
  cuerpo.innerHTML = '';
  const orden = d.hrv_orden || Object.keys(d.hrv || {});
  $('#t_hrv').hidden = !orden.length;
  for (const n of orden) {
    const [sig, dec, clave] = SIGNIFICADO[n] || [n, 3, false];
    const tr = document.createElement('tr');
    if (clave) tr.className = 'clave';
    tr.innerHTML = `<td>${n.replace(/_/g, ' ')}</td>` +
                   `<td class="num">${nf(d.hrv[n], dec)}</td>` +
                   `<td class="sig">${sig}</td>`;
    cuerpo.appendChild(tr);
  }

  const fi = d.hrv_fiabilidad;
  if (fi && fi.motivos && fi.motivos.length) {
    $('#fiabilidad').innerHTML =
      `<div class="aviso ${fi.nivel === 'baja' ? 'mal' : 'ojo'}">` +
      `<b>Fiabilidad ${fi.nivel}</b> de las medidas de RR.<ul>` +
      fi.motivos.map(x => `<li>${x}</li>`).join('') + `</ul></div>`;
  } else if (fi) {
    $('#fiabilidad').innerHTML =
      `<div class="aviso info">Medidas de RR en condiciones comparables a las ` +
      `del entrenamiento: ${nf(fi.duracion_s, 1)} s continuos a ` +
      `${nf(fi.fs_origen, 0)} Hz.</div>`;
  }

  dibujar();
}

function pintarMeta(sel, pares) {
  $(sel).innerHTML = pares
    .filter(([, v]) => v !== undefined && v !== null && v !== '')
    .map(([k, v]) => `<div><span class="k">${k}</span><span class="v">${v}</span></div>`)
    .join('');
}

// ------------------------------------------------------------------- trazado
function estilo(n) {
  return getComputedStyle(document.documentElement).getPropertyValue(n).trim();
}

function dibujar() {
  if (!ultimo) return;
  const t = ultimo.trazado;
  const c = $('#lienzo');
  const filaAlto = 72;
  const dpr = window.devicePixelRatio || 1;
  const ancho = c.clientWidth || 900;
  const alto = filaAlto * t.datos.length + 14;
  c.width = Math.round(ancho * dpr);
  c.height = Math.round(alto * dpr);
  c.style.height = alto + 'px';
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, ancho, alto);

  const mi = 38, md = 8, w = ancho - mi - md;
  const verPicos = $('#ver_picos').checked;
  const n = t.datos[0].length;
  const segundos = n / t.fs;

  for (let d = 0; d < t.datos.length; d++) {
    const senal = t.datos[d];
    const y0 = 7 + d * filaAlto, h = filaAlto - 10;
    rejilla(g, mi, y0, w, h, segundos);

    // Escala por percentil y no por maximo: un artefacto puntual aplastaria
    // el resto del trazado hasta hacerlo ilegible.
    const abs = senal.map(Math.abs).sort((a, b) => a - b);
    const amp = Math.max(abs[Math.floor(abs.length * 0.995)] * 1.15, 1e-6);
    const cy = y0 + h / 2;

    if (verPicos) {
      g.strokeStyle = estilo('--rojo'); g.lineWidth = 0.9; g.globalAlpha = 0.3;
      g.beginPath();
      for (const p of t.picos_r) {
        const px = mi + w * (p / (n - 1));
        g.moveTo(px, y0); g.lineTo(px, y0 + h);
      }
      g.stroke(); g.globalAlpha = 1;
    }

    g.strokeStyle = estilo('--trazo'); g.lineWidth = 1;
    g.beginPath();
    const porPx = n / w;
    for (let px = 0; px < w; px++) {
      const a = Math.floor(px * porPx), b = Math.min(n, Math.floor((px + 1) * porPx) + 1);
      let lo = Infinity, hi = -Infinity;
      for (let i = a; i < b; i++) { const v = senal[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
      if (lo === Infinity) continue;
      const cx = mi + px;
      const yh = cy - (hi / amp) * (h / 2), yl = cy - (lo / amp) * (h / 2);
      if (px === 0) g.moveTo(cx, yh);
      g.lineTo(cx, yh);
      if (yh !== yl) g.lineTo(cx, yl);
    }
    g.stroke();

    g.fillStyle = estilo('--tinta2');
    g.font = '600 11px ' + estilo('--sans');
    g.textAlign = 'right';
    g.fillText(t.derivaciones[d], mi - 6, cy + 4);
  }
}

/** Rejilla de papel de ECG. */
function rejilla(g, x0, y0, ancho, alto, segundos) {
  g.save();
  g.strokeStyle = estilo('--rejilla2'); g.lineWidth = 0.5;
  g.beginPath();
  for (let t = 0; t <= segundos * 25; t++) {
    const x = x0 + ancho * (t / (segundos * 25));
    g.moveTo(x, y0); g.lineTo(x, y0 + alto);
  }
  for (let i = 0; i <= 20; i++) {
    g.moveTo(x0, y0 + i * alto / 20); g.lineTo(x0 + ancho, y0 + i * alto / 20);
  }
  g.stroke();
  g.strokeStyle = estilo('--rejilla'); g.lineWidth = 0.8;
  g.beginPath();
  for (let t = 0; t <= segundos * 5; t++) {
    const x = x0 + ancho * (t / (segundos * 5));
    g.moveTo(x, y0); g.lineTo(x, y0 + alto);
  }
  for (let i = 0; i <= 4; i++) {
    g.moveTo(x0, y0 + i * alto / 4); g.lineTo(x0 + ancho, y0 + i * alto / 4);
  }
  g.stroke();
  g.restore();
}

// ------------------------------------------------------------------ arranque
document.addEventListener('DOMContentLoaded', () => {
  const zona = $('#zona'), inp = $('#archivo');
  zona.addEventListener('click', () => inp.click());
  inp.addEventListener('change', () => { if (inp.files[0]) enviar(inp.files[0]); });
  ['dragenter', 'dragover'].forEach(e => zona.addEventListener(e, ev => {
    ev.preventDefault(); zona.classList.add('encima');
  }));
  ['dragleave', 'drop'].forEach(e => zona.addEventListener(e, ev => {
    ev.preventDefault(); zona.classList.remove('encima');
  }));
  zona.addEventListener('drop', ev => {
    const f = ev.dataTransfer.files[0];
    if (f) enviar(f);
  });

  $('#ver_picos').addEventListener('change', dibujar);

  let temporizador;
  window.addEventListener('resize', () => {
    clearTimeout(temporizador);
    temporizador = setTimeout(dibujar, 180);
  });
});

/* El servidor envia los segundos reales como un objeto {derivacion: segundos}.
   Volcarlo directo imprime "[object Object]". Se agrupan las derivaciones que
   comparten duracion, que es lo informativo: en un 3x4 son 2,5 s en once y
   10 s en la tira de ritmo. */
function resumirSegundos(mapa) {
  if (!mapa || typeof mapa !== 'object') return '—';
  const grupos = {};
  for (const [der, s] of Object.entries(mapa)) {
    const k = Number(s).toFixed(1).replace('.', ',');
    (grupos[k] = grupos[k] || []).push(der);
  }
  const partes = Object.entries(grupos)
    .sort((a, b) => Number(b[0].replace(',', '.')) - Number(a[0].replace(',', '.')))
    .map(([s, ders]) => ders.length > 3
        ? `${s} s en ${ders.length} derivaciones`
        : `${s} s en ${ders.join(', ')}`);
  return partes.join(' · ');
}
