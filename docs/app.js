// Démo super-résolution spatio-temporelle sur iPhone (Safari, GPU via WebGL2).
//   caméra 1080p -> image dégradée 480x270 à 15 FPS
//   vue 1 : dégradé, 15 FPS
//   vue 2 : SR spatiale x2 + temporelle x2 (30 FPS)
//   vue 3 : SR spatiale x4 + temporelle x4 (60 FPS)
// Semaine 2 : interpolation temporelle naïve (répétition / mélange) pour montrer les problèmes
// de déplacement et d'occlusion, qui seront traités ensuite par un réseau d'interpolation.
import { ESPCN, compile, makeTex, makeFbo } from "./espcn_gl.js?v=12";

const LR_FPS = 15;   // cadence de la vidéo dégradée
const DOWN = 4;      // facteur de dégradation spatiale (1080p -> 480x270)
const ZOOMS = [1, 2, 4];
const RIGHTS = ["x4", "x2", "orig"];          // ce qui est affiché à droite de la ligne (mode rideau)
const METHODS = ["blend", "repeat"];          // interpolation temporelle
const METHOD_NAMES = { blend: "Mélange", repeat: "Répétition" };
const TFACTOR = { lr: 1, x2: 2, x4: 4 };      // images affichées par image dégradée
// Options de diagnostic dans l'adresse : ?sr=0 (sans réseau), ?up=0 (caméra figée), ?cap=720 (capture 720p)
const Q = new URLSearchParams(location.search);
const OPT = { sr: Q.get("sr") !== "0", up: Q.get("up") !== "0", cap: Q.get("cap") === "720" ? 720 : 1080 };
const MEASURE_EVERY = 60;  // mesure des temps GPU toutes les 60 images dégradées (~4 s) : une mesure bloque le GPU
// Le travail d'une image dégradée (copie caméra + SR x2 + SR x4, ~70 passes GPU) est réparti à coût égal
// sur SPREAD images d'écran (sur les 4 disponibles à 60 Hz) pour ne jamais dépasser 16,7 ms par image.
const SPREAD = Math.max(1, parseInt(Q.get("tpf") || "3", 10));
const MEASURE = Q.get("m") !== "0";   // ?m=0 : pas de mesure des temps GPU (démo sans à-coups)

const $ = (id) => document.getElementById(id);
const canvas = $("c");
const video = $("v");
let gl, nets = {}, models = {}, progs = {}, tex = {}, fbo = {};
let lrW = 0, lrH = 0, vidW = 0, vidH = 0;
let running = false;
const ui = { wipe: false, split: 0.5, zoom: 0, right: 0, method: 0 };
const stats = { disp: 0, cam: 0, lr: 0, ms2: 0, ms4: 0, frameMs: 0, upMs: 0, camReal: 0, vfps: { lr: 0, x2: 0, x4: 0 } };
let uploaded = false, rvfcCount = 0, nLR = 0, nStart = 0, barH = 0, lastLabels = 0, curViews = null;
let lrIdx = { prev: 0, cur: 1, work: 2 }, queue = [], pairStart = 0;
const counters = { disp: 0, cam: 0, lr: 0, t: performance.now(), views: { lr: 0, x2: 0, x4: 0 } };
const lastShown = { lr: "", x2: "", x4: "" };   // pour compter les images réellement différentes par vue

const DOWN_FS = `#version 300 es
precision highp float;
uniform sampler2D u_vid; uniform vec2 u_vidSize; uniform vec2 u_lrSize;
out vec4 o;
void main(){
  vec2 f = u_vidSize / u_lrSize;           // ex. 4x4 pixels source par pixel dégradé
  int n = int(min(ceil(max(f.x, f.y)), 8.0));
  vec2 base = floor(gl_FragCoord.xy) * f;  // ligne 0 = haut (pas de retournement)
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 8; i++) { if (i >= n) break;
    for (int j = 0; j < 8; j++) { if (j >= n) break;
      acc += texture(u_vid, (base + (vec2(j, i) + 0.5) / float(n) * f) / u_vidSize).rgb; } }
  o = vec4(acc / float(n * n), 1.0);         // moyenne = réduction "par zones"
}`;

// Affiche le mélange de deux images : (1 - t) * A + t * B. t = 0 -> image A seule.
const MIX_FS = `#version 300 es
precision highp float;
uniform sampler2D u_a; uniform sampler2D u_b; uniform float u_t;
uniform vec2 u_size; uniform vec4 u_view; uniform float u_canvasH; uniform int u_nearest; uniform vec4 u_crop;
out vec4 o;
vec3 fetch(sampler2D s, vec2 f){
  if (u_nearest == 1) return texelFetch(s, clamp(ivec2(f * u_size), ivec2(0), ivec2(u_size) - 1), 0).rgb;
  return texture(s, f).rgb;
}
void main(){
  vec2 f = vec2(gl_FragCoord.x - u_view.x, (u_canvasH - gl_FragCoord.y) - u_view.y) / u_view.zw;
  f = u_crop.xy + f * u_crop.zw;
  vec3 a = fetch(u_a, f);
  o = vec4(u_t > 0.0 ? mix(a, fetch(u_b, f), u_t) : a, 1.0);
}`;

function setStatus(msg, err = false) {
  $("status").textContent = msg;
  $("status").style.color = err ? "#ff6b6b" : "#ddd";
}

async function loadModels() {
  for (const s of [2, 4]) {
    const r = await fetch(`models/espcn_x${s}.json`);
    if (!r.ok) throw new Error(`models/espcn_x${s}.json introuvable (lance src/scripts/export_web.py)`);
    models[s] = await r.json();
  }
}

function initGL() {
  gl = canvas.getContext("webgl2", { antialias: false, alpha: false, preserveDrawingBuffer: false });
  if (!gl) throw new Error("WebGL2 non disponible sur ce navigateur");
  if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float"))
    throw new Error("Textures flottantes non supportées (EXT_color_buffer_float)");
  progs.down = compile(gl, DOWN_FS);
  progs.mix = compile(gl, MIX_FS);
  const u = (n) => gl.getUniformLocation(progs.mix, n);
  progs.mixLoc = { a: u("u_a"), b: u("u_b"), t: u("u_t"), size: u("u_size"), view: u("u_view"),
    canvasH: u("u_canvasH"), nearest: u("u_nearest"), crop: u("u_crop") };
  tex.vid = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex.vid);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  tex.sync = makeTex(gl, 1, 1, { internal: gl.RGBA8, type: gl.UNSIGNED_BYTE });
  fbo.sync = makeFbo(gl, tex.sync);
}

// (Re)crée les réseaux quand la taille de la vidéo change (ex. rotation du téléphone).
function ensureSize() {
  if (video.videoWidth === vidW && video.videoHeight === vidH) return;
  vidW = video.videoWidth; vidH = video.videoHeight;
  lrW = Math.floor(vidW / DOWN); lrH = Math.floor(vidH / DOWN);
  // 3 images dégradées en anneau : précédente / actuelle (affichées) / en cours de calcul
  tex.lr = [0, 1, 2].map(() => makeTex(gl, lrW, lrH, { filter: gl.LINEAR }));
  fbo.lr = tex.lr.map((t) => makeFbo(gl, t));
  nets[2] = new ESPCN(gl, models[2], lrW, lrH);
  nets[4] = new ESPCN(gl, models[4], lrW, lrH);
  nLR = 0; nStart = 0; queue = []; lrIdx = { prev: 0, cur: 1, work: 2 };
}

function gpuSync() {  // force la fin des calculs GPU pour mesurer le temps réel
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.sync);
  gl.viewport(0, 0, 1, 1);
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
}

// Copie de l'image caméra vers le GPU + dégradation volontaire (1080p -> 480x270) dans la texture i.
function uploadDown(i, measure = false) {
  if (OPT.up || !uploaded) {
    if (measure) gpuSync();
    const tu = performance.now();
    gl.bindTexture(gl.TEXTURE_2D, tex.vid);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
    if (measure) { gpuSync(); const d = performance.now() - tu; stats.upMs = stats.upMs ? 0.7 * stats.upMs + 0.3 * d : d; }
    uploaded = true;
  }
  gl.useProgram(progs.down);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.lr[i]);
  gl.viewport(0, 0, lrW, lrH);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.vid);
  gl.uniform1i(gl.getUniformLocation(progs.down, "u_vid"), 0);
  gl.uniform2f(gl.getUniformLocation(progs.down, "u_vidSize"), vidW, vidH);
  gl.uniform2f(gl.getUniformLocation(progs.down, "u_lrSize"), lrW, lrH);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// Le nouveau trio (dégradé, SR x2, SR x4) devient visible d'un coup : l'interpolation repart de t = 0.
function commitAll() {
  lrIdx = { prev: lrIdx.cur, cur: lrIdx.work, work: lrIdx.prev };
  if (OPT.sr) { nets[2].commit(); nets[4].commit(); }
  pairStart = performance.now();
  nLR++; counters.lr++;
}

// Prépare le travail d'une nouvelle image dégradée (15 fois par seconde).
function startPipeline() {
  const w = lrIdx.work, lr = tex.lr[w];
  const measure = MEASURE && (nStart++ % MEASURE_EVERY) === 0;
  if (measure && OPT.sr) {
    // de temps en temps : tout d'un coup, avec mesure des temps GPU réels
    uploadDown(w, true);
    gpuSync();
    const t = performance.now();
    for (const f of nets[2].tasks(lr)) f.fn();
    gpuSync();
    const t2 = performance.now();
    for (const f of nets[4].tasks(lr)) f.fn();
    gpuSync();
    const t4 = performance.now();
    stats.ms2 = stats.ms2 ? 0.7 * stats.ms2 + 0.3 * (t2 - t) : t2 - t;
    stats.ms4 = stats.ms4 ? 0.7 * stats.ms4 + 0.3 * (t4 - t2) : t4 - t2;
    commitAll();
    return;
  }
  const tasks = [{ fn: () => uploadDown(w), w: 8 * vidW * vidH / 16 }];   // coût estimé de la copie + réduction
  if (OPT.sr) tasks.push(...nets[2].tasks(lr), ...nets[4].tasks(lr));
  // Découpage en EXACTEMENT SPREAD paquets de coût égal (une passe va dans le paquet où tombe son milieu)
  const total = tasks.reduce((a, t) => a + t.w, 0);
  queue = Array.from({ length: SPREAD }, () => []);
  let cum = 0;
  for (const t of tasks) {
    const k = Math.min(SPREAD - 1, Math.floor((cum + t.w / 2) / (total / SPREAD)));
    queue[k].push(t); cum += t.w;
  }
  queue = queue.filter((c) => c.length);
}

// Exécute le paquet de passes GPU prévu pour cette image d'écran ; après le dernier, l'image est publiée.
function runQueue() {
  if (!queue.length) return;
  for (const t of queue.shift()) t.fn();
  if (!queue.length) commitAll();
}

function fit(cw, ch, a) {  // plus grand rectangle de ratio a dans cw x ch
  const w = Math.min(cw, ch * a);
  return [Math.floor(w), Math.floor(w / a)];
}

function layout() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);  // rendu en x2 max : 2x moins de pixels qu'en x3
  const cw = Math.round(canvas.clientWidth * dpr), chTot = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== cw || canvas.height !== chTot) { canvas.width = cw; canvas.height = chTot; }
  const ch = chTot - Math.round(barH * dpr);  // zone utile au-dessus de la barre de boutons
  const a = vidW / vidH, gap = 6 * dpr;
  if (ui.wipe) {
    const [w, h] = fit(cw, ch, a);
    return { views: [[Math.round((cw - w) / 2), Math.round((ch - h) / 2), w, h]], ch: chTot, dpr };
  }
  // 3 vues en colonne ou en ligne : on garde la disposition qui donne les plus grandes vues
  const colW = Math.min(cw, ((ch - 2 * gap) / 3) * a), rowW = Math.min((cw - 2 * gap) / 3, ch * a);
  const vertical = colW >= rowW, w = Math.floor(vertical ? colW : rowW), h = Math.floor(w / a);
  const views = [];
  for (let i = 0; i < 3; i++) {
    const x = vertical ? (cw - w) / 2 : (cw - 3 * w - 2 * gap) / 2 + i * (w + gap);
    const y = vertical ? (ch - 3 * h - 2 * gap) / 2 + i * (h + gap) : (ch - h) / 2;
    views.push([Math.round(x), Math.round(y), w, h]);
  }
  return { views, ch: chTot, dpr };
}

function cropRect() {  // zoom numérique centré
  const s = 1 / ZOOMS[ui.zoom];
  return [(1 - s) / 2, (1 - s) / 2, s, s];
}

function drawMix(a, b, t, size, view, canvasH, nearest, crop) {
  const L = progs.mixLoc;
  gl.useProgram(progs.mix);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, a); gl.uniform1i(L.a, 0);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, b); gl.uniform1i(L.b, 1);
  gl.uniform1f(L.t, t);
  gl.uniform2f(L.size, size[0], size[1]);
  gl.uniform4f(L.view, ...view);
  gl.uniform1f(L.canvasH, canvasH);
  gl.uniform1i(L.nearest, nearest ? 1 : 0);
  gl.uniform4f(L.crop, ...crop);
  gl.viewport(view[0], canvasH - view[1] - view[3], view[2], view[3]);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// Position temporelle de l'image affichée pour une vue : t dans [0, 1) entre l'image précédente
// et l'image actuelle, arrondi à la cadence de la vue (x2 : 0 ou 0,5 ; x4 : 0, 0,25, 0,5, 0,75).
function viewTime(kind, phase) {
  const k = TFACTOR[kind] || 1;
  return Math.min(Math.floor(phase * k), k - 1) / k;
}

function drawContent(kind, view, ch, crop, phase) {
  if (kind === "orig") { drawMix(tex.vid, tex.vid, 0, [vidW, vidH], view, ch, false, crop); return; }
  const tq = viewTime(kind, phase);
  const t = METHODS[ui.method] === "repeat" ? 0 : tq;   // répétition : on garde l'image précédente
  const key = `${nLR}:${t}`;                            // image réellement différente ?
  if (lastShown[kind] !== key) { lastShown[kind] = key; counters.views[kind]++; }
  // L'interpolation va de l'image précédente (t = 0) à l'image actuelle (t = 1) : une image de retard.
  if (kind === "lr") drawMix(tex.lr[lrIdx.prev], tex.lr[lrIdx.prev], 0, [lrW, lrH], view, ch, true, crop);
  else {
    const n = nets[kind === "x2" ? 2 : 4];
    drawMix(n.prevTex, n.outTex, t, [n.outW, n.outH], view, ch, false, crop);
  }
}

function labelFor(kind) {
  const m = METHOD_NAMES[METHODS[ui.method]];
  if (kind === "lr") return `Dégradé ${lrW}×${lrH} · ${stats.vfps.lr.toFixed(0)} FPS`;
  if (kind === "x2") return `×2 ${lrW * 2}×${lrH * 2} · ${stats.vfps.x2.toFixed(0)} FPS · ${m} · SR ${stats.ms2.toFixed(1)} ms`;
  if (kind === "x4") return `×4 ${lrW * 4}×${lrH * 4} · ${stats.vfps.x4.toFixed(0)} FPS · ${m} · SR ${stats.ms4.toFixed(1)} ms`;
  return `Original ${vidW}×${vidH}`;
}

function placeLabel(el, x, y, text, right = false) {
  if (!showLabels) return;
  el.style.display = "block";
  el.textContent = text;
  el.style.left = right ? "" : x + "px";
  el.style.right = right ? x + "px" : "";
  el.style.top = y + "px";
}

let lastLR = -1e9, lastVidTime = -1, showLabels = true, lastFrame = 0, dtFrame = 1000 / 60;
function frame(now) {
  if (!running) return;
  requestAnimationFrame(frame);
  if (video.readyState < 2 || !video.videoWidth) return;
  const tFrame = performance.now();
  if (lastFrame) dtFrame = 0.9 * dtFrame + 0.1 * Math.min(now - lastFrame, 100);  // durée d'une image d'écran
  lastFrame = now;
  showLabels = now - lastLabels > 250;   // textes mis à jour 4 fois par seconde seulement
  if (showLabels) lastLabels = now;
  ensureSize();
  counters.disp++;
  if (video.currentTime !== lastVidTime) { lastVidTime = video.currentTime; counters.cam++; }
  const period = 1000 / LR_FPS;
  // Nouvelle image dégradée 15 fois par seconde. On la lance dès que l'échéance tombe dans la
  // demi-image d'écran à venir : sinon, à 48 Hz par ex., on attendrait un affichage de trop (12 FPS).
  if (!queue.length && now - lastLR >= period - dtFrame / 2) {
    lastLR = now - lastLR < 2 * period ? lastLR + period : now;  // cadence régulière
    startPipeline();
  }
  runQueue();
  if (nLR < 2) return;  // il faut deux images pour interpoler
  // position entre l'image précédente (0) et l'actuelle (1), comptée depuis leur mise à disposition
  const phase = Math.min(Math.max((performance.now() - pairStart) / period, 0), 0.999);
  const { views, ch, dpr } = layout();
  curViews = { views, dpr };
  const crop = cropRect();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.disable(gl.SCISSOR_TEST);
  gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);

  if (ui.wipe) {
    const v = views[0], x = v[0] + Math.round(v[2] * ui.split), right = RIGHTS[ui.right];
    const yGL = ch - v[1] - v[3];
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(v[0], yGL, x - v[0], v[3]);            // gauche : dégradé
    drawContent("lr", v, ch, crop, phase);
    gl.scissor(x, yGL, v[0] + v[2] - x, v[3]);        // droite : SR ou original
    drawContent(right, v, ch, crop, phase);
    gl.scissor(x - Math.round(dpr), yGL, Math.max(2, Math.round(2 * dpr)), v[3]);  // ligne blanche
    gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.disable(gl.SCISSOR_TEST);
    placeLabel($("l0"), v[0] / dpr + 8, v[1] / dpr + 8, labelFor("lr"));
    placeLabel($("l1"), (canvas.width - v[0] - v[2]) / dpr + 8, v[1] / dpr + 8, labelFor(right), true);
    if (showLabels) $("l2").style.display = "none";
  } else {
    ["lr", "x2", "x4"].forEach((k, i) => drawContent(k, views[i], ch, crop, phase));
    ["l0", "l1", "l2"].forEach((id, i) =>
      placeLabel($(id), views[i][0] / dpr + 6, views[i][1] / dpr + 6, labelFor(["lr", "x2", "x4"][i])));
  }

  if (now - counters.t >= 1000) {
    const s = (now - counters.t) / 1000;
    stats.disp = counters.disp / s; stats.cam = counters.cam / s; stats.lr = counters.lr / s;
    stats.camReal = rvfcCount / s; rvfcCount = 0;
    for (const k of ["lr", "x2", "x4"]) { stats.vfps[k] = counters.views[k] / s; counters.views[k] = 0; }
    counters.disp = counters.cam = counters.lr = 0; counters.t = now;
  }
  stats.frameMs = 0.9 * stats.frameMs + 0.1 * (performance.now() - tFrame);
  if (showLabels) $("stats").textContent = `caméra ${vidW}×${vidH} · écran ${stats.disp.toFixed(0)} FPS`
    + ` (caméra réelle ${stats.camReal.toFixed(0)}) · boucle ${stats.frameMs.toFixed(1)} ms`
    + ` · copie ${stats.upMs.toFixed(1)} ms · WebGL v12${SPREAD !== 3 ? " tpf=" + SPREAD : ""}${MEASURE ? "" : " m=0"}${OPT.sr ? "" : " sr=0"}${OPT.up ? "" : " up=0"}${OPT.cap === 720 ? " cap=720" : ""}`;
}

// Déplacer la ligne du rideau au doigt
function onPointer(e) {
  if (!ui.wipe || !curViews || (e.type === "pointermove" && e.buttons === 0 && e.pointerType === "mouse")) return;
  const v = curViews.views[0], x = e.clientX * curViews.dpr;
  ui.split = Math.min(1, Math.max(0, (x - v[0]) / v[2]));
}
canvas.addEventListener("pointerdown", onPointer);
canvas.addEventListener("pointermove", onPointer);

function measureBar() { barH = $("bar").getBoundingClientRect().height; }
window.addEventListener("resize", () => setTimeout(measureBar, 100));
function refreshButtons() {
  // chaque bouton affiche l'état ACTUEL (pas l'action) : on appuie pour passer au suivant
  $("mode").textContent = ui.wipe ? "Vue : rideau" : "Vue : 3 vues";
  $("right").textContent = "Droite : " + { x4: "×4", x2: "×2", orig: "original" }[RIGHTS[ui.right]];
  $("right").style.display = ui.wipe ? "" : "none";
  $("zoom").textContent = `Zoom : ${ZOOMS[ui.zoom]}×`;
  $("method").textContent = "Méthode : " + METHOD_NAMES[METHODS[ui.method]].toLowerCase();
  lastLabels = 0;
  requestAnimationFrame(measureBar);
}
$("mode").onclick = () => { ui.wipe = !ui.wipe; refreshButtons(); };
$("right").onclick = () => { ui.right = (ui.right + 1) % RIGHTS.length; refreshButtons(); };
$("zoom").onclick = () => { ui.zoom = (ui.zoom + 1) % ZOOMS.length; refreshButtons(); };
$("method").onclick = () => { ui.method = (ui.method + 1) % METHODS.length; refreshButtons(); };

// Fréquence de l'écran avant la caméra (diagnostic : Safari limite parfois à 30 Hz)
(function measureScreen() {
  let n = 0; const t0 = performance.now();
  const tick = (t) => {
    n++;
    if (t - t0 < 1000) requestAnimationFrame(tick);
    else $("hz").textContent = `Écran : ${Math.round(n * 1000 / (t - t0))} images/s disponibles`;
  };
  requestAnimationFrame(tick);
})();

async function start() {
  try {
    $("start").disabled = true;
    setStatus("Chargement des modèles…");
    await loadModels();
    initGL();
    setStatus("Ouverture de la caméra…");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "environment", width: { ideal: OPT.cap === 720 ? 1280 : 1920 },
        height: { ideal: OPT.cap === 720 ? 720 : 1080 }, frameRate: { ideal: 30 } },
    });
    video.srcObject = stream;
    await video.play();
    // cadence réelle de la caméra, indépendante de l'affichage
    if (video.requestVideoFrameCallback) {
      const cb = () => { rvfcCount++; video.requestVideoFrameCallback(cb); };
      video.requestVideoFrameCallback(cb);
    }
    $("intro").style.display = "none";
    $("hud").style.display = "block";
    refreshButtons();
    running = true;
    requestAnimationFrame(frame);
  } catch (e) {
    console.error(e);
    setStatus("Erreur : " + e.message, true);
    $("start").disabled = false;
  }
}

$("start").onclick = start;
window.__sr = { stats, nets, ui, get gl() { return gl; } };  // accès pour les tests
