// Démo super-résolution sur iPhone (Safari) : caméra -> dégradation volontaire -> ESPCN x2 / x4 sur GPU.
// Semaine 1 : super-résolution spatiale. Le temporel (15 -> 30 -> 60 FPS) arrive ensuite.
import { ESPCN, compile, makeTex, makeFbo } from "./espcn_gl.js?v=5";

const LR_FPS = 15;   // cadence de la vidéo dégradée
const DOWN = 4;      // facteur de dégradation spatiale (1080p -> 480x270)
const ZOOMS = [1, 2, 4];
const RIGHTS = ["x4", "x2", "orig"];   // ce qui est affiché à droite de la ligne (mode rideau)
// Options de diagnostic dans l'adresse : ?sr=0 (sans réseau), ?up=0 (caméra figée), ?cap=720 (capture 720p)
const Q = new URLSearchParams(location.search);
const OPT = { sr: Q.get("sr") !== "0", up: Q.get("up") !== "0", cap: Q.get("cap") === "720" ? 720 : 1080 };
const MEASURE_EVERY = 15;  // mesure du temps GPU 1 fois par seconde (une mesure bloque le GPU)

const $ = (id) => document.getElementById(id);
const canvas = $("c");
const video = $("v");
let gl, nets = {}, models = {}, progs = {}, tex = {}, fbo = {};
let lrW = 0, lrH = 0, vidW = 0, vidH = 0;
let running = false;
const ui = { wipe: true, split: 0.5, zoom: 0, right: 0 };
const stats = { disp: 0, cam: 0, lr: 0, ms2: 0, ms4: 0, frameMs: 0, upMs: 0, camReal: 0 };
let uploaded = false, rvfcCount = 0;
let nLR = 0, barH = 0, lastLabels = 0;
const counters = { disp: 0, cam: 0, lr: 0, t: performance.now() };
let curViews = null;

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

const VIEW_FS = `#version 300 es
precision highp float;
uniform sampler2D u_img; uniform vec2 u_size; uniform vec4 u_view; uniform float u_canvasH;
uniform int u_nearest; uniform vec4 u_crop;
out vec4 o;
void main(){
  vec2 f = vec2(gl_FragCoord.x - u_view.x, (u_canvasH - gl_FragCoord.y) - u_view.y) / u_view.zw;
  f = u_crop.xy + f * u_crop.zw;
  if (u_nearest == 1) {
    ivec2 X = clamp(ivec2(f * u_size), ivec2(0), ivec2(u_size) - 1);
    o = vec4(texelFetch(u_img, X, 0).rgb, 1.0);
  } else {
    o = vec4(texture(u_img, f).rgb, 1.0);
  }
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
  progs.view = compile(gl, VIEW_FS);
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
  tex.lr = makeTex(gl, lrW, lrH, { filter: gl.LINEAR });
  fbo.lr = makeFbo(gl, tex.lr);
  nets[2] = new ESPCN(gl, models[2], lrW, lrH);
  nets[4] = new ESPCN(gl, models[4], lrW, lrH);
}

function gpuSync() {  // force la fin des calculs GPU pour mesurer le temps réel
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.sync);
  gl.viewport(0, 0, 1, 1);
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
}

function processLR() {
  const measure = (nLR++ % MEASURE_EVERY) === 0;
  if (OPT.up || !uploaded) {
    // copie de l'image caméra vers le GPU (mesurée 1 fois par seconde)
    if (measure) gpuSync();
    const tu = performance.now();
    gl.bindTexture(gl.TEXTURE_2D, tex.vid);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
    if (measure) { gpuSync(); const d = performance.now() - tu; stats.upMs = stats.upMs ? 0.7 * stats.upMs + 0.3 * d : d; }
    uploaded = true;
  }
  // 1) dégradation volontaire : 1080p -> 480x270
  gl.useProgram(progs.down);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.lr);
  gl.viewport(0, 0, lrW, lrH);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.vid);
  gl.uniform1i(gl.getUniformLocation(progs.down, "u_vid"), 0);
  gl.uniform2f(gl.getUniformLocation(progs.down, "u_vidSize"), vidW, vidH);
  gl.uniform2f(gl.getUniformLocation(progs.down, "u_lrSize"), lrW, lrH);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  // 2) super-résolution x2 et x4. Le temps GPU n'est mesuré qu'une fois par seconde :
  //    chaque mesure force le GPU à finir, ce qui ralentirait toute la boucle.
  if (!OPT.sr) return;
  if (!measure) { nets[2].run(tex.lr); nets[4].run(tex.lr); return; }
  gpuSync();
  const t = performance.now();
  nets[2].run(tex.lr); gpuSync();
  const t2 = performance.now();
  nets[4].run(tex.lr); gpuSync();
  const t4 = performance.now();
  stats.ms2 = stats.ms2 ? 0.7 * stats.ms2 + 0.3 * (t2 - t) : t2 - t;
  stats.ms4 = stats.ms4 ? 0.7 * stats.ms4 + 0.3 * (t4 - t2) : t4 - t2;
}

function fit(cw, ch, a) {  // plus grand rectangle de ratio a dans cw x ch
  const w = Math.min(cw, ch * a);
  return [Math.floor(w), Math.floor(w / a)];
}

function layout() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);  // rendu en x2 max : 2x moins de pixels qu'en x3
  const cw = Math.round(canvas.clientWidth * dpr), chTot = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== cw || canvas.height !== chTot) { canvas.width = cw; canvas.height = chTot; }
  const ch = chTot - Math.round(barH * dpr);  // hauteur de la barre mesurée hors de la boucle  // zone utile au-dessus de la barre de boutons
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
  const z = ZOOMS[ui.zoom], s = 1 / z;
  return [(1 - s) / 2, (1 - s) / 2, s, s];
}

function drawView(img, size, view, canvasH, nearest, crop) {
  gl.useProgram(progs.view);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, img);
  gl.uniform1i(gl.getUniformLocation(progs.view, "u_img"), 0);
  gl.uniform2f(gl.getUniformLocation(progs.view, "u_size"), size[0], size[1]);
  gl.uniform4f(gl.getUniformLocation(progs.view, "u_view"), ...view);
  gl.uniform1f(gl.getUniformLocation(progs.view, "u_canvasH"), canvasH);
  gl.uniform1i(gl.getUniformLocation(progs.view, "u_nearest"), nearest ? 1 : 0);
  gl.uniform4f(gl.getUniformLocation(progs.view, "u_crop"), ...crop);
  gl.viewport(view[0], canvasH - view[1] - view[3], view[2], view[3]);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function drawContent(kind, view, ch, crop) {
  if (kind === "lr") drawView(tex.lr, [lrW, lrH], view, ch, true, crop);
  else if (kind === "x2") nets[2].draw(tex.lr, view, ch, crop);
  else if (kind === "x4") nets[4].draw(tex.lr, view, ch, crop);
  else drawView(tex.vid, [vidW, vidH], view, ch, false, crop);
}

function labelFor(kind) {
  if (kind === "lr") return `Dégradé ${lrW}×${lrH} · ${stats.lr.toFixed(0)} FPS`;
  if (kind === "x2") return `SR ×2 ${lrW * 2}×${lrH * 2} · ${stats.ms2.toFixed(1)} ms`;
  if (kind === "x4") return `SR ×4 ${lrW * 4}×${lrH * 4} · ${stats.ms4.toFixed(1)} ms`;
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

let lastLR = -1e9, lastVidTime = -1, showLabels = true;
function frame(now) {
  if (!running) return;
  requestAnimationFrame(frame);
  if (video.readyState < 2 || !video.videoWidth) return;
  const tFrame = performance.now();
  showLabels = now - lastLabels > 250;   // textes mis à jour 4 fois par seconde seulement
  if (showLabels) lastLabels = now;
  ensureSize();
  counters.disp++;
  if (video.currentTime !== lastVidTime) { lastVidTime = video.currentTime; counters.cam++; }
  if (now - lastLR >= 1000 / LR_FPS - 2) {   // nouvelle image dégradée 15 fois par seconde
    lastLR = now;
    processLR();
    counters.lr++;
  }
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
    drawContent("lr", v, ch, crop);
    gl.scissor(x, yGL, v[0] + v[2] - x, v[3]);        // droite : SR ou original
    drawContent(right, v, ch, crop);
    gl.scissor(x - Math.round(dpr), yGL, Math.max(2, Math.round(2 * dpr)), v[3]);  // ligne blanche
    gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.disable(gl.SCISSOR_TEST);
    placeLabel($("l0"), v[0] / dpr + 8, v[1] / dpr + 8, labelFor("lr"));
    placeLabel($("l1"), (canvas.width - v[0] - v[2]) / dpr + 8, v[1] / dpr + 8, labelFor(right), true);
    $("l2").style.display = "none";
  } else {
    ["lr", "x2", "x4"].forEach((k, i) => drawContent(k, views[i], ch, crop));
    ["l0", "l1", "l2"].forEach((id, i) =>
      placeLabel($(id), views[i][0] / dpr + 6, views[i][1] / dpr + 6, labelFor(["lr", "x2", "x4"][i])));
  }

  if (now - counters.t >= 1000) {
    const s = (now - counters.t) / 1000;
    stats.disp = counters.disp / s; stats.cam = counters.cam / s; stats.lr = counters.lr / s;
    stats.camReal = rvfcCount / s; rvfcCount = 0;
    counters.disp = counters.cam = counters.lr = 0; counters.t = now;
  }
  stats.frameMs = 0.9 * stats.frameMs + 0.1 * (performance.now() - tFrame);
  if (showLabels) $("stats").textContent = `caméra ${vidW}×${vidH} ${stats.cam.toFixed(0)} FPS · affichage `
    + `${stats.disp.toFixed(0)} FPS (caméra réelle ${stats.camReal.toFixed(0)}) · boucle ${stats.frameMs.toFixed(1)} ms`
    + ` · copie caméra→GPU ${stats.upMs.toFixed(1)} ms · WebGPU : ${navigator.gpu ? "oui" : "non"}`
    + ` · v5${OPT.sr ? "" : " sr=0"}${OPT.up ? "" : " up=0"}${OPT.cap === 720 ? " cap=720" : ""}`;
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
  $("mode").textContent = ui.wipe ? "Rideau" : "3 vues";
  $("right").textContent = { x4: "×4", x2: "×2", orig: "Original" }[RIGHTS[ui.right]];
  $("right").style.display = ui.wipe ? "" : "none";
  $("zoom").textContent = `Zoom ${ZOOMS[ui.zoom]}×`;
  lastLabels = 0;
  requestAnimationFrame(measureBar);
}
$("mode").onclick = () => { ui.wipe = !ui.wipe; refreshButtons(); };
$("right").onclick = () => { ui.right = (ui.right + 1) % RIGHTS.length; refreshButtons(); };
$("zoom").onclick = () => { ui.zoom = (ui.zoom + 1) % ZOOMS.length; refreshButtons(); };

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
