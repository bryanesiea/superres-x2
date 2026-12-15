// Démo super-résolution sur iPhone (Safari) : caméra -> dégradation volontaire -> ESPCN x2 / x4 sur GPU.
// Semaine 1 : super-résolution spatiale. Le temporel (15 -> 30 -> 60 FPS) arrive ensuite.
import { ESPCN, compile, makeTex, makeFbo } from "./espcn_gl.js";

const LR_FPS = 15;   // cadence de la vidéo dégradée
const DOWN = 4;      // facteur de dégradation spatiale (1080p -> 480x270)

const $ = (id) => document.getElementById(id);
const canvas = $("c");
const video = $("v");
let gl, nets = {}, models = {}, progs = {}, tex = {}, fbo = {};
let lrW = 0, lrH = 0, vidW = 0, vidH = 0;
let showOriginal = false, running = false;
const stats = { disp: 0, cam: 0, lr: 0, ms2: 0, ms4: 0 };
const counters = { disp: 0, cam: 0, lr: 0, t: performance.now() };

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
uniform int u_nearest;
out vec4 o;
void main(){
  vec2 f = vec2(gl_FragCoord.x - u_view.x, (u_canvasH - gl_FragCoord.y) - u_view.y) / u_view.zw;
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
  gl.bindTexture(gl.TEXTURE_2D, tex.vid);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
  // 1) dégradation volontaire : 1080p -> 480x270
  gl.useProgram(progs.down);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.lr);
  gl.viewport(0, 0, lrW, lrH);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.vid);
  gl.uniform1i(gl.getUniformLocation(progs.down, "u_vid"), 0);
  gl.uniform2f(gl.getUniformLocation(progs.down, "u_vidSize"), vidW, vidH);
  gl.uniform2f(gl.getUniformLocation(progs.down, "u_lrSize"), lrW, lrH);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  // 2) super-résolution x2 et x4 (temps mesurés séparément)
  gpuSync();
  let t = performance.now();
  nets[2].run(tex.lr); gpuSync();
  const t2 = performance.now();
  nets[4].run(tex.lr); gpuSync();
  const t4 = performance.now();
  stats.ms2 = 0.8 * stats.ms2 + 0.2 * (t2 - t);
  stats.ms4 = 0.8 * stats.ms4 + 0.2 * (t4 - t2);
}

function layout() {
  const dpr = window.devicePixelRatio || 1;
  const cw = Math.round(canvas.clientWidth * dpr), ch = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  const a = vidW / vidH, gap = 6 * dpr;
  // 3 vues en colonne ou en ligne : on garde la disposition qui donne les plus grandes vues
  const colW = Math.min(cw, ((ch - 2 * gap) / 3) * a), rowW = Math.min((cw - 2 * gap) / 3, ch * a);
  const vertical = colW >= rowW, w = Math.floor(vertical ? colW : rowW), h = Math.floor(w / a);
  const views = [];
  for (let i = 0; i < 3; i++) {
    const x = vertical ? (cw - w) / 2 : (cw - 3 * w - 2 * gap) / 2 + i * (w + gap);
    const y = vertical ? (ch - 3 * h - 2 * gap) / 2 + i * (h + gap) : (ch - h) / 2;
    views.push([Math.round(x), Math.round(y), w, h]);
  }
  return { views, ch, dpr };
}

function drawView(img, size, view, canvasH, nearest) {
  gl.useProgram(progs.view);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, img);
  gl.uniform1i(gl.getUniformLocation(progs.view, "u_img"), 0);
  gl.uniform2f(gl.getUniformLocation(progs.view, "u_size"), size[0], size[1]);
  gl.uniform4f(gl.getUniformLocation(progs.view, "u_view"), ...view);
  gl.uniform1f(gl.getUniformLocation(progs.view, "u_canvasH"), canvasH);
  gl.uniform1i(gl.getUniformLocation(progs.view, "u_nearest"), nearest ? 1 : 0);
  gl.viewport(view[0], canvasH - view[1] - view[3], view[2], view[3]);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function placeLabel(el, view, dpr, text) {
  el.style.left = view[0] / dpr + 6 + "px";
  el.style.top = view[1] / dpr + 6 + "px";
  el.textContent = text;
}

let lastLR = -1e9, lastVidTime = -1;
function frame(now) {
  if (!running) return;
  requestAnimationFrame(frame);
  if (video.readyState < 2 || !video.videoWidth) return;
  ensureSize();
  counters.disp++;
  if (video.currentTime !== lastVidTime) { lastVidTime = video.currentTime; counters.cam++; }
  if (now - lastLR >= 1000 / LR_FPS - 2) {   // nouvelle image dégradée 15 fois par seconde
    lastLR = now;
    processLR();
    counters.lr++;
  }
  const { views, ch, dpr } = layout();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  drawView(tex.lr, [lrW, lrH], views[0], ch, true);
  nets[2].draw(tex.lr, views[1], ch);
  if (showOriginal) drawView(tex.vid, [vidW, vidH], views[2], ch, false);
  else nets[4].draw(tex.lr, views[2], ch);

  if (now - counters.t >= 1000) {
    const s = (now - counters.t) / 1000;
    stats.disp = counters.disp / s; stats.cam = counters.cam / s; stats.lr = counters.lr / s;
    counters.disp = counters.cam = counters.lr = 0; counters.t = now;
  }
  placeLabel($("l0"), views[0], dpr, `Dégradé ${lrW}×${lrH} · ${stats.lr.toFixed(0)} FPS`);
  placeLabel($("l1"), views[1], dpr, `SR ×2 ${lrW * 2}×${lrH * 2} · ${stats.ms2.toFixed(1)} ms`);
  placeLabel($("l2"), views[2], dpr, showOriginal ? `Original ${vidW}×${vidH}` :
    `SR ×4 ${lrW * 4}×${lrH * 4} · ${stats.ms4.toFixed(1)} ms`);
  $("stats").textContent = `caméra ${vidW}×${vidH} ${stats.cam.toFixed(0)} FPS · affichage ${stats.disp.toFixed(0)} FPS`
    + ` · WebGPU : ${navigator.gpu ? "oui" : "non"}`;
}

async function start() {
  try {
    $("start").disabled = true;
    setStatus("Chargement des modèles…");
    await loadModels();
    initGL();
    setStatus("Ouverture de la caméra…");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 60 } },
    });
    video.srcObject = stream;
    await video.play();
    $("intro").style.display = "none";
    $("hud").style.display = "block";
    running = true;
    requestAnimationFrame(frame);
  } catch (e) {
    console.error(e);
    setStatus("Erreur : " + e.message, true);
    $("start").disabled = false;
  }
}

$("start").onclick = start;
$("orig").onclick = () => { showOriginal = !showOriginal; $("orig").classList.toggle("on", showOriginal); };
window.__sr = { stats, nets, get gl() { return gl; } };  // accès pour les tests
