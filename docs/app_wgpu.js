// Démo super-résolution spatio-temporelle sur iPhone — version WebGPU (Safari l'exécute via Metal).
//   caméra 1080p, lue directement par le GPU (sans copie) -> image dégradée 480x270 à 15 FPS
//   vue 1 : dégradé, 15 FPS | vue 2 : SR x2 + temporel x2 (30 FPS) | vue 3 : SR x4 + temporel x4 (60 FPS)
import { ESPCNGPU } from "./espcn_wgpu.js?v=14";
import { DOWN_WGSL, MIX_WGSL, CAM_WGSL } from "./shaders_wgpu.js?v=14";

const LR_FPS = 15, DOWN = 4;
const ZOOMS = [1, 2, 4];
const RIGHTS = ["x4", "x2", "orig"];
const METHODS = ["blend", "repeat"];
const METHOD_NAMES = { blend: "Mélange", repeat: "Répétition" };
const TFACTOR = { lr: 1, x2: 2, x4: 4 };
const Q = new URLSearchParams(location.search);
const OPT = { sr: Q.get("sr") !== "0", x2net: Q.get("x2") === "net", cap: Q.get("cap") === "720" ? 720 : 1080 };
const SPREAD = Math.max(1, parseInt(Q.get("tpf") || "3", 10));  // images d'écran sur lesquelles étaler le calcul

const $ = (id) => document.getElementById(id);
const canvas = $("c"), video = $("v");
let device, ctx, format, models = {}, nets = {}, P = {}, sampler, white;
let lrW = 0, lrH = 0, vidW = 0, vidH = 0, running = false;
let lrBufs = [], lrTexs = [], lrIdx = { prev: 0, cur: 1, work: 2 }, queue = [], pairStart = 0, nLR = 0;
const ui = { wipe: false, split: 0.5, zoom: 0, right: 0, method: 0 };
const stats = { disp: 0, camReal: 0, lr: 0, gpuMs: 0, pipeMs: 0, vfps: { lr: 0, x2: 0, x4: 0 } };
const counters = { disp: 0, lr: 0, t: performance.now(), views: { lr: 0, x2: 0, x4: 0 } };
const lastShown = { lr: "", x2: "", x4: "" };
let rvfcCount = 0, barH = 0, lastLabels = 0, curViews = null, showLabels = true;

function setStatus(msg, err = false) { $("status").textContent = msg; $("status").style.color = err ? "#ff6b6b" : "#ddd"; }

async function loadModels() {
  for (const s of [2, 4]) {
    const r = await fetch(`models/espcn_x${s}.json`);
    if (!r.ok) throw new Error(`models/espcn_x${s}.json introuvable`);
    models[s] = await r.json();
  }
}

async function initGPU() {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU indisponible");
  device = await adapter.requestDevice();
  device.lost.then((i) => setStatus("GPU perdu : " + i.message, true));
  ctx = canvas.getContext("webgpu");
  format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "opaque" });
  sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  P.down = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: DOWN_WGSL }), entryPoint: "main" } });
  const render = (code) => {
    const m = device.createShaderModule({ code });
    return device.createRenderPipeline({ layout: "auto", vertex: { module: m, entryPoint: "vs" },
      fragment: { module: m, entryPoint: "fs", targets: [{ format }] }, primitive: { topology: "triangle-list" } });
  };
  P.mix = render(MIX_WGSL);
  P.cam = render(CAM_WGSL);
  white = device.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: white }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1]);
  // tampons uniformes pour les dessins d'une image (un par dessin, sinon ils s'écraseraient)
  P.ubufs = [...Array(8)].map(() => device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  P.downU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
}

function ensureSize() {
  if (video.videoWidth === vidW && video.videoHeight === vidH) return;
  vidW = video.videoWidth; vidH = video.videoHeight;
  lrW = Math.floor(vidW / DOWN); lrH = Math.floor(vidH / DOWN);
  lrBufs = [0, 1, 2].map(() => device.createBuffer({ size: 3 * lrW * lrH * 4, usage: GPUBufferUsage.STORAGE }));
  lrTexs = [0, 1, 2].map(() => device.createTexture({ size: [lrW, lrH], format: "rgba8unorm",
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }));
  // Par défaut, la vue x2 = sortie x4 réduite de moitié (un seul réseau). ?x2=net : réseau x2 dédié.
  nets[4] = new ESPCNGPU(device, models[4], lrW, lrH, lrTexs, { half: !OPT.x2net });
  if (OPT.x2net) nets[2] = new ESPCNGPU(device, models[2], lrW, lrH, lrTexs);
  const b = new ArrayBuffer(16); new Uint32Array(b, 0, 2).set([lrW, lrH]); new Float32Array(b, 8, 2).set([vidW, vidH]);
  device.queue.writeBuffer(P.downU, 0, b);
  lrIdx = { prev: 0, cur: 1, work: 2 }; queue = []; nLR = 0;
}

// --- Travail d'une image dégradée, étalé sur SPREAD images d'écran -------------------------------
function startPipeline() {
  const w = lrIdx.work;
  const tasks = [{ w: 8 * vidW * vidH / 16, run: (pass) => {
    // la texture externe n'est valable que pendant la tâche en cours : on l'importe juste avant usage
    const cam = device.importExternalTexture({ source: video });
    pass.setPipeline(P.down);
    pass.setBindGroup(0, device.createBindGroup({ layout: P.down.getBindGroupLayout(0), entries: [
      { binding: 0, resource: cam }, { binding: 1, resource: sampler }, { binding: 2, resource: { buffer: lrBufs[w] } },
      { binding: 3, resource: lrTexs[w].createView() }, { binding: 4, resource: { buffer: P.downU } }] }));
    pass.dispatchWorkgroups(Math.ceil(lrW / 8), Math.ceil(lrH / 8));
  } }];
  if (OPT.sr) tasks.push(...(OPT.x2net ? nets[2].tasks(w) : []), ...nets[4].tasks(w));
  const total = tasks.reduce((a, t) => a + t.w, 0);
  queue = Array.from({ length: SPREAD }, () => []);
  let cum = 0;
  for (const t of tasks) { queue[Math.min(SPREAD - 1, Math.floor((cum + t.w / 2) / (total / SPREAD)))].push(t); cum += t.w; }
  queue = queue.filter((c) => c.length);
  queue.t0 = performance.now();
}

function commitAll() {
  lrIdx = { prev: lrIdx.cur, cur: lrIdx.work, work: lrIdx.prev };
  if (OPT.sr) { if (OPT.x2net) nets[2].commit(); nets[4].commit(); }
  pairStart = performance.now(); commitFrame = frameNo; nLR++; counters.lr++;
}

// --- Affichage ----------------------------------------------------------------------------------
function fit(cw, ch, a) { const w = Math.min(cw, ch * a); return [Math.floor(w), Math.floor(w / a)]; }

function layout() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.round(canvas.clientWidth * dpr), chTot = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== cw || canvas.height !== chTot) { canvas.width = cw; canvas.height = chTot; }
  const ch = chTot - Math.round(barH * dpr), a = vidW / vidH, gap = 6 * dpr;
  if (ui.wipe) { const [w, h] = fit(cw, ch, a); return { views: [[Math.round((cw - w) / 2), Math.round((ch - h) / 2), w, h]], dpr }; }
  const colW = Math.min(cw, ((ch - 2 * gap) / 3) * a), rowW = Math.min((cw - 2 * gap) / 3, ch * a);
  const vertical = colW >= rowW, w = Math.floor(vertical ? colW : rowW), h = Math.floor(w / a), views = [];
  for (let i = 0; i < 3; i++) {
    const x = vertical ? (cw - w) / 2 : (cw - 3 * w - 2 * gap) / 2 + i * (w + gap);
    const y = vertical ? (ch - 3 * h - 2 * gap) / 2 + i * (h + gap) : (ch - h) / 2;
    views.push([Math.round(x), Math.round(y), w, h]);
  }
  return { views, dpr };
}

function cropRect() { const s = 1 / ZOOMS[ui.zoom]; return [(1 - s) / 2, (1 - s) / 2, s, s]; }
function viewTime(kind, phase) { const k = TFACTOR[kind] || 1; return Math.min(Math.floor(phase * k), k - 1) / k; }

let ubi = 0;
function writeU(view, crop, size, t, nearest) {
  const buf = P.ubufs[ubi++ % P.ubufs.length];
  device.queue.writeBuffer(buf, 0, new Float32Array([...view, ...crop, size[0], size[1], t, nearest ? 1 : 0]));
  return buf;
}

// Prépare un dessin (pipeline + groupe de liaison) pour une vue.
function drawCmd(kind, view, crop, phase) {
  if (kind === "orig") {
    const cam = device.importExternalTexture({ source: video });
    return { pipe: P.cam, group: device.createBindGroup({ layout: P.cam.getBindGroupLayout(0), entries: [
      { binding: 0, resource: cam }, { binding: 1, resource: sampler },
      { binding: 2, resource: { buffer: writeU(view, crop, [vidW, vidH], 0, false) } }] }), view };
  }
  const t = METHODS[ui.method] === "repeat" ? 0 : viewTime(kind, phase);
  const key = `${nLR}:${t}`;
  if (lastShown[kind] !== key) { lastShown[kind] = key; counters.views[kind]++; }
  let A, B, size, nearest;
  if (kind === "lr") { A = B = lrTexs[lrIdx.prev]; size = [lrW, lrH]; nearest = true; }
  else if (kind === "x2" && !OPT.x2net) { const n = nets[4]; A = n.halfPrevTex; B = n.halfTex; size = [n.halfW, n.halfH]; nearest = false; }
  else { const n = nets[kind === "x2" ? 2 : 4]; A = n.prevTex; B = n.outTex; size = [n.outW, n.outH]; nearest = false; }
  if (!OPT.sr && kind !== "lr") { A = B = lrTexs[lrIdx.prev]; size = [lrW, lrH]; nearest = true; }
  return { pipe: P.mix, group: device.createBindGroup({ layout: P.mix.getBindGroupLayout(0), entries: [
    { binding: 0, resource: A.createView() }, { binding: 1, resource: B.createView() }, { binding: 2, resource: sampler },
    { binding: 3, resource: { buffer: writeU(view, crop, size, kind === "lr" ? 0 : t, nearest) } }] }), view };
}

function labelFor(kind) {
  const m = METHOD_NAMES[METHODS[ui.method]];
  if (kind === "lr") return `Dégradé ${lrW}×${lrH} · ${stats.vfps.lr.toFixed(0)} FPS`;
  if (kind === "x2") return `×2 ${lrW * 2}×${lrH * 2} · ${stats.vfps.x2.toFixed(0)} FPS · ${m}`;
  if (kind === "x4") return `×4 ${lrW * 4}×${lrH * 4} · ${stats.vfps.x4.toFixed(0)} FPS · ${m}`;
  return `Original ${vidW}×${vidH}`;
}
function placeLabel(el, x, y, text, right = false) {
  if (!showLabels) return;
  el.style.display = "block"; el.textContent = text;
  el.style.left = right ? "" : x + "px"; el.style.right = right ? x + "px" : ""; el.style.top = y + "px";
}

// --- Boucle principale ----------------------------------------------------------------------------
// Cadence calée sur les images d'écran (et non sur l'horloge) : à 60 Hz, une image dégradée toutes les
// 4 images d'écran, et la phase avance d'exactement 1/4 à chaque image -> ×4 = 60 images distinctes/s.
let lastLR = -1e9, lastFrame = 0, dtFrame = 1000 / 60, frameNo = 0, lastLRFrame = -1e9, commitFrame = 0, cycleN = 4;
function frame(now) {
  if (!running) return;
  requestAnimationFrame(frame);
  if (video.readyState < 2 || !video.videoWidth) return;
  if (lastFrame) dtFrame = 0.9 * dtFrame + 0.1 * Math.min(now - lastFrame, 100);
  lastFrame = now;
  showLabels = now - lastLabels > 250;
  if (showLabels) lastLabels = now;
  ensureSize();
  counters.disp++; frameNo++;

  const enc = device.createCommandEncoder();
  // 1) calcul : nouvelle image dégradée 15 fois par seconde, travail étalé sur plusieurs images d'écran
  const period = 1000 / LR_FPS;
  const target = Math.max(SPREAD, Math.round(period / dtFrame));
  if (!queue.length && frameNo - lastLRFrame >= target) {
    lastLRFrame = frameNo; cycleN = target; lastLR = now;
    startPipeline();
  }
  let committed = false, t0 = 0;
  if (queue.length) {
    t0 = queue.t0;
    const pass = enc.beginComputePass();
    for (const t of queue.shift()) t.run(pass);
    pass.end();
    if (!queue.length) committed = true;
  }
  if (committed) commitAll();

  // 2) affichage
  if (nLR >= 2) {
    const phase = Math.min((frameNo - commitFrame) / cycleN, 0.999);
    const { views, dpr } = layout();
    curViews = { views, dpr };
    const crop = cropRect(), cmds = [];
    if (ui.wipe) {
      const v = views[0], x = v[0] + Math.round(v[2] * ui.split), right = RIGHTS[ui.right];
      cmds.push({ ...drawCmd("lr", v, crop, phase), sc: [v[0], v[1], x - v[0], v[3]] });
      cmds.push({ ...drawCmd(right, v, crop, phase), sc: [x, v[1], v[0] + v[2] - x, v[3]] });
      const lw = Math.max(2, Math.round(2 * dpr));
      cmds.push({ pipe: P.mix, group: device.createBindGroup({ layout: P.mix.getBindGroupLayout(0), entries: [
        { binding: 0, resource: white.createView() }, { binding: 1, resource: white.createView() }, { binding: 2, resource: sampler },
        { binding: 3, resource: { buffer: writeU(v, [0, 0, 1, 1], [1, 1], 0, true) } }] }), view: v, sc: [x - Math.round(dpr), v[1], lw, v[3]] });
      placeLabel($("l0"), v[0] / dpr + 8, v[1] / dpr + 8, labelFor("lr"));
      placeLabel($("l1"), (canvas.width - v[0] - v[2]) / dpr + 8, v[1] / dpr + 8, labelFor(right), true);
      if (showLabels) $("l2").style.display = "none";
    } else {
      ["lr", "x2", "x4"].forEach((k, i) => cmds.push(drawCmd(k, views[i], crop, phase)));
      ["l0", "l1", "l2"].forEach((id, i) => placeLabel($(id), views[i][0] / dpr + 6, views[i][1] / dpr + 6, labelFor(["lr", "x2", "x4"][i])));
    }
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }] });
    for (const c of cmds) {
      const [x, y, w, h] = c.view;
      pass.setViewport(x, y, w, h, 0, 1);
      const sc = c.sc || c.view;
      const sx = Math.max(0, Math.min(sc[0], canvas.width)), sy = Math.max(0, Math.min(sc[1], canvas.height));
      pass.setScissorRect(sx, sy, Math.max(0, Math.min(sc[2], canvas.width - sx)), Math.max(0, Math.min(sc[3], canvas.height - sy)));
      pass.setPipeline(c.pipe); pass.setBindGroup(0, c.group); pass.draw(3);
    }
    pass.end();
  }
  const tSubmit = performance.now();
  device.queue.submit([enc.finish()]);
  // mesure asynchrone : ne bloque jamais le GPU
  device.queue.onSubmittedWorkDone().then(() => {
    const d = performance.now() - tSubmit;
    stats.gpuMs = stats.gpuMs ? 0.9 * stats.gpuMs + 0.1 * d : d;
    if (committed) { const p = performance.now() - t0; stats.pipeMs = stats.pipeMs ? 0.8 * stats.pipeMs + 0.2 * p : p; }
  });

  if (now - counters.t >= 1000) {
    const s = (now - counters.t) / 1000;
    stats.disp = counters.disp / s; stats.lr = counters.lr / s; stats.camReal = rvfcCount / s; rvfcCount = 0;
    for (const k of ["lr", "x2", "x4"]) { stats.vfps[k] = counters.views[k] / s; counters.views[k] = 0; }
    counters.disp = counters.lr = 0; counters.t = now;
  }
  if (showLabels) $("stats").textContent = `WebGPU · caméra ${vidW}×${vidH} sans copie · écran ${stats.disp.toFixed(0)} FPS`
    + ` (caméra réelle ${stats.camReal.toFixed(0)}) · GPU ${stats.gpuMs.toFixed(1)} ms/image`
    + ` · image dégradée traitée en ${stats.pipeMs.toFixed(0)} ms · v14${SPREAD !== 3 ? " tpf=" + SPREAD : ""}${OPT.sr ? "" : " sr=0"}${OPT.x2net ? " x2=net" : ""}`;
}

// --- Interface ------------------------------------------------------------------------------------
function onPointer(e) {
  if (!ui.wipe || !curViews || (e.type === "pointermove" && e.buttons === 0 && e.pointerType === "mouse")) return;
  const v = curViews.views[0];
  ui.split = Math.min(1, Math.max(0, (e.clientX * curViews.dpr - v[0]) / v[2]));
}
canvas.addEventListener("pointerdown", onPointer);
canvas.addEventListener("pointermove", onPointer);

function measureBar() { barH = $("bar").getBoundingClientRect().height; }
window.addEventListener("resize", () => setTimeout(measureBar, 100));
function refreshButtons() {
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

(function measureScreen() {
  let n = 0; const t0 = performance.now();
  const tick = (t) => { n++; if (t - t0 < 1000) requestAnimationFrame(tick);
    else $("hz").textContent = `Écran : ${Math.round(n * 1000 / (t - t0))} images/s disponibles · moteur : WebGPU`; };
  requestAnimationFrame(tick);
})();

async function start() {
  try {
    $("start").disabled = true;
    setStatus("Chargement des modèles…");
    await loadModels();
    await initGPU();
    setStatus("Ouverture de la caméra…");
    const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: "environment",
      width: { ideal: OPT.cap === 720 ? 1280 : 1920 }, height: { ideal: OPT.cap === 720 ? 720 : 1080 }, frameRate: { ideal: 30 } } });
    video.srcObject = stream;
    await video.play();
    if (video.requestVideoFrameCallback) { const cb = () => { rvfcCount++; video.requestVideoFrameCallback(cb); }; video.requestVideoFrameCallback(cb); }
    $("intro").style.display = "none";
    $("hud").style.display = "block";
    refreshButtons();
    running = true;
    requestAnimationFrame(frame);
  } catch (e) {
    console.error(e);
    setStatus("Erreur WebGPU : " + e.message + " (essaie l'adresse avec ?gl=1)", true);
    $("start").disabled = false;
  }
}
$("start").onclick = start;
window.__sr = { stats, nets, ui, get device() { return device; } };
