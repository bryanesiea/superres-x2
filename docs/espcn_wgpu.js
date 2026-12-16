// ESPCN (super-résolution x2 / x4) en WebGPU, version v12 "rapide sur iPhone".
// Leçons de la v11 (1 s par image sur iPhone) : sur Safari/Metal il faut
//  - des accumulateurs dans des variables nommées (pas de tableau indexé -> mémoire lente),
//  - des poids en mémoire constante (uniform) sous forme de matrices 4x4 (4 entrées -> 4 sorties),
//  - des activations en textures demi-précision, 4 canaux par texel (cache de texture, 2x moins d'octets),
//  - des boucles sur le noyau déroulées à la génération du code.
// Activations : texture 2D "array", couche n° g = canaux 4g..4g+3. Ligne 0 = haut de l'image.

const SLICE = 16; // canaux de sortie par tâche = 4 accumulateurs vec4 par fil

function convWGSL(K, IG, OG, act, firstLayer) {
  const R = (K - 1) >> 1, KK = K * K;
  const inDecl = firstLayer ? "texture_2d<f32>" : "texture_2d_array<f32>";
  const load = (q) => (firstLayer ? `textureLoad(inp, ${q}, 0)` : `textureLoad(inp, ${q}, i32(ig), 0)`);
  let taps = "";
  for (let ky = 0; ky < K; ky++) for (let kx = 0; kx < K; kx++) {
    const t = ky * K + kx, dx = kx - R, dy = ky - R;
    const cond = [];
    if (dx < 0) cond.push(`x >= ${-dx}`); if (dx > 0) cond.push(`x < W - ${dx}`);
    if (dy < 0) cond.push(`y >= ${-dy}`); if (dy > 0) cond.push(`y < H - ${dy}`);
    let body = `let v = ${load(`vec2i(x + ${dx}, y + ${dy})`)}; let b = wb + ${t * OG}u;`;
    for (let o = 0; o < OG; o++) body += ` a${o} += w[b + ${o}u] * v;`;
    taps += cond.length ? `    if (${cond.join(" && ")}) { ${body} }\n` : `    { ${body} }\n`;
  }
  const accInit = Array.from({ length: OG }, (_, o) => `var a${o} = p.bias[${o}];`).join(" ");
  const f = act === "tanh" ? (e) => `tanh(clamp(${e}, vec4f(-15.0), vec4f(15.0)))` : (e) => e;
  const stores = Array.from({ length: OG }, (_, o) => `textureStore(outp, gid.xy, i32(p.og0 + ${o}u), ${f(`a${o}`)});`).join("\n  ");
  return /* wgsl */ `
struct P { W: u32, H: u32, og0: u32, pad: u32, bias: array<vec4f, ${OG}> };
@group(0) @binding(0) var inp: ${inDecl};
@group(0) @binding(1) var<uniform> w: array<mat4x4f, ${IG * KK * OG}>;
@group(0) @binding(2) var outp: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.W || gid.y >= p.H) { return; }
  let x = i32(gid.x); let y = i32(gid.y); let W = i32(p.W); let H = i32(p.H);
  ${accInit}
  for (var ig = 0u; ig < ${IG}u; ig++) {
    let wb = ig * ${KK * OG}u;
${taps}  }
  ${stores}
}`;
}

// PixelShuffle + branche résiduelle bilinéaire -> texture de sortie (W*r x H*r)
const SHUFFLE_WGSL = /* wgsl */ `
struct P { W: u32, H: u32, r: u32, residual: u32 };
@group(0) @binding(0) var c3: texture_2d_array<f32>;   // 3*r*r canaux, 4 par couche
@group(0) @binding(1) var lr: texture_2d<f32>;
@group(0) @binding(2) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> p: P;
fn lrAt(x: u32, y: u32) -> vec3f { return textureLoad(lr, vec2u(x, y), 0).rgb; }
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let X = gid.x; let Y = gid.y;
  if (X >= p.W * p.r || Y >= p.H * p.r) { return; }
  let x = X / p.r; let y = Y / p.r; let i = Y - y * p.r; let j = X - x * p.r;
  let rr = p.r * p.r;
  var v = vec3f(0.0);
  for (var c = 0u; c < 3u; c++) {
    let k = c * rr + i * p.r + j;
    v[c] = textureLoad(c3, vec2u(x, y), k / 4u, 0)[k % 4u];
  }
  if (p.residual == 1u) {
    // même convention que F.interpolate(mode="bilinear", align_corners=False)
    let sx = max((f32(X) + 0.5) / f32(p.r) - 0.5, 0.0);
    let sy = max((f32(Y) + 0.5) / f32(p.r) - 0.5, 0.0);
    let x0 = min(u32(floor(sx)), p.W - 1u); let x1 = min(x0 + 1u, p.W - 1u);
    let y0 = min(u32(floor(sy)), p.H - 1u); let y1 = min(y0 + 1u, p.H - 1u);
    let fx = sx - f32(x0); let fy = sy - f32(y0);
    v += mix(mix(lrAt(x0, y0), lrAt(x1, y0), fx), mix(lrAt(x0, y1), lrAt(x1, y1), fx), fy);
  }
  textureStore(outTex, vec2u(X, Y), vec4f(clamp(v, vec3f(0.0), vec3f(1.0)), 1.0));
}`;

// Réduction 2x2 (moyenne) de la sortie : donne l'image x2 à partir du x4, sans second réseau.
const HALF_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let d = textureDimensions(dst);
  if (gid.x >= d.x || gid.y >= d.y) { return; }
  let s = gid.xy * 2u;
  let v = textureLoad(src, s, 0) + textureLoad(src, s + vec2u(1u, 0u), 0)
        + textureLoad(src, s + vec2u(0u, 1u), 0) + textureLoad(src, s + vec2u(1u, 1u), 0);
  textureStore(dst, gid.xy, vec4f(v.rgb * 0.25, 1.0));
}`;

const pipelineCache = new Map();
function pipeline(device, code) {
  if (!pipelineCache.has(code)) {
    pipelineCache.set(code, device.createComputePipeline({
      layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
    }));
  }
  return pipelineCache.get(code);
}

function uniformBuf(device, data) {
  const buf = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buf, 0, data);
  return buf;
}

// Poids PyTorch (O, I, K, K) d'une tranche de canaux de sortie [oc0, oc0+4*OG)
// -> matrices 4x4 rangées [groupe d'entrée][ky][kx][groupe de sortie], colonne = canal d'entrée.
function packWeights(layer, oc0, OG) {
  const [O, I, K] = layer.shape, IG = Math.ceil(I / 4), src = layer.w;
  const dst = new Float32Array(IG * K * K * OG * 16);
  for (let ig = 0; ig < IG; ig++) for (let ky = 0; ky < K; ky++) for (let kx = 0; kx < K; kx++)
    for (let og = 0; og < OG; og++) {
      const m = (((ig * K + ky) * K + kx) * OG + og) * 16;
      for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
        const o = oc0 + og * 4 + r, i = ig * 4 + c;
        if (o < O && i < I) dst[m + c * 4 + r] = src[((o * I + i) * K + ky) * K + kx];
      }
    }
  return dst;
}

function params(W, H, og0, bias, oc0, OG) {
  const ab = new ArrayBuffer(16 + OG * 16);
  new Uint32Array(ab, 0, 4).set([W, H, og0, 0]);
  const b = new Float32Array(ab, 16, OG * 4);
  for (let k = 0; k < OG * 4 && oc0 + k < bias.length; k++) b[k] = bias[oc0 + k];
  return ab;
}

export class ESPCNGPU {
  // lrTexs : les textures d'entrée possibles (anneau de 3), rgba8unorm de taille W x H.
  // opts.half : produit aussi une version réduite de moitié (x4 -> x2) à chaque image.
  constructor(device, model, W, H, lrTexs, opts = {}) {
    this.device = device; this.W = W; this.H = H; this.scale = model.scale;
    this.residual = model.residual ? 1 : 0;
    this.outW = W * this.scale; this.outH = H * this.scale;
    this.layers = model.layers.map((l, li) => {
      const [O, I, K] = l.shape, IG = Math.ceil(I / 4), groups = Math.ceil(O / 4);
      const out = device.createTexture({ size: [W, H, groups], format: "rgba16float",
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
      const slices = [];
      for (let oc0 = 0; oc0 < O; oc0 += SLICE) {
        const OG = Math.ceil(Math.min(SLICE, O - oc0) / 4);
        slices.push({ OG, oc0, pipe: pipeline(device, convWGSL(K, IG, OG, l.act, li === 0)),
          w: uniformBuf(device, packWeights(l, oc0, OG)),
          p: uniformBuf(device, params(W, H, oc0 / 4, l.b, oc0, OG)) });
      }
      return { O, I, K, out, slices,
        outView: out.createView({ dimension: "2d-array" }) };
    });
    // groupes de liaison précalculés : couche 0 selon la texture d'entrée de l'anneau
    this.layers.forEach((L, li) => {
      const inputs = li === 0 ? lrTexs.map((t) => t.createView()) : [this.layers[li - 1].outView];
      L.groups = inputs.map((inView) => L.slices.map((s) => device.createBindGroup({
        layout: s.pipe.getBindGroupLayout(0), entries: [
          { binding: 0, resource: inView }, { binding: 1, resource: { buffer: s.w } },
          { binding: 2, resource: L.outView }, { binding: 3, resource: { buffer: s.p } }] })));
    });
    // 3 sorties en anneau : précédente / actuelle (affichées) / en cours de calcul
    this.outTexs = [0, 1, 2].map(() => device.createTexture({ size: [this.outW, this.outH], format: "rgba8unorm",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC }));
    this.slot = { prev: 0, cur: 1, work: 2 };
    this.shufPipe = pipeline(device, SHUFFLE_WGSL);
    const p = uniformBuf(device, new Uint32Array([W, H, this.scale, this.residual]));
    const c3 = this.layers[this.layers.length - 1].outView;
    this.shufGroups = lrTexs.map((lt) => this.outTexs.map((t) => device.createBindGroup({
      layout: this.shufPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: c3 }, { binding: 1, resource: lt.createView() },
        { binding: 2, resource: t.createView() }, { binding: 3, resource: { buffer: p } }] })));
    if (opts.half) {
      this.halfW = this.outW / 2; this.halfH = this.outH / 2;
      this.halfTexs = [0, 1, 2].map(() => device.createTexture({ size: [this.halfW, this.halfH], format: "rgba8unorm",
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC }));
      this.halfPipe = pipeline(device, HALF_WGSL);
      this.halfGroups = [0, 1, 2].map((k) => device.createBindGroup({ layout: this.halfPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.outTexs[k].createView() }, { binding: 1, resource: this.halfTexs[k].createView() }] }));
    }
  }

  // Tâches GPU (avec leur coût estimé) pour l'image dégradée n° lrIdx de l'anneau.
  tasks(lrIdx) {
    const px = this.W * this.H, wx = Math.ceil(this.W / 8), wy = Math.ceil(this.H / 8), out = [];
    this.layers.forEach((L, li) => {
      const groups = L.groups[li === 0 ? lrIdx : 0];
      L.slices.forEach((s, si) => out.push({ w: L.I * L.K * L.K * s.OG * 4 * px, run: (pass) => {
        pass.setPipeline(s.pipe); pass.setBindGroup(0, groups[si]); pass.dispatchWorkgroups(wx, wy);
      } }));
    });
    const work = this.slot.work;
    out.push({ w: 4 * this.outW * this.outH, run: (pass) => {
      pass.setPipeline(this.shufPipe); pass.setBindGroup(0, this.shufGroups[lrIdx][work]);
      pass.dispatchWorkgroups(Math.ceil(this.outW / 8), Math.ceil(this.outH / 8));
    } });
    if (this.halfTexs) out.push({ w: 4 * this.halfW * this.halfH, run: (pass) => {
      pass.setPipeline(this.halfPipe); pass.setBindGroup(0, this.halfGroups[work]);
      pass.dispatchWorkgroups(Math.ceil(this.halfW / 8), Math.ceil(this.halfH / 8));
    } });
    return out;
  }

  commit() {
    const { prev, cur, work } = this.slot;
    this.slot = { prev: cur, cur: work, work: prev };
  }

  get outTex() { return this.outTexs[this.slot.cur]; }
  get prevTex() { return this.outTexs[this.slot.prev]; }
  get halfTex() { return this.halfTexs[this.slot.cur]; }
  get halfPrevTex() { return this.halfTexs[this.slot.prev]; }
}
