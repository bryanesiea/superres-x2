// ESPCN (super-résolution x2 / x4) en WebGPU : chaque couche = UN calcul ("compute shader"),
// au lieu de 4 canaux par passe de dessin en WebGL. Safari exécute le WGSL via Metal.
// Données : tampons f32 au format (canaux, H, W), ligne 0 = haut de l'image (comme PyTorch).

// --- Convolution : un fil de calcul = un pixel x OCT canaux de sortie ---------------------------
function convWGSL(K, Cin, Cout, OCT, act) {
  const R = (K - 1) >> 1;
  return /* wgsl */ `
struct P { W: u32, H: u32, ocBase: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> wts: array<f32>;   // rangés [ic][ky][kx][oc]
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.W || gid.y >= p.H) { return; }
  let oc0 = p.ocBase + gid.z * ${OCT}u;
  let HW = p.W * p.H;
  var acc: array<f32, ${OCT}>;
  for (var o = 0u; o < ${OCT}u; o++) { acc[o] = bias[oc0 + o]; }
  for (var ky = 0u; ky < ${K}u; ky++) {
    let yy = i32(gid.y) + i32(ky) - ${R};
    if (yy < 0 || yy >= i32(p.H)) { continue; }          // padding à zéro, comme PyTorch
    for (var kx = 0u; kx < ${K}u; kx++) {
      let xx = i32(gid.x) + i32(kx) - ${R};
      if (xx < 0 || xx >= i32(p.W)) { continue; }
      let pix = u32(yy) * p.W + u32(xx);
      for (var ic = 0u; ic < ${Cin}u; ic++) {
        let v = inp[ic * HW + pix];
        let wb = ((ic * ${K}u + ky) * ${K}u + kx) * ${Cout}u + oc0;
        for (var o = 0u; o < ${OCT}u; o++) { acc[o] += v * wts[wb + o]; }
      }
    }
  }
  let base = gid.y * p.W + gid.x;
  for (var o = 0u; o < ${OCT}u; o++) {
    outp[(oc0 + o) * HW + base] = ${act === "tanh" ? "tanh(clamp(acc[o], -15.0, 15.0))" : "acc[o]"};
  }
}`;
}

// --- PixelShuffle + branche résiduelle bilinéaire -> texture de sortie (W*r x H*r) ---------------
const SHUFFLE_WGSL = /* wgsl */ `
struct P { W: u32, H: u32, r: u32, residual: u32 };
@group(0) @binding(0) var<storage, read> c3: array<f32>;   // (3*r*r, H, W)
@group(0) @binding(1) var<storage, read> lr: array<f32>;   // (3, H, W)
@group(0) @binding(2) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> p: P;
fn lrAt(c: u32, x: u32, y: u32) -> f32 { return lr[(c * p.H + y) * p.W + x]; }
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let X = gid.x; let Y = gid.y;
  if (X >= p.W * p.r || Y >= p.H * p.r) { return; }
  let x = X / p.r; let y = Y / p.r; let i = Y - y * p.r; let j = X - x * p.r;
  let HW = p.W * p.H; let rr = p.r * p.r;
  var v = vec3f(0.0);
  for (var c = 0u; c < 3u; c++) { v[c] = c3[(c * rr + i * p.r + j) * HW + y * p.W + x]; }
  if (p.residual == 1u) {
    // même convention que F.interpolate(mode="bilinear", align_corners=False)
    let sx = max((f32(X) + 0.5) / f32(p.r) - 0.5, 0.0);
    let sy = max((f32(Y) + 0.5) / f32(p.r) - 0.5, 0.0);
    let x0 = min(u32(floor(sx)), p.W - 1u); let x1 = min(x0 + 1u, p.W - 1u);
    let y0 = min(u32(floor(sy)), p.H - 1u); let y1 = min(y0 + 1u, p.H - 1u);
    let fx = sx - f32(x0); let fy = sy - f32(y0);
    for (var c = 0u; c < 3u; c++) {
      let a = mix(lrAt(c, x0, y0), lrAt(c, x1, y0), fx);
      let b = mix(lrAt(c, x0, y1), lrAt(c, x1, y1), fx);
      v[c] += mix(a, b, fy);
    }
  }
  textureStore(outTex, vec2u(X, Y), vec4f(clamp(v, vec3f(0.0), vec3f(1.0)), 1.0));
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

function uniform(device, values) {
  const buf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buf, 0, new Uint32Array(values));
  return buf;
}

function storage(device, data, extra = 0) {
  const buf = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extra });
  device.queue.writeBuffer(buf, 0, data);
  return buf;
}

// Poids PyTorch (O, I, K, K) -> [I][K][K][O] : les canaux de sortie d'un même fil sont contigus en mémoire.
function reorder(layer) {
  const [O, I, K] = layer.shape, src = layer.w, dst = new Float32Array(O * I * K * K);
  for (let o = 0; o < O; o++) for (let i = 0; i < I; i++) for (let ky = 0; ky < K; ky++) for (let kx = 0; kx < K; kx++)
    dst[((i * K + ky) * K + kx) * O + o] = src[((o * I + i) * K + ky) * K + kx];
  return dst;
}

export class ESPCNGPU {
  // lrBufs : les tampons d'entrée possibles (anneau de 3), au format (3, H, W).
  constructor(device, model, W, H, lrBufs) {
    this.device = device; this.W = W; this.H = H; this.scale = model.scale;
    this.residual = model.residual ? 1 : 0;
    this.outW = W * this.scale; this.outH = H * this.scale;
    const HW = W * H;
    this.layers = model.layers.map((l) => {
      const [O, I, K] = l.shape;
      const OCT = O % 8 === 0 ? 8 : 4;                 // canaux de sortie par fil
      const slice = Math.min(O, 16);                   // canaux par tâche (pour étaler le calcul)
      return { O, I, K, OCT, slice, act: l.act,
        pipe: pipeline(device, convWGSL(K, I, O, OCT, l.act)),
        w: storage(device, reorder(l)), b: storage(device, new Float32Array(l.b)),
        out: device.createBuffer({ size: O * HW * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }) };
    });
    // groupes de liaison précalculés : couche 0 selon le tampon d'entrée, puis une tranche de canaux par tâche
    this.layers.forEach((L, li) => {
      L.groups = [];
      const inputs = li === 0 ? lrBufs : [this.layers[li - 1].out];
      for (const inp of inputs) {
        const g = [];
        for (let oc = 0; oc < L.O; oc += L.slice) {
          g.push(device.createBindGroup({ layout: L.pipe.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: inp } }, { binding: 1, resource: { buffer: L.w } },
            { binding: 2, resource: { buffer: L.b } }, { binding: 3, resource: { buffer: L.out } },
            { binding: 4, resource: { buffer: uniform(device, [W, H, oc, 0]) } }] }));
        }
        L.groups.push(g);
      }
    });
    // 3 sorties en anneau : précédente / actuelle (affichées) / en cours de calcul
    this.outTexs = [0, 1, 2].map(() => device.createTexture({ size: [this.outW, this.outH], format: "rgba8unorm",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC }));
    this.slot = { prev: 0, cur: 1, work: 2 };
    this.shufPipe = pipeline(device, SHUFFLE_WGSL);
    const p = uniform(device, [W, H, this.scale, this.residual]);
    const c3 = this.layers[this.layers.length - 1].out;
    this.shufGroups = lrBufs.map((lb) => this.outTexs.map((t) => device.createBindGroup({
      layout: this.shufPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: c3 } }, { binding: 1, resource: { buffer: lb } },
        { binding: 2, resource: t.createView() }, { binding: 3, resource: { buffer: p } }] })));
  }

  // Tâches GPU (avec leur coût estimé) pour l'image dégradée n° lrIdx de l'anneau.
  tasks(lrIdx) {
    const px = this.W * this.H, wx = Math.ceil(this.W / 8), wy = Math.ceil(this.H / 8), out = [];
    this.layers.forEach((L, li) => {
      const groups = L.groups[li === 0 ? lrIdx : 0];
      groups.forEach((g) => out.push({ w: L.I * L.K * L.K * L.slice * px, run: (pass) => {
        pass.setPipeline(L.pipe); pass.setBindGroup(0, g); pass.dispatchWorkgroups(wx, wy, L.slice / L.OCT);
      } }));
    });
    const work = this.slot.work;
    out.push({ w: 4 * this.outW * this.outH, run: (pass) => {
      pass.setPipeline(this.shufPipe); pass.setBindGroup(0, this.shufGroups[lrIdx][work]);
      pass.dispatchWorkgroups(Math.ceil(this.outW / 8), Math.ceil(this.outH / 8));
    } });
    return out;
  }

  commit() {
    const { prev, cur, work } = this.slot;
    this.slot = { prev: cur, cur: work, work: prev };
  }

  get outTex() { return this.outTexs[this.slot.cur]; }
  get prevTex() { return this.outTexs[this.slot.prev]; }
}
