// Shaders WGSL de la démo (dégradation de la caméra et affichage), partagés avec les tests.
// --------------------------------------------------------------------------------------
// Caméra (texture externe, sans copie) -> image dégradée : moyenne par zones, en tampon (pour le réseau)
// et en texture (pour l'affichage).
export const DOWN_WGSL = /* wgsl */ `
struct P { W: u32, H: u32, vw: f32, vh: f32 };
@group(0) @binding(0) var cam: texture_external;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> lr: array<f32>;
@group(0) @binding(3) var lrTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.W || gid.y >= p.H) { return; }
  let vid = vec2f(p.vw, p.vh);
  let f = vid / vec2f(f32(p.W), f32(p.H));
  let n = u32(min(ceil(max(f.x, f.y)), 8.0));
  let base = vec2f(f32(gid.x), f32(gid.y)) * f;
  var acc = vec3f(0.0);
  for (var i = 0u; i < n; i++) {
    for (var j = 0u; j < n; j++) {
      let uv = (base + (vec2f(f32(j), f32(i)) + 0.5) / f32(n) * f) / vid;
      acc += textureSampleBaseClampToEdge(cam, samp, uv).rgb;
    }
  }
  let v = acc / f32(n * n);
  let HW = p.W * p.H; let k = gid.y * p.W + gid.x;
  lr[k] = v.r; lr[HW + k] = v.g; lr[2u * HW + k] = v.b;
  textureStore(lrTex, gid.xy, vec4f(v, 1.0));
}`;

// Affichage : mélange de deux images (1 - t) * A + t * B dans un rectangle, avec zoom.
export const VIEW_COMMON = /* wgsl */ `
struct U { view: vec4f, crop: vec4f, size: vec2f, t: f32, nearest: f32 };
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn uvOf(pos: vec4f, u: U) -> vec2f { return u.crop.xy + (pos.xy - u.view.xy) / u.view.zw * u.crop.zw; }`;
export const MIX_WGSL = VIEW_COMMON + /* wgsl */ `
@group(0) @binding(0) var a: texture_2d<f32>;
@group(0) @binding(1) var b: texture_2d<f32>;
@group(0) @binding(2) var s: sampler;
@group(0) @binding(3) var<uniform> u: U;
fn sampleTex(t: texture_2d<f32>, f: vec2f) -> vec3f {
  if (u.nearest > 0.5) {
    let X = clamp(vec2i(f * u.size), vec2i(0), vec2i(u.size) - 1);
    return textureLoad(t, X, 0).rgb;
  }
  return textureSampleLevel(t, s, f, 0.0).rgb;
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let f = uvOf(pos, u);
  let A = sampleTex(a, f);
  if (u.t <= 0.0) { return vec4f(A, 1.0); }
  return vec4f(mix(A, sampleTex(b, f), u.t), 1.0);
}`;
export const CAM_WGSL = VIEW_COMMON + /* wgsl */ `
@group(0) @binding(0) var cam: texture_external;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var<uniform> u: U;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return vec4f(textureSampleBaseClampToEdge(cam, s, uvOf(pos, u)).rgb, 1.0);
}`;

