// ESPCN (super-résolution x2 / x4) en WebGL2, entièrement sur le GPU.
// Chaque couche de convolution = des passes de fragment shader ; 4 canaux par texture RGBA16F.
// Conventions : ligne 0 des textures = haut de l'image (comme PyTorch).

const VS = `#version 300 es
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;

export function compile(gl, fsSrc) {
  const mk = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) + "\n" + src);
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, mk(gl.VERTEX_SHADER, VS));
  gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

export function makeTex(gl, w, h, { filter = gl.NEAREST, internal = gl.RGBA16F, type = gl.HALF_FLOAT } = {}) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, gl.RGBA, type, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}

export function makeFbo(gl, tex) {
  const f = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, f);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  if (st !== gl.FRAMEBUFFER_COMPLETE) throw new Error("FBO incomplet : " + st);
  return f;
}

// Shader d'une passe : 1 groupe de 4 canaux de sortie, nIn groupes d'entrée, noyau k x k.
function convShader(nIn, k, act) {
  const taps = k * k, r = (k - 1) >> 1;
  let s = `#version 300 es
precision highp float;
precision highp int;
uniform mat4 u_w[${nIn * taps}];
uniform vec4 u_b;
uniform ivec2 u_size;
`;
  for (let g = 0; g < nIn; g++) s += `uniform highp sampler2D u_in${g};\n`;
  s += `out vec4 o;
bool inside(ivec2 p){ return p.x >= 0 && p.y >= 0 && p.x < u_size.x && p.y < u_size.y; }
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 acc = u_b;
  for (int t = 0; t < ${taps}; t++) {
    ivec2 p = c + ivec2(t % ${k} - ${r}, t / ${k} - ${r});
    if (!inside(p)) continue;  // padding à zéro, comme PyTorch
`;
  for (let g = 0; g < nIn; g++) s += `    acc += u_w[${g * taps} + t] * texelFetch(u_in${g}, p, 0);\n`;
  s += `  }
  o = ${act === "tanh" ? "tanh(acc)" : "acc"};
}`;
  return s;
}

// Shader d'affichage : PixelShuffle + branche résiduelle bilinéaire, échantillonnage au plus proche
// dans un rectangle (viewport) de l'écran.
function shuffleShader(nGroups) {
  let s = `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D u_lr;   // filtre LINEAR (résiduel)
uniform int u_r;
uniform ivec2 u_lrSize;
uniform vec4 u_view;            // x, y, w, h du rectangle en pixels du canvas
uniform float u_canvasH;
uniform int u_residual;
uniform vec4 u_crop;            // zone de l'image affichée (x, y, w, h en 0..1) pour le zoom
`;
  for (let g = 0; g < nGroups; g++) s += `uniform highp sampler2D u_c${g};\n`;
  s += `out vec4 o;
float ch(int k, ivec2 p){
  int g = k / 4; vec4 v = vec4(0.0);
`;
  for (let g = 0; g < nGroups; g++) s += `  ${g ? "else " : ""}if (g == ${g}) v = texelFetch(u_c${g}, p, 0);\n`;
  s += `  int i = k - g * 4;
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
void main(){
  vec2 f = vec2(gl_FragCoord.x - u_view.x, (u_canvasH - gl_FragCoord.y) - u_view.y); // origine en haut
  ivec2 outSize = u_lrSize * u_r;
  ivec2 X = clamp(ivec2((u_crop.xy + f / u_view.zw * u_crop.zw) * vec2(outSize)), ivec2(0), outSize - 1);
  ivec2 p = X / u_r;
  int i = X.y - p.y * u_r, j = X.x - p.x * u_r;
  int rr = u_r * u_r;
  vec3 v = vec3(ch(0 * rr + i * u_r + j, p), ch(1 * rr + i * u_r + j, p), ch(2 * rr + i * u_r + j, p));
  if (u_residual == 1) v += texture(u_lr, (vec2(X) + 0.5) / vec2(outSize)).rgb;
  o = vec4(clamp(v, 0.0, 1.0), 1.0);
}`;
  return s;
}

// Transforme les poids PyTorch (o, i, k, k) en tableau de mat4 colonne-major pour chaque groupe de sortie.
function packLayer(layer) {
  const [O, I, K] = layer.shape;
  const taps = K * K, nOut = Math.ceil(O / 4), nIn = Math.ceil(I / 4);
  const groups = [];
  for (let og = 0; og < nOut; og++) {
    const m = new Float32Array(nIn * taps * 16);
    for (let ig = 0; ig < nIn; ig++)
      for (let t = 0; t < taps; t++)
        for (let col = 0; col < 4; col++)
          for (let row = 0; row < 4; row++) {
            const oc = og * 4 + row, ic = ig * 4 + col;
            if (oc < O && ic < I) m[((ig * taps + t) * 4 + col) * 4 + row] = layer.w[((oc * I + ic) * K + Math.floor(t / K)) * K + (t % K)];
          }
    const b = new Float32Array(4);
    for (let row = 0; row < 4; row++) if (og * 4 + row < O) b[row] = layer.b[og * 4 + row];
    groups.push({ m, b });
  }
  return { nIn, nOut, k: K, groups, act: layer.act };
}

export class ESPCN {
  constructor(gl, model, lrW, lrH) {
    this.gl = gl;
    this.scale = model.scale;
    this.residual = model.residual ? 1 : 0;
    this.W = lrW; this.H = lrH;
    this.layers = model.layers.map((l) => {
      const pk = packLayer(l);
      pk.prog = compile(gl, convShader(pk.nIn, pk.k, pk.act));
      pk.loc = {
        w: gl.getUniformLocation(pk.prog, "u_w"), b: gl.getUniformLocation(pk.prog, "u_b"),
        size: gl.getUniformLocation(pk.prog, "u_size"),
        ins: [...Array(pk.nIn)].map((_, g) => gl.getUniformLocation(pk.prog, "u_in" + g)),
      };
      pk.out = pk.groups.map(() => makeTex(gl, lrW, lrH));
      pk.fbo = pk.out.map((t) => makeFbo(gl, t));
      return pk;
    });
    const last = this.layers[this.layers.length - 1];
    this.disp = compile(gl, shuffleShader(last.nOut));
    const d = this.disp, u = (n) => gl.getUniformLocation(d, n);
    this.dloc = { lr: u("u_lr"), r: u("u_r"), lrSize: u("u_lrSize"), view: u("u_view"), canvasH: u("u_canvasH"),
      residual: u("u_residual"), crop: u("u_crop"), c: [...Array(last.nOut)].map((_, g) => u("u_c" + g)) };
  }

  // lrTex : texture RGBA16F (lrW x lrH), RGB dans [0,1], ligne 0 = haut.
  run(lrTex) {
    const gl = this.gl;
    gl.viewport(0, 0, this.W, this.H);
    let inputs = [lrTex];
    for (const L of this.layers) {
      gl.useProgram(L.prog);
      gl.uniform2i(L.loc.size, this.W, this.H);
      for (let g = 0; g < L.nIn; g++) {
        gl.activeTexture(gl.TEXTURE0 + g);
        gl.bindTexture(gl.TEXTURE_2D, inputs[g]);
        gl.uniform1i(L.loc.ins[g], g);
      }
      for (let og = 0; og < L.nOut; og++) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, L.fbo[og]);
        gl.uniformMatrix4fv(L.loc.w, false, L.groups[og].m);
        gl.uniform4fv(L.loc.b, L.groups[og].b);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      inputs = L.out;
    }
  }

  // Dessine la sortie SR dans le rectangle view = [x, y, w, h] (origine en haut à gauche du canvas).
  draw(lrTex, view, canvasH, crop = [0, 0, 1, 1]) {
    const gl = this.gl, d = this.dloc, last = this.layers[this.layers.length - 1];
    gl.useProgram(this.disp);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, lrTex);
    gl.uniform1i(d.lr, 0);
    for (let g = 0; g < last.nOut; g++) {
      gl.activeTexture(gl.TEXTURE1 + g);
      gl.bindTexture(gl.TEXTURE_2D, last.out[g]);
      gl.uniform1i(d.c[g], 1 + g);
    }
    gl.uniform1i(d.r, this.scale);
    gl.uniform2i(d.lrSize, this.W, this.H);
    gl.uniform4f(d.view, ...view);
    gl.uniform1f(d.canvasH, canvasH);
    gl.uniform1i(d.residual, this.residual);
    gl.uniform4f(d.crop, ...crop);
    gl.viewport(view[0], canvasH - view[1] - view[3], view[2], view[3]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
