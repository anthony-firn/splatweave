// WebGL2 drawing of 3D Gaussians: one instanced quad per Gaussian, its data read from a float texture, drawn back to
// front in the order the sort worker returns. The projection follows gsplat's rasterizer in its antialiased mode: the
// Jacobian is taken at a point clamped to 1.3x the view, a 0.3 px blur is added to the 2D covariance and opacity is
// scaled by how much that blur widened the splat. One difference: the order is by each Gaussian's center for the whole
// picture (gsplat sorts per 16x16 tile). Color that changes with direction (spherical harmonics up to degree 3) is
// read from a second texture, 45 half floats per Gaussian.
import { PER_ROW, TEXELS, SH_PER_ROW, SH_TEXELS } from './formats.js';

const VERTEX = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
layout(location=0) in vec2 corner;
layout(location=1) in uint index;
uniform sampler2D data, shData;
uniform bool shOn;
uniform vec3 eye, right, down, forward;
uniform vec2 viewport, focal, principal;
uniform float footprint, near;
out vec2 local; out vec4 color;
float v[48];
vec3 C(int j) { return vec3(v[3 * j - 3], v[3 * j - 2], v[3 * j - 1]); }
// Color seen along direction d, as gsplat's spherical harmonics (degree 3, same constants and signs), plus the base.
vec3 shade(vec3 base, vec3 d, int row) {
  ivec2 at = ivec2((row % ${SH_PER_ROW}) * ${SH_TEXELS}, row / ${SH_PER_ROW});
  for (int k = 0; k < ${SH_TEXELS}; k++) { vec4 t = texelFetch(shData, at + ivec2(k, 0), 0); v[4 * k] = t.x; v[4 * k + 1] = t.y; v[4 * k + 2] = t.z; v[4 * k + 3] = t.w; }
  float x = d.x, y = d.y, z = d.z, xx = x * x, yy = y * y, zz = z * z;
  vec3 c = base - 0.4886025119029199 * y * C(1) + 0.4886025119029199 * z * C(2) - 0.4886025119029199 * x * C(3);
  c += 1.0925484305920792 * x * y * C(4) - 1.0925484305920792 * y * z * C(5) + (0.9461746957575601 * zz - 0.3153915652525201) * C(6)
     - 1.0925484305920792 * x * z * C(7) + 0.5462742152960396 * (xx - yy) * C(8);
  c += -0.5900435899266435 * y * (3. * xx - yy) * C(9) + 2.890611442640554 * x * y * z * C(10) + y * (0.4570457994644658 - 2.285228997322329 * zz) * C(11)
     + z * (1.865881662950577 * zz - 1.119528997770346) * C(12) + x * (0.4570457994644658 - 2.285228997322329 * zz) * C(13)
     + 1.445305721320277 * z * (xx - yy) * C(14) - 0.5900435899266435 * x * (xx - 3. * yy) * C(15);
  return max(c, 0.);
}
void main(){
  ivec2 at = ivec2(int(index % ${PER_ROW}u) * ${TEXELS}, int(index / ${PER_ROW}u));
  vec4 t0 = texelFetch(data, at, 0), t1 = texelFetch(data, at + ivec2(1, 0), 0);
  vec4 t2 = texelFetch(data, at + ivec2(2, 0), 0), t3 = texelFetch(data, at + ivec2(3, 0), 0);
  vec3 delta = t0.xyz - eye; float z = dot(delta, forward);
  if (z <= near) { gl_Position = vec4(3., 3., 3., 1.); local = corner; color = vec4(0.); return; }
  float x = dot(delta, right), y = dot(delta, down);
  mat3 C = mat3(t1.x, t1.y, t1.z, t1.y, t1.w, t2.x, t1.z, t2.x, t2.y);
  vec2 lim = 1.3 * 0.5 * viewport / focal;
  float tx = clamp(x / z, -lim.x, lim.x), ty = clamp(y / z, -lim.y, lim.y);
  vec3 jx = (right - forward * tx) * focal.x / z, jy = (down - forward * ty) * focal.y / z;
  float a0 = dot(jx, C * jx), b = dot(jx, C * jy), c0 = dot(jy, C * jy), a = a0 + 0.3, c = c0 + 0.3;
  float keep = sqrt(max(0., (a0 * c0 - b * b) / max(a * c - b * b, 1e-12)));
  float mid = (a + c) * 0.5, rad = length(vec2((a - c) * 0.5, b));
  float major = max(0.3, mid + rad), minor = max(0.3, mid - rad);
  vec2 axis = abs(b) > 1e-5 ? normalize(vec2(b, major - a)) : (a >= c ? vec2(1., 0.) : vec2(0., 1.));
  vec2 radii = 3. * sqrt(vec2(major, minor));
  radii *= min(1., footprint / radii.x);
  vec2 offset = axis * corner.x * radii.x + vec2(-axis.y, axis.x) * corner.y * radii.y;
  vec2 center = vec2(x, y) / z * focal + principal;
  gl_Position = vec4((2. * (center + offset) / viewport - 1.) * vec2(1., -1.), 0., 1.);
  vec3 rgb = vec3(t2.z, t2.w, t3.x);
  local = corner; color = vec4(shOn ? shade(rgb, normalize(delta), int(t3.y + 0.5)) : max(rgb, 0.), t0.w * keep);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 local; in vec4 color; out vec4 outColor;
void main(){
  float r = dot(local, local); if (r > 1.) discard;
  float a = min(.999, color.a * exp(-4.5 * r)); if (a < 1. / 255.) discard;
  outColor = vec4(color.rgb * a, a);
}`;

export class SplatRenderer {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false, preserveDrawingBuffer: false, powerPreference: 'default' });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl; this.canvas = canvas; this.count = 0;
    const shader = (type, text) => {
      const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, shader(gl.VERTEX_SHADER, VERTEX)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    this.program = p; this.u = {};
    for (const name of ['data', 'shData', 'shOn', 'eye', 'right', 'down', 'forward', 'viewport', 'focal', 'principal', 'footprint', 'near']) this.u[name] = gl.getUniformLocation(p, name);
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    const quad = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.order = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.order);
    gl.enableVertexAttribArray(1); gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);
    this.texture = gl.createTexture(); this.shTexture = gl.createTexture(); this.shOn = false;
  }

  get maxTexture() { return this.gl.getParameter(this.gl.MAX_TEXTURE_SIZE); }

  // tex: Float32Array (RGBA32F) or Uint16Array of half floats (RGBA16F)
  upload(texture, unit, tex, width, height) {
    const gl = this.gl, max = this.maxTexture, half = tex instanceof Uint16Array;
    if (width > max || height > max) throw new Error(`The Gaussians need a ${width} x ${height} texture; this device allows ${max} x ${max}.`);
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, half ? gl.RGBA16F : gl.RGBA32F, width, height, 0, gl.RGBA, half ? gl.HALF_FLOAT : gl.FLOAT, tex);
  }

  // Direction-dependent color: {tex (half floats laid out by formats.js), width, height}, or null for base color only.
  setColor(sh) {
    if (sh) this.upload(this.shTexture, 1, sh.tex, sh.width, sh.height);
    else { // a 1 x 1 texture, so the sampler is never left without one
      const gl = this.gl; gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.shTexture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 1, 1, 0, gl.RGBA, gl.HALF_FLOAT, new Uint16Array(4));
    }
    this.shOn = Boolean(sh);
  }

  // tex: Float32Array laid out by formats.js
  setData(tex, width, height, count) {
    const gl = this.gl;
    this.upload(this.texture, 0, tex, width, height);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.order);
    gl.bufferData(gl.ARRAY_BUFFER, count * 4, gl.DYNAMIC_DRAW);
    this.count = count; this.sorted = false;
  }

  setOrder(order) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.order); gl.bufferSubData(gl.ARRAY_BUFFER, 0, order);
    this.sorted = true;
  }

  // camera: {eye, right, down, forward, fx, fy, cx, cy, near} in pixels of a width x height picture; Gaussians nearer
  // than near (in the file's units) are not drawn
  draw(camera, width, height, background) {
    const gl = this.gl;
    gl.viewport(0, 0, width, height);
    gl.clearColor(background[0], background[1], background[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.count || !this.sorted) return;
    gl.useProgram(this.program); gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texture); gl.uniform1i(this.u.data, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.shTexture); gl.uniform1i(this.u.shData, 1);
    gl.uniform1i(this.u.shOn, this.shOn ? 1 : 0);
    for (const k of ['eye', 'right', 'down', 'forward']) gl.uniform3fv(this.u[k], camera[k]);
    gl.uniform2f(this.u.viewport, width, height); gl.uniform2f(this.u.focal, camera.fx, camera.fy);
    gl.uniform2f(this.u.principal, camera.cx, camera.cy); gl.uniform1f(this.u.footprint, Math.max(256, Math.max(width, height)));
    gl.uniform1f(this.u.near, camera.near ?? 0.1);
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
    gl.bindVertexArray(null);
    if (this.fence) gl.deleteSync(this.fence);
    this.fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  }

  // True while the last picture is still being drawn. A slow device then skips frames instead of queueing them, so
  // the picture keeps up with the hand.
  busy() {
    const gl = this.gl;
    if (!this.fence) return false;
    if (gl.getSyncParameter(this.fence, gl.SYNC_STATUS) !== gl.SIGNALED) return true;
    gl.deleteSync(this.fence); this.fence = null;
    return false;
  }

  pixels(width, height) {
    const gl = this.gl, out = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, out);
    return out; // bottom row first
  }
}

// Camera helpers (plain arrays; camera axes: x right, y down, z forward).
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

export function lookAt(eye, target, focal, width, height, up = [0, 1, 0]) {
  const forward = unit(sub(target, eye)), right = unit(cross(forward, up)), down = cross(forward, right);
  return { eye, right, down, forward, fx: focal, fy: focal, cx: width / 2, cy: height / 2 };
}
