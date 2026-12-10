// Simple objects for the middle of the sphere, built by code from boxes, turned profiles, ellipsoids and a ring.
// They only show scale: the plan is the same whatever the object is. Each fits inside a ball of radius about 1.1.

export const SHAPES = [
  ["chair", "Chair"], ["mug", "Mug"], ["lamp", "Desk lamp"], ["robot", "Toy robot"], ["plant", "Plant in a pot"], ["vehicle", "Small vehicle"],
];

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const rotX = (p, a) => [p[0], p[1] * Math.cos(a) - p[2] * Math.sin(a), p[1] * Math.sin(a) + p[2] * Math.cos(a)];
const rotY = (p, a) => [p[0] * Math.cos(a) + p[2] * Math.sin(a), p[1], -p[0] * Math.sin(a) + p[2] * Math.cos(a)];
const TAU = Math.PI * 2;

function builder() {
  const pos = [], nrm = [];
  // flat-shaded triangles; the view lights both sides, so winding does not matter
  const tri = (a, b, c) => {
    const n = cross(sub(b, a), sub(c, a)), l = Math.hypot(n[0], n[1], n[2]);
    if (l < 1e-12) return;
    for (const p of [a, b, c]) { pos.push(p[0], p[1], p[2]); nrm.push(n[0] / l, n[1] / l, n[2] / l); }
  };
  const quad = (a, b, c, d) => { tri(a, b, c); tri(a, c, d); };
  // a hexahedron from its bottom (b) and top (t) rectangles, each [x0, x1, z0, z1], at heights y0 and y1
  const block = (b, t, y0, y1) => {
    const B = [[b[0], y0, b[2]], [b[1], y0, b[2]], [b[1], y0, b[3]], [b[0], y0, b[3]]];
    const T = [[t[0], y1, t[2]], [t[1], y1, t[2]], [t[1], y1, t[3]], [t[0], y1, t[3]]];
    quad(B[0], B[1], B[2], B[3]); quad(T[3], T[2], T[1], T[0]);
    for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; quad(B[j], B[i], T[i], T[j]); }
  };
  const box = (x0, x1, y0, y1, z0, z1) => block([x0, x1, z0, z1], [x0, x1, z0, z1], y0, y1);
  // a surface turned about a vertical axis through (cx, cz), from [radius, height] pairs
  const lathe = (profile, n = 28, cx = 0, cz = 0) => {
    const p = (r, y, t) => [cx + r * Math.cos(t), y, cz + r * Math.sin(t)];
    for (let i = 0; i < n; i++) {
      const a = (i / n) * TAU, b = ((i + 1) / n) * TAU;
      for (let j = 0; j + 1 < profile.length; j++) {
        const [r0, y0] = profile[j], [r1, y1] = profile[j + 1];
        quad(p(r0, y0, a), p(r0, y0, b), p(r1, y1, b), p(r1, y1, a));
      }
    }
  };
  // an ellipsoid with radii r, each point placed by f
  const ellipsoid = (r, f, n = 12) => {
    const at = (i, j) => {
      const t = (i / n) * Math.PI, u = (j / n) * TAU;
      return f([r[0] * Math.sin(t) * Math.cos(u), r[1] * Math.cos(t), r[2] * Math.sin(t) * Math.sin(u)]);
    };
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) quad(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
  };
  // part of a ring in the x-y plane around c: ring radius R, tube radius r, from angle a0 to a1
  const ring = (c, R, r, a0, a1, n = 16, m = 10) => {
    const at = (i, j) => {
      const a = a0 + ((a1 - a0) * i) / n, b = (j / m) * TAU, k = R + r * Math.cos(b);
      return [c[0] + k * Math.cos(a), c[1] + k * Math.sin(a), c[2] + r * Math.sin(b)];
    };
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) quad(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
  };
  const done = () => ({ pos: new Float32Array(pos), nrm: new Float32Array(nrm) });
  return { quad, block, box, lathe, ellipsoid, ring, done };
}

const BUILD = {
  chair(s) {
    s.box(-0.45, 0.45, -0.12, -0.02, -0.45, 0.45); // seat
    for (const x of [-0.42, 0.35]) for (const z of [-0.42, 0.35]) s.box(x, x + 0.07, -0.82, -0.12, z, z + 0.07); // legs
    for (const x of [-0.45, 0.38]) s.box(x, x + 0.07, -0.02, 0.86, -0.45, -0.38); // back posts
    s.box(-0.38, 0.38, 0.4, 0.8, -0.44, -0.39); // back
    s.box(-0.38, 0.38, 0.12, 0.2, -0.44, -0.39); // rail
  },
  mug(s) {
    s.lathe([[0, -0.58], [0.5, -0.58], [0.53, -0.53], [0.53, 0.56], [0.47, 0.56], [0.47, -0.49], [0, -0.49]]);
    s.ring([0.5, 0, 0], 0.28, 0.065, -Math.PI * 0.47, Math.PI * 0.47); // handle
  },
  lamp(s) {
    s.lathe([[0, -0.82], [0.42, -0.82], [0.42, -0.75], [0.1, -0.69], [0.05, -0.67], [0, -0.67]]); // base
    s.lathe([[0.035, -0.69], [0.035, 0.34]], 12); // stem
    s.lathe([[0.09, 0.3], [0.09, 0.4]], 16); // socket
    s.lathe([[0.62, 0.02], [0.24, 0.74]], 32); // shade, open at both ends
  },
  robot(s) {
    s.box(-0.36, 0.36, -0.22, 0.45, -0.22, 0.22); // body
    s.box(-0.07, 0.07, 0.45, 0.52, -0.07, 0.07); // neck
    s.box(-0.25, 0.25, 0.52, 0.88, -0.2, 0.2); // head
    for (const x of [-0.15, 0.05]) s.box(x, x + 0.1, 0.66, 0.75, 0.2, 0.24); // eyes
    for (const x of [-0.53, 0.4]) s.box(x, x + 0.13, -0.28, 0.42, -0.09, 0.09); // arms
    for (const x of [-0.27, 0.08]) s.box(x, x + 0.19, -0.86, -0.22, -0.11, 0.11); // legs
    s.lathe([[0.02, 0.88], [0.02, 1.0]], 8); // antenna
    s.ellipsoid([0.05, 0.05, 0.05], (p) => [p[0], p[1] + 1.04, p[2]], 8);
  },
  plant(s) {
    s.lathe([[0, -0.86], [0.27, -0.86], [0.38, -0.3], [0.34, -0.3], [0.33, -0.36], [0, -0.36]]); // pot and soil
    for (let k = 0; k < 7; k++) {
      const turn = (k / 7) * TAU + 0.4 * Math.sin(k * 2.1), tilt = 0.5 + 0.35 * ((k * 3) % 4) / 3, len = 0.38 + 0.06 * (k % 3);
      s.ellipsoid([0.11, 0.022, len], (p) => {
        const q = rotY(rotX([p[0], p[1], p[2] + len], -tilt), turn);
        return [q[0], q[1] - 0.34, q[2]];
      }, 10);
    }
  },
  vehicle(s) {
    s.block([-0.42, 0.42, -1.0, 1.0], [-0.42, 0.42, -0.98, 0.95], -0.24, 0.04);
    s.block([-0.4, 0.4, -0.62, 0.42], [-0.34, 0.34, -0.42, 0.06], 0.04, 0.33);
    const wheel = (x0, x1, z) => {
      const n = 14, r = 0.18, y = -0.24;
      const p = (x, t) => [x, y + r * Math.sin(t), z + r * Math.cos(t)];
      for (let i = 0; i < n; i++) {
        const a = (i / n) * TAU, b = ((i + 1) / n) * TAU;
        s.quad(p(x0, a), p(x0, b), p(x1, b), p(x1, a));
        s.quad(p(x0, b), p(x0, a), [x0, y, z], [x0, y, z]);
        s.quad(p(x1, a), p(x1, b), [x1, y, z], [x1, y, z]);
      }
    };
    for (const z of [-0.62, 0.62]) { wheel(-0.47, -0.33, z); wheel(0.33, 0.47, z); }
  },
};

export function shapeMesh(name) {
  const s = builder();
  (BUILD[name] || BUILD.chair)(s);
  return s.done();
}
