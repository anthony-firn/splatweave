#!/usr/bin/env node
// Write the viewer's samples (objects built by code, web/procedural.js) as 3D Gaussian PLY files, for testing the
// viewer or any other tool that reads the standard layout.
//
//   node tools/sample_ply.mjs KIND|all [--out DIR] [--density N] [--degree 1|3]
//
// --density: Gaussians per square unit of surface (the viewer uses 9,000). --degree 3 adds degree 2 and 3 color
// coefficients (small, made up from the Gaussian's number) so a file has the full 45 f_rest values.
import { writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { SAMPLES, sample, toPly } from '../web/procedural.js';

const args = process.argv.slice(2);
const option = (name, fallback) => { const i = args.indexOf(name); return i >= 0 ? args.splice(i, 2)[1] : fallback; };
const out = option('--out', '.'), density = Number(option('--density', 9000)), degree = Number(option('--degree', 1));
const kinds = args[0] === 'all' ? SAMPLES : args;
if (!kinds.length || kinds.some((k) => !SAMPLES.includes(k)) || ![1, 3].includes(degree) || !(density > 0)) {
  console.error(`usage: sample_ply.mjs ${SAMPLES.join('|')}|all [--out DIR] [--density N] [--degree 1|3]`);
  process.exit(2);
}
mkdirSync(out, { recursive: true });
for (const kind of kinds) {
  const set = sample(kind, density);
  if (degree === 3) {
    const sh = new Float32Array(45 * set.count);
    for (let i = 0; i < set.count; i++) {
      sh.set(set.sh.subarray(9 * i, 9 * i + 9), 45 * i);
      for (let k = 9; k < 45; k++) sh[45 * i + k] = 0.03 * Math.sin(0.7 * i + 1.3 * k);
    }
    set.sh = sh;
  }
  const file = join(out, `${kind}${degree === 3 ? '-sh3' : ''}${density === 9000 ? '' : `-${density}`}.ply`);
  const bytes = toPly(set);
  writeFileSync(file, new Uint8Array(bytes));
  console.log(`${file}: ${set.count} Gaussians, ${bytes.byteLength} bytes`);
}
