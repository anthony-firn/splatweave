// For test_formats.py: read a Gaussian file with the viewer's own code and write what it made.
//   node tests/dump.mjs FILE OUT_PREFIX [--no-color]  ->  OUT.json (count, degree, center, size, error), OUT.tex, OUT.sh
import { readFileSync, writeFileSync } from 'node:fs';
import { inspect, readFile } from '../web/formats.js';

const [file, out, flag] = process.argv.slice(2);
const bytes = readFileSync(file), buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
try {
  const info = inspect(file, buffer.slice(0, 1 << 16), buffer.byteLength);
  const set = readFile(file, buffer, { color: flag !== '--no-color' });
  writeFileSync(`${out}.tex`, new Uint8Array(set.data.tex.buffer));
  if (set.sh) writeFileSync(`${out}.sh`, new Uint8Array(set.sh.tex.buffer));
  writeFileSync(`${out}.json`, JSON.stringify({ info, count: set.count, degree: set.degree, center: set.center, size: set.size,
    width: set.data.width, height: set.data.height, shWidth: set.sh && set.sh.width, shHeight: set.sh && set.sh.height }));
} catch (error) {
  writeFileSync(`${out}.json`, JSON.stringify({ error: String(error.message) }));
}
