#!/usr/bin/env python3
"""Checks of the viewer's file reader (web/formats.js) against files written here with numpy, independently of it.

    python3 test_formats.py

1. Standard 3D Gaussian PLY files with color to degree 0, 1, 2 and 3, extra properties of other types in between, and
   random values: positions, covariances (from log scales and unnormalized quaternions), base colors, opacities and
   every direction-dependent coefficient (stored red first in the file, read into red-green-blue per coefficient).
2. A .splat file of the same Gaussians.
3. Files the reader must refuse, each with a message that says why.
4. The float-to-half conversion against numpy's, and the samples built by code (web/procedural.js) written as PLY and
   read back with numpy.
Needs Node 18 or newer. Writes only to a temporary folder.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C0 = 0.28209479177387814
failures = []


def check(ok, message):
    print(('ok    ' if ok else 'FAIL  ') + message)
    if not ok:
        failures.append(message)


def gaussians(n, rng):
    return dict(pos=rng.normal(0, 2, (n, 3)).astype('<f4'), log_scale=rng.uniform(-5, -1, (n, 3)).astype('<f4'),
                quat=(rng.normal(0, 1, (n, 4)) * rng.uniform(0.3, 3, (n, 1))).astype('<f4'),
                dc=rng.normal(0, 1, (n, 3)).astype('<f4'), logit=rng.normal(0, 2, n).astype('<f4'))


def write_ply(path, g, rest, extra=True):
    """rest: (n, 3, K) direction-dependent coefficients per channel, or None. The file stores f_rest as all red
    coefficients, then green, then blue, as the original 3D Gaussian splatting code does."""
    n = len(g['pos'])
    K = 0 if rest is None else rest.shape[2]
    fields = [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
    if extra:
        fields += [('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4'), ('label', 'u1'), ('weight', '<f8')]
    fields += [(f'f_dc_{c}', '<f4') for c in range(3)] + [(f'f_rest_{k}', '<f4') for k in range(3 * K)]
    fields += [('opacity', '<f4')] + [(f'scale_{k}', '<f4') for k in range(3)] + [(f'rot_{k}', '<f4') for k in range(4)]
    a = np.zeros(n, dtype=fields)
    for k, name in enumerate('xyz'):
        a[name] = g['pos'][:, k]
    if extra:
        a['label'] = 7; a['weight'] = 0.5
    for c in range(3):
        a[f'f_dc_{c}'] = g['dc'][:, c]
    if K:
        flat = rest.reshape(n, 3 * K)  # channel-major: index c * K + k
        for j in range(3 * K):
            a[f'f_rest_{j}'] = flat[:, j]
    a['opacity'] = g['logit']
    for k in range(3):
        a[f'scale_{k}'] = g['log_scale'][:, k]
    for k in range(4):
        a[f'rot_{k}'] = g['quat'][:, k]
    types = {'<f4': 'float', '<f8': 'double', 'u1': 'uchar'}
    header = 'ply\nformat binary_little_endian 1.0\ncomment test\nelement vertex %d\n' % n
    header += ''.join(f'property {types[t]} {name}\n' for name, t in fields) + 'element face 0\nproperty list uchar int vertex_indices\nend_header\n'
    path.write_bytes(header.encode() + a.tobytes())


def write_splat(path, g):
    n = len(g['pos'])
    q = g['quat'] / np.linalg.norm(g['quat'], axis=1, keepdims=True)
    rgba = np.clip(np.concatenate([0.5 + C0 * g['dc'], 1 / (1 + np.exp(-g['logit']))[:, None]], 1) * 255, 0, 255).round().astype('u1')
    qb = np.clip(q * 128 + 128, 0, 255).round().astype('u1')
    rec = np.zeros(n, dtype=[('p', '<f4', 3), ('s', '<f4', 3), ('c', 'u1', 4), ('q', 'u1', 4)])
    rec['p'] = g['pos']; rec['s'] = np.exp(g['log_scale']); rec['c'] = rgba; rec['q'] = qb
    path.write_bytes(rec.tobytes())
    return rgba, (qb.astype(np.float64) - 128) / 128


def covariance(scale, quat):
    q = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                  np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
    return np.einsum('nij,nj,nkj->nik', R, scale ** 2, R)


def read(path, tmp, *flags):
    out = tmp / path.stem
    subprocess.run(['node', str(HERE / 'tests/dump.mjs'), str(path), str(out), *flags], check=True)
    meta = json.loads(Path(f'{out}.json').read_text())
    if 'error' in meta:
        return meta, None, None
    tex = np.fromfile(f'{out}.tex', '<f4').reshape(-1, 16)[:meta['count']]
    sh = np.fromfile(f'{out}.sh', '<f2').reshape(-1, 48)[:meta['count'], :45].reshape(-1, 15, 3) if meta['degree'] else None
    return meta, tex, sh


def compare(name, meta, tex, g, colors=None, alpha=None, quat=None):
    n = len(g['pos'])
    check(meta['count'] == n, f'{name}: {meta["count"]} Gaussians read, {n} written')
    cov = covariance(np.exp(g['log_scale'].astype(np.float64)), g['quat'].astype(np.float64) if quat is None else quat)
    got = np.stack([tex[:, 4], tex[:, 5], tex[:, 6], tex[:, 7], tex[:, 8], tex[:, 9]], 1)
    want = np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], 1)
    rel = np.abs(got - want).max(1) / np.abs(want).max(1)
    check(np.array_equal(tex[:, :3], g['pos']), f'{name}: positions exact')
    check(rel.max() < 1e-5, f'{name}: covariances within {rel.max():.1e} of their size')
    colors = 0.5 + C0 * g['dc'].astype(np.float64) if colors is None else colors
    alpha = 1 / (1 + np.exp(-g['logit'].astype(np.float64))) if alpha is None else alpha
    check(np.abs(tex[:, 10:13] - colors).max() < 1e-6 and np.abs(tex[:, 3] - alpha).max() < 1e-6, f'{name}: base colors and opacities')
    check(np.array_equal(tex[:, 13], np.arange(n, dtype='<f4')), f'{name}: each Gaussian carries its own number for its color row')


def main():
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        n = 1500
        g = gaussians(n, rng)
        for degree, K in ((0, 0), (1, 3), (2, 8), (3, 15)):
            rest = rng.normal(0, 0.3, (n, 3, K)).astype('<f4') if K else None
            path = tmp / f'd{degree}.ply'
            write_ply(path, g, rest)
            meta, tex, sh = read(path, tmp)
            if 'error' in meta:
                check(False, f'degree {degree}: {meta["error"]}'); continue
            compare(f'PLY degree {degree}', meta, tex, g)
            check(meta['degree'] == degree and meta['info'] == {'kind': 'ply', 'count': n, 'degree': degree},
                  f'PLY degree {degree}: inspect() and the reader both report degree {meta["degree"]}')
            if K:
                want = np.zeros((n, 15, 3), np.float32)
                want[:, :K, :] = rest.transpose(0, 2, 1)  # (n, K, channel)
                err = np.abs(sh.astype(np.float32) - want)
                tol = np.abs(want) * 2 ** -10 + 2 ** -24
                check(np.all(err <= tol), f'PLY degree {degree}: all {3 * K} coefficients per Gaussian land on the right coefficient and channel (largest error {err.max():.1e}, half precision)')
            if degree == 3:
                meta2, _, sh2 = read(path, tmp, '--no-color')
                check(meta2['degree'] == 0 and sh2 is None, 'PLY degree 3 read without its direction-dependent color when asked (devices with small textures)')

        rgba, q = write_splat(tmp / 'g.splat', g)
        meta, tex, _ = read(tmp / 'g.splat', tmp)
        if 'error' in meta:
            check(False, f'.splat: {meta["error"]}')
        else:
            compare('.splat', meta, tex, g, colors=rgba[:, :3] / 255, alpha=rgba[:, 3] / 255, quat=q)

        # files that must be refused, and why
        def refused(name, data, expect):
            path = tmp / name
            path.write_bytes(data)
            meta, _, _ = read(path, tmp)
            check(expect in meta.get('error', ''), f'refuses {name}: "{meta.get("error", "no error")}"')
        write_ply(tmp / 'ok.ply', g, None, extra=False)
        good = (tmp / 'ok.ply').read_bytes()
        refused('ascii.ply', good.replace(b'binary_little_endian', b'ascii', 1), 'Only binary little-endian')
        refused('big-endian.ply', good.replace(b'binary_little_endian', b'binary_big_endian', 1), 'Only binary little-endian')
        refused('no-rotation.ply', good.replace(b'property float rot_3\n', b''), 'it has no')
        refused('mesh.ply', b'ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n' + bytes(36), 'Not a 3D Gaussian PLY')
        refused('cut-short.ply', good[:-10], 'cut short')
        refused('rest-10.ply', good.replace(b'property float opacity\n', b''.join(b'property float f_rest_%d\n' % k for k in range(10)) + b'property float opacity\n'), '10 f_rest values')
        refused('odd.splat', bytes(33), '32-byte records')
        refused('picture.png', b'\x89PNG\r\n\x1a\n' + bytes(64), 'Open a .ply or .splat')
        refused('empty.ply', good.replace(b'element vertex %d' % n, b'element vertex 0', 1)[: good.index(b'end_header') + 11], 'no Gaussians')

        # half floats: the reader's own conversion against numpy's, over normal, tiny, huge and negative values
        values = np.concatenate([rng.normal(0, 1, 20000), rng.normal(0, 1e-5, 5000), [0, -0, 65504, 70000, -1e9, 6e-8, 3e-8, 1e-9, 2 ** -14, 2 ** -24]]).astype(np.float32)
        (tmp / 'v.bin').write_bytes(values.tobytes())
        script = ("import('" + (HERE / 'web/formats.js').as_uri() + "').then(({ toHalf }) => { const fs = require('fs'); const v = new Float32Array(fs.readFileSync(process.argv[1]).buffer.slice(0)); "
                  "fs.writeFileSync(process.argv[2], new Uint8Array(Uint16Array.from(v, toHalf).buffer)); });")
        subprocess.run(['node', '-e', script, str(tmp / 'v.bin'), str(tmp / 'h.bin')], check=True)
        got = np.fromfile(tmp / 'h.bin', '<u2')
        with np.errstate(over='ignore'):  # (70000 and -1e9 are meant to become infinities)
            want = values.astype(np.float16).view('<u2')
        check(np.array_equal(got, want), f'float to half: {np.sum(got != want)} of {len(values)} values differ from numpy')

        # the samples, written as PLY by the viewer's own writer and read here with numpy
        out = subprocess.run(['node', str(HERE / 'tools/sample_ply.mjs'), 'all', '--out', str(tmp / 'samples')], check=True, capture_output=True, text=True).stdout
        for path in sorted((tmp / 'samples').glob('*.ply')):
            data = path.read_bytes()
            end = data.index(b'end_header\n') + 11
            names = [line.split()[-1].decode() for line in data[:end].splitlines() if line.startswith(b'property')]
            count = int(next(line for line in data[:end].splitlines() if line.startswith(b'element vertex')).split()[-1])
            a = np.frombuffer(data[end:], '<f4').reshape(count, len(names))
            col = {name: a[:, k] for k, name in enumerate(names)}
            q = np.stack([col[f'rot_{k}'] for k in range(4)], 1)
            rgb = 0.5 + C0 * np.stack([col[f'f_dc_{c}'] for c in range(3)], 1)
            ok = (names[:9] == ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2'] and names[9:18] == [f'f_rest_{k}' for k in range(9)]
                  and np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5) and rgb.min() > -1e-6 and rgb.max() < 1 + 1e-6 and np.all(np.isfinite(a)))
            check(ok, f'sample {path.stem}: {count} Gaussians in the standard layout, unit quaternions, colors in 0..1')
        print(out.strip())
    print(f'\n{len(failures)} failed' if failures else '\nall passed')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
