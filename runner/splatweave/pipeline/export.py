"""Gaussians to files other tools read.

  gaussians.ply    the standard 3D Gaussian Splatting layout (x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity scale_0..2
                   rot_0..3; opacity as a logit, scales as logs, rotation w x y z, f_rest channel by channel). World y is up.
  gaussians.splat  the compact web format: 32 bytes each (position and scale as float32 x 3, colour and opacity as
                   uint8 x 4, rotation as uint8 x 4), largest and most opaque first; colour without direction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

C0 = 0.28209479177387814  # the 0th spherical harmonic


def write_ply(path, means, quats, log_scales, opacity_logit, dc, rest=None):
    """means [N,3], quats [N,4] (w x y z), log_scales [N,3], opacity_logit [N], dc [N,3], rest [N,K,3] or None"""
    n = len(means)
    rest = np.zeros((n, 15, 3), np.float32) if rest is None else np.asarray(rest, np.float32)
    cols = [np.asarray(means, np.float32), np.zeros((n, 3), np.float32), np.asarray(dc, np.float32).reshape(n, 3),
            rest.transpose(0, 2, 1).reshape(n, -1), np.asarray(opacity_logit, np.float32).reshape(n, 1),
            np.asarray(log_scales, np.float32), np.asarray(quats, np.float32)]
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2'] + [f'f_rest_{i}' for i in range(rest.shape[1] * 3)] + \
            ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    data = np.concatenate(cols, 1).astype('<f4')
    assert data.shape[1] == len(names)
    head = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n%send_header\n' % (n, ''.join(f'property float {k}\n' for k in names))
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        f.write(head.encode())
        f.write(data.tobytes())
    tmp.replace(path)
    return n


def read_ply(path):
    """{property: array} of a binary little-endian float PLY (as written above)"""
    raw = Path(path).read_bytes()
    end = raw.index(b'end_header\n') + len(b'end_header\n')
    head = raw[:end].decode().splitlines()
    n = int(next(x for x in head if x.startswith('element vertex')).split()[-1])
    names = [x.split()[-1] for x in head if x.startswith('property')]
    data = np.frombuffer(raw[end:end + 4 * n * len(names)], '<f4').reshape(n, len(names))
    return {k: data[:, i] for i, k in enumerate(names)}


def ply_to_splat(ply, out):
    p = read_ply(ply)
    scales = np.exp(np.stack([p['scale_0'], p['scale_1'], p['scale_2']], 1))
    alpha = 1 / (1 + np.exp(-p['opacity']))
    order = np.argsort(-scales.prod(1) * alpha)
    rgb = .5 + C0 * np.stack([p['f_dc_0'], p['f_dc_1'], p['f_dc_2']], 1)
    q = np.stack([p['rot_0'], p['rot_1'], p['rot_2'], p['rot_3']], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    n = len(order)
    buf = np.zeros(n, dtype=[('pos', '<f4', 3), ('scale', '<f4', 3), ('rgba', 'u1', 4), ('rot', 'u1', 4)])
    buf['pos'] = np.stack([p['x'], p['y'], p['z']], 1)[order]
    buf['scale'] = scales[order]
    buf['rgba'] = np.clip(np.rint(np.concatenate([rgb, alpha[:, None]], 1) * 255), 0, 255)[order]
    buf['rot'] = np.clip(np.rint(q * 128 + 128), 0, 255)[order]
    out = Path(out)
    tmp = out.with_name(out.name + '.tmp')
    tmp.write_bytes(buf.tobytes())
    tmp.replace(out)
    return n
