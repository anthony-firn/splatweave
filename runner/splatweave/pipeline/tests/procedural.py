"""A test picture made by code: a glazed mug with a handle on a pale floor, ray-marched in numpy (no model, no
downloaded picture). python -m splatweave.pipeline.tests.procedural OUT.png [SIZE]"""
from __future__ import annotations

import math
import sys

import numpy as np
from PIL import Image


def _cyl(p, r, h):
    q = np.stack([np.hypot(p[..., 0], p[..., 2]) - r, np.abs(p[..., 1]) - h], -1)
    return np.minimum(np.maximum(q[..., 0], q[..., 1]), 0) + np.linalg.norm(np.maximum(q, 0), axis=-1)


def mug_sdf(p):
    body = np.maximum(_cyl(p, 1., .65), -_cyl(p - np.array([0., .76, 0.]), .86, .65))
    x, y, z = p[..., 0] - 1.1, p[..., 1] + .02, p[..., 2]
    handle = np.maximum(np.hypot(np.hypot(x, y) - .36, z) - .09, .9 - p[..., 0])
    k = .06  # (a smooth join)
    hh = np.clip(.5 + .5 * (handle - body) / k, 0, 1)
    return handle * (1 - hh) + body * hh - k * hh * (1 - hh)


def mug(size=640, az=35., el=24., fov=30.):
    cam = 6. * np.array([math.sin(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(el)), math.cos(math.radians(az)) * math.cos(math.radians(el))])
    f = -cam / np.linalg.norm(cam)
    r = np.cross(f, [0., 1., 0.])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    t = math.tan(math.radians(fov) / 2)
    j, i = np.mgrid[0:size, 0:size]
    d = f + ((i + .5) / size * 2 - 1)[..., None] * t * r - ((j + .5) / size * 2 - 1)[..., None] * t * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = np.broadcast_to(cam, d.shape)
    dist, hit = np.zeros(d.shape[:2]), np.zeros(d.shape[:2], bool)
    for _ in range(120):
        s = mug_sdf(o + d * dist[..., None])
        hit |= s < 1e-3
        dist = np.where(hit, dist, dist + s)
    floor_t = (-.65 - cam[1]) / d[..., 1]
    on_floor = ~hit & (floor_t > 0)
    p = o + d * dist[..., None]
    e = 1e-3
    n = np.stack([mug_sdf(p + np.array(v)) - mug_sdf(p - np.array(v)) for v in ([e, 0, 0], [0, e, 0], [0, 0, e])], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    light = np.array([-.5, .85, .55])
    light /= np.linalg.norm(light)
    ao = 1 - sum(np.clip((k * .06 - mug_sdf(p + n * k * .06)) / (k * .06), 0, 1) * .5 ** k for k in range(1, 6))
    inside = (np.hypot(p[..., 0], p[..., 2]) < .93) & (p[..., 1] > -.6)
    base = np.where(inside[..., None], [.86, .84, .78], [.12, .42, .56])
    lam = np.clip(n @ light, 0, 1)
    h_ = light - d
    h_ /= np.linalg.norm(h_, axis=-1, keepdims=True)
    spec = np.clip((n * h_).sum(-1), 0, 1) ** 60 * .5
    col = base * (.22 * ao + .78 * lam * (.6 + .4 * ao))[..., None] + spec[..., None]
    fp = o + d * floor_t[..., None]
    shade = 1 - .55 * np.exp(-np.maximum(mug_sdf(fp + np.array([0, .65, 0]) * 0 + np.array([0., .02, 0.])), 0) * 5)
    sky = (.93 - .12 * (j / size))[..., None] * np.array([1., .99, .97])
    bg = np.where(on_floor[..., None], (.88 * shade)[..., None] * np.array([1., .98, .95]), sky)
    img = np.where(hit[..., None], col, bg)
    return Image.fromarray((np.clip(img, 0, 1) ** (1 / 1.1) * 255).astype(np.uint8))


if __name__ == '__main__':
    mug(int(sys.argv[2]) if len(sys.argv) > 2 else 640).save(sys.argv[1])
