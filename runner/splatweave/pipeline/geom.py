"""Cameras and a small point renderer (outline and depth of the guide shape), on the CPU or the GPU with the same code.

Conventions: a pose is camera-to-world (4x4), the camera looks along its +z, x to the right of the picture, y down
(the OpenCV way); K is the 3x3 lens in pixels. The world has y up. The guide shape is scaled so that its largest side
is SIZE long and its box is centred on the origin; cameras stand RADIUS from the middle.
"""
from __future__ import annotations

import math

import numpy as np

SIZE = 2.0     # the object's largest side, in world units
RADIUS = 4.2   # camera distance: about twice the object's largest side
FILL = .86     # share of the picture's width or height the object fills in a planned view


def look_at(pos, target, up=(0., 1., 0.)):
    pos = np.asarray(pos, np.float64)
    f = np.asarray(target, np.float64) - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, np.float64))
    if np.linalg.norm(r) < 1e-6:  # straight above or below: any right will do
        r = np.array([1., 0., 0.])
    r /= np.linalg.norm(r)
    c = np.eye(4)
    c[:3, 0], c[:3, 1], c[:3, 2], c[:3, 3] = r, np.cross(f, r), f, pos
    return c


def direction(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])


def az_el(d):
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    return math.degrees(math.atan2(d[0], d[2])) % 360, math.degrees(math.asin(float(np.clip(d[1], -1, 1))))


def angle(a, b):
    """degrees between two directions"""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return math.degrees(math.acos(float(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def project(pts, pose, K):
    """pixel u, v and depth z of world points"""
    c = (np.asarray(pts, np.float64) - pose[:3, 3]) @ pose[:3, :3]
    z = np.clip(c[:, 2], 1e-6, None)
    return c[:, 0] / z * K[0, 0] + K[0, 2], c[:, 1] / z * K[1, 1] + K[1, 2], c[:, 2]


def sphere_view(d, pts, w, h, target=(0., 0., 0.), dist=RADIUS, fill=FILL):
    """A camera in direction d from the object at distance dist, with the lens that makes the object fill the picture
    (a longer lens where the object is narrow from there): the cameras form one even sphere and no view wastes pixels.
    Up in the picture is the world's up."""
    target = np.asarray(target, np.float64)
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    pose = look_at(target + d * dist, target)
    c = (np.asarray(pts, np.float64) - pose[:3, 3]) @ pose[:3, :3]
    u, v = c[:, 0] / c[:, 2], c[:, 1] / c[:, 2]
    f = min(w * fill / (u.max() - u.min()), h * fill / (v.max() - v.min()))
    cx, cy = w / 2 - f * (u.max() + u.min()) / 2, h / 2 - f * (v.max() + v.min()) / 2
    return pose, np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])


def depth_picture(depth):
    """The control picture the video model is given for a view to make: nearer is brighter, nothing but the object
    (black around it: there is no floor, the views go all the way round)."""
    on = depth > 0
    if not on.any():
        return np.zeros(depth.shape + (3,), np.uint8)
    near, far = float(depth[on].min()) * .97, float(depth[on].max()) * 1.25
    g = np.where(on, np.clip((1 / np.clip(depth, 1e-3, None) - 1 / far) / (1 / near - 1 / far), 0, 1), 0)
    return np.rint(np.repeat(g[..., None], 3, -1) * 255).astype(np.uint8)


def surfels(mesh, count, seed=1):
    """points and normals spread evenly over the surface"""
    import trimesh
    pts, fi = trimesh.sample.sample_surface(mesh, count, seed=seed)
    return np.asarray(pts, np.float32), np.asarray(mesh.face_normals[fi], np.float32)


class PointRenderer:
    """The guide shape as dense points: outline (coverage) and depth by a z-buffer. Enough points per pixel and a
    small closing make a solid picture; it is a guide, so nothing finer is needed."""

    def __init__(self, pts, device='cpu'):
        import torch
        self.t, self.dev = torch, torch.device(device)
        self.pts = torch.as_tensor(np.asarray(pts, np.float32), device=self.dev)

    def _pixels(self, pose, K, w, h, pick):
        t = self.t
        P = self.pts if pick is None else self.pts[pick]
        pose = t.as_tensor(np.asarray(pose, np.float32), device=self.dev)
        c = (P - pose[:3, 3]) @ pose[:3, :3]
        z = c[:, 2]
        zc = z.clamp(min=1e-4)
        u, v = c[:, 0] / zc * float(K[0][0]) + float(K[0][2]), c[:, 1] / zc * float(K[1][1]) + float(K[1][2])
        return u.floor().long(), v.floor().long(), z

    def _close(self, a, r=1):
        F = self.t.nn.functional
        a = F.max_pool2d(a[None, None], 2 * r + 1, 1, r)
        return -F.max_pool2d(-a, 2 * r + 1, 1, r)[0, 0]

    def alpha(self, pose, K, w, h, pick=None):
        """1 where the shape covers the picture"""
        iu, iv, z = self._pixels(pose, K, w, h, pick)
        ok = (z > 1e-3) & (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
        a = self.t.zeros(h * w, device=self.dev)
        a[iv[ok] * w + iu[ok]] = 1.
        return self._close(a.view(h, w))

    def depth(self, pose, K, w, h, pick=None):
        """camera depth of the nearest surface per pixel (0: nothing), as a numpy array"""
        t = self.t
        iu, iv, z = self._pixels(pose, K, w, h, pick)
        d = t.full((h * w,), float('inf'), device=self.dev)
        for du in (-1, 0, 1):  # (each point covers 3 x 3 pixels, so the far side does not show through gaps)
            for dv in (-1, 0, 1):
                x, y = iu + du, iv + dv
                ok = (z > 1e-3) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
                d.scatter_reduce_(0, y[ok] * w + x[ok], z[ok], reduce='amin')
        d = d.view(h, w)
        F = t.nn.functional
        near = -F.max_pool2d(-t.where(t.isfinite(d), d, t.full_like(d, 1e9))[None, None], 3, 1, 1)[0, 0]
        d = t.where(d > near * 1.04, t.full_like(d, float('inf')), d)  # (a pixel much farther than its neighbours: far side through a gap)
        have = t.isfinite(d)
        cover = self._close(have.float()) > .5
        for _ in range(3):  # holes inside the outline take the nearest depth around them
            hole = cover & ~have
            if not hole.any():
                break
            near = -F.max_pool2d(-t.where(have, d, t.full_like(d, 1e9))[None, None], 3, 1, 1)[0, 0]
            d = t.where(hole & (near < 1e8), near, d)
            have = t.isfinite(d) & (d < 1e8)
        return t.where(have & cover, d, t.zeros_like(d)).cpu().numpy()


def iou(a, b, weight=None):
    w = 1. if weight is None else weight
    return float((np.minimum(a, b) * w).sum() / max(float((np.maximum(a, b) * w).sum()), 1e-6))


def find_root(R, mask, near=None, sub=None, scale=4):
    """Where a picture of the object was taken from: direction, height and lens whose outline of the guide shape
    best covers the object's outline in the picture (mask). For each trial the distance and the picture's middle
    are set so that the two outlines' boxes agree. near: a known direction to search around (else the whole
    sphere). Returns (overlap, pose, K) at the picture's size."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float64)
    small = np.asarray(_shrink(mask, scale)) > .5
    pts = R.pts.cpu().numpy()[sub if sub is not None else slice(None)].astype(np.float64)
    corners = pts[np.random.default_rng(3).choice(len(pts), min(20000, len(pts)), replace=False)]

    def trial(az, el, fov):
        f = .5 * w / math.tan(math.radians(fov) / 2)
        dist, cx, cy = RADIUS, w / 2, h / 2
        for _ in range(3):
            pose = look_at(direction(az, el) * dist, (0., 0., 0.))
            u, v, _ = project(corners, pose, np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]]))
            got = np.array([u.min(), v.min(), u.max(), v.max()])
            dist *= max((got[2] - got[0]) / (box[2] - box[0]), (got[3] - got[1]) / (box[3] - box[1]))
            cx += (box[0] + box[2]) / 2 - (got[0] + got[2]) / 2
            cy += (box[1] + box[3]) / 2 - (got[1] + got[3]) / 2
        return look_at(direction(az, el) * dist, (0., 0., 0.)), np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])

    def score(az, el, fov):
        pose, K = trial(az, el, fov)
        Ks = K.copy()
        Ks[:2] /= scale
        a = R.alpha(pose, Ks, small.shape[1], small.shape[0], pick=sub).cpu().numpy() > .5
        return iou(a, small), pose, K

    best = (-1., None, None, None)
    if near is None:
        grid = [(az, el, fov) for fov in (15., 25., 40., 55.) for el in (-20., -5., 5., 15., 25., 38., 55.) for az in range(0, 360, 10)]
    else:
        az0, el0 = az_el(near)
        grid = [(az0 + da, el0 + de, fov) for fov in (10., 18., 28., 40.) for de in (-6., 0., 6.) for da in (-8., 0., 8.)]
    for g in grid:
        s, pose, K = score(*g)
        if s > best[0]:
            best = (s, g, pose, K)
    az0, el0, fov0 = best[1]
    for fov in (fov0 * .8, fov0 * .9, fov0, fov0 * 1.1, fov0 * 1.25):
        for el in np.arange(el0 - 4, el0 + 4.1, 2.):
            for az in np.arange(az0 - 6, az0 + 6.1, 2.):
                s, pose, K = score(float(az), float(el), fov)
                if s > best[0]:
                    best = (s, (float(az), float(el), fov), pose, K)
    return best[0], best[2], best[3]


def _shrink(mask, scale):
    from PIL import Image
    h, w = mask.shape
    return np.asarray(Image.fromarray(np.asarray(mask, np.uint8) * 255).resize((w // scale, h // scale), Image.BILINEAR), np.float32) / 255
