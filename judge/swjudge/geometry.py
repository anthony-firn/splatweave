"""Cameras, the visual hull of the kept views, and a new view's outline against it (SPEC.md, "Shape against
neighbours"). Object-agnostic: the hull comes from the views' outlines and cameras alone.

Cameras are c5's: pose = camera-to-world 4x4 (OpenCV axes: x right, y down, z forward), K = 3x3 pixels.
"""
import math

import numpy as np
from scipy import ndimage

SCALE = 2  # masks and silhouettes at half size (640 x 360 for c5's 1280 x 720)


def cam(entry, scale=1):
    P = np.asarray(entry['pose'], np.float64)
    K = np.asarray(entry['K'], np.float64).copy()
    K[:2] /= scale
    return {'R': P[:3, :3], 't': P[:3, 3], 'K': K}


def project(c, X):
    """world points (N, 3) -> pixels (N, 2), depth (N,)"""
    p = (X - c['t']) @ c['R']
    z = p[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = c['K'][0, 0] * p[:, 0] / z + c['K'][0, 2]
        v = c['K'][1, 1] * p[:, 1] / z + c['K'][1, 2]
    return np.stack([u, v], 1), z


def centre(cams):
    """the point nearest every camera's optical axis (least squares): the object's middle"""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in cams:
        d = c['R'][:, 2]
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ c['t']
    return np.linalg.solve(A, b)


def direction(c, mid):
    d = c['t'] - mid
    return d / np.linalg.norm(d)


def angle(a, b):
    return math.degrees(math.acos(float(np.clip(a @ b, -1, 1))))


class Grid:
    """voxel centres over a box"""

    def __init__(self, lo, hi, step):
        self.lo, self.hi, self.step = np.asarray(lo, float), np.asarray(hi, float), float(step)
        self.n = np.maximum(1, np.ceil((self.hi - self.lo) / step).astype(int))
        ax = [self.lo[i] + (np.arange(self.n[i]) + .5) * step for i in range(3)]
        self.X = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)


def carve(grid, c, m):
    """one view's say on every voxel: (seen: inside the picture and in front, out: seen and off the outline)"""
    h, w = m.shape
    uv, z = project(c, grid.X)
    ij = np.floor(uv).astype(np.int64)
    seen = (z > 0) & (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
    out = seen.copy()
    out[seen] = ~m[ij[seen, 1], ij[seen, 0]]
    return seen, out


def outline_for_carving(m, grow_px=2):
    """an outline a little fuller (calibration error ~1.5 px at full size), at the carving size"""
    return ndimage.binary_dilation(m, iterations=grow_px) if grow_px else m


def hull(says, allow=0, min_seen=3):
    """voxels inside: seen by >= min_seen views, and off the outline in at most `allow` of them (a vote, so one bad
    view cannot carve the hull)"""
    seen = np.zeros(len(says[0][0]), np.int32)
    out = np.zeros_like(seen)
    for s, o in says:
        seen += s
        out += o
    return (seen >= min_seen) & (out <= allow)


def silhouette(grid, inside, c, shape):
    """the hull drawn through camera c: every inside voxel as a square of its own projected size"""
    h, w = shape
    X = grid.X[inside]
    if not len(X):
        return np.zeros(shape, bool)
    uv, z = project(c, X)
    r = np.maximum(1, np.ceil(.5 * grid.step * c['K'][0, 0] / np.maximum(z, 1e-6))).astype(int)
    sil = np.zeros(shape, bool)
    for rad in np.unique(r):
        sel = r == rad
        ij = np.rint(uv[sel]).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        one = np.zeros(shape, bool)
        one[ij[ok, 1], ij[ok, 0]] = True
        sil |= ndimage.binary_dilation(one, structure=np.ones((2 * rad - 1, 2 * rad - 1), bool)) if rad > 1 else one
    return ndimage.binary_fill_holes(sil)


def extent(m):
    cols, rows = np.flatnonzero(m.any(0)), np.flatnonzero(m.any(1))
    if not len(cols):
        return None
    return cols[0], cols[-1] + 1, rows[0], rows[-1] + 1


def measures(m, sil):
    """the view's outline m against the hull's silhouette sil (both at one size):
       W, H     outline width, height / the silhouette's
       A        H / W: taller for its length than the kept views allow > 1 (the rear narrowing reads A > 1, W < 1)
       L, R     reach to the left, right of the silhouette's middle / the silhouette's
       iou      outline against silhouette
       out      share of the outline outside the silhouette (object where the kept views see none)
       miss     share of the silhouette the outline leaves empty"""
    e, s = extent(m), extent(sil)
    if e is None or s is None:
        return None
    ox0, ox1, oy0, oy1 = e
    hx0, hx1, hy0, hy1 = s
    mid = (hx0 + hx1) / 2
    W, H = (ox1 - ox0) / (hx1 - hx0), (oy1 - oy0) / (hy1 - hy0)
    inter, union = (m & sil).sum(), (m | sil).sum()
    return {'W': float(W), 'H': float(H), 'A': float(H / W), 'L': float((mid - ox0) / (mid - hx0)), 'R': float((ox1 - mid) / (hx1 - mid)),
            'iou': float(inter / union), 'out': float((m & ~sil).sum() / max(m.sum(), 1)), 'miss': float((sil & ~m).sum() / max(sil.sum(), 1))}


def edge_margin(m):
    """pixels from the object to the nearest picture edge (c5's edge check: >= 24 at full size)"""
    e = extent(m)
    if e is None:
        return 0
    h, w = m.shape
    x0, x1, y0, y1 = e
    return int(min(x0, y0, w - x1, h - y1))
