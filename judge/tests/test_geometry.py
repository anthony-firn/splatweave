"""Synthetic fixtures only: a box seen from a ring of cameras; its hull, silhouettes and outline measures."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swjudge import geometry as G  # noqa: E402

W, H, F = 320, 180, 300.
BOX = np.array([[-1.2, -.4, -.5], [1.2, .4, .5]])  # a car-like box: long x, short y (y down in OpenCV, so "height" is y)


def look_at(pos, target=np.zeros(3), up=np.array([0, -1., 0])):
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    P = np.eye(4)
    P[:3, :3] = np.stack([x, y, z], 1)
    P[:3, 3] = pos
    return {'pose': P.tolist(), 'K': [[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]]}


def ring(n=12, r=8., el=5.):
    e = math.radians(el)
    return [look_at(np.array([r * math.cos(e) * math.cos(a), -r * math.sin(e), r * math.cos(e) * math.sin(a)])) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def box_mask(c, box=BOX, shape=(H, W)):
    g = G.Grid(box[0], box[1], .02)
    uv, _ = G.project(c, g.X)
    m = np.zeros(shape, bool)
    ij = np.rint(uv).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[0])
    m[ij[ok, 1], ij[ok, 0]] = True
    from scipy import ndimage
    return ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=2))


def test_centre_is_the_middle():
    cams = [G.cam(e) for e in ring()]
    assert np.allclose(G.centre(cams), 0, atol=1e-6)


def _ring_hull():
    cams = [G.cam(e) for e in ring(36)]  # 10 degrees apart, as c5's ring
    grid = G.Grid([-2, -1, -1.5], [2, 1, 1.5], .04)
    says = [G.carve(grid, c, G.outline_for_carving(box_mask(c), 1)) for c in cams[1:]]  # the judged view left out
    return cams, grid, G.hull(says, allow=0)


def test_hull_of_a_box_matches_a_held_out_view():
    # (a box's sharp corners are the worst case for a hull without the view's own direction: a little wide)
    cams, grid, inside = _ring_hull()
    m = box_mask(cams[0])
    r = G.measures(m, G.silhouette(grid, inside, cams[0], m.shape))
    assert r['iou'] > .85 and abs(r['A'] - 1) < .1 and r['out'] < .03, r


def test_a_narrowed_view_reads_tall_for_its_width():
    cams, grid, inside = _ring_hull()
    plain = box_mask(cams[0])
    narrow = box_mask(cams[0], BOX * np.array([.75, 1, .75]))  # the same height, 25% narrower: the rear-wall failure
    p = G.measures(plain, G.silhouette(grid, inside, cams[0], plain.shape))
    r = G.measures(narrow, G.silhouette(grid, inside, cams[0], narrow.shape))
    assert r['A'] > 1.2 * p['A'] and r['W'] < .85 * p['W'], (p, r)


def test_one_bad_view_cannot_carve_the_hull_with_a_vote():
    cams = [G.cam(e) for e in ring(36)]
    grid = G.Grid([-2, -1, -1.5], [2, 1, 1.5], .04)
    says = [G.carve(grid, c, G.outline_for_carving(box_mask(c), 1)) for c in cams[2:]]
    bad = G.carve(grid, cams[1], box_mask(cams[1], BOX * np.array([.5, .5, .5])))
    m = box_mask(cams[0])
    strict = G.measures(m, G.silhouette(grid, G.hull(says + [bad], allow=0), cams[0], m.shape))
    voted = G.measures(m, G.silhouette(grid, G.hull(says + [bad], allow=1), cams[0], m.shape))
    assert voted['iou'] > strict['iou'] + .05 and voted['out'] < .03, (strict, voted)


def test_edge_margin():
    m = np.zeros((10, 20), bool)
    m[3:6, 5:18] = True
    assert G.edge_margin(m) == 2
