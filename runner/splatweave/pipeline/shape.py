"""The guide shape: a closed surface for the object in the picture, used for two things only. Its depth picture tells
the video model where each camera stands, and its outline is what each view's camera is fitted to. No Gaussian is
placed on it for good (the fit starts there and is free from the first step).

Interface: a shape maker takes the object's picture (RGBA, cut out) and its mask and returns (mesh, near), a closed
trimesh in any frame with y up, and the direction the picture was taken from in that frame if the maker knows it
(None: found by search on the outline, geom.find_root).

  none      no guide shape at all: the first clips are drawn with no guide and their cameras are taken as asked;
            after BOOT clips a first Gaussian fit (which corrects the cameras) stands in for the shape from then on
            (weave.Shape). Framing uses a ball as large as the object.
  inflate   no model: the outline blown up like a cushion (round at its edges like a ball fitted inside the
            outline, as deep in the middle as the geometric mean of the outline's width and height). Front and back
            alike; it knows where the picture was taken from. The stand-in until an image-to-3D model is chosen.
"""
from __future__ import annotations

import math

import numpy as np

from .geom import SIZE, direction, look_at


def inflate(rgba, mask, elevation=15., work=160):
    import trimesh
    from PIL import Image
    from scipy import ndimage
    from skimage.measure import marching_cubes
    h, w = mask.shape
    s = work / max(h, w)
    m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((max(8, round(w * s)), max(8, round(h * s))), Image.BILINEAR)) > 127
    d = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    r = float(d.max())
    ys, xs = np.nonzero(m)
    deep = math.sqrt((np.ptp(xs) + 1) * (np.ptp(ys) + 1)) / 2  # (as deep as the geometric mean of width and height: a prior)
    thick = np.sqrt(np.clip(2 * r * d - d * d, 0, None)) * deep / r  # (a disc becomes a ball, stretched to that depth)
    depth = int(np.ceil(deep)) + 3
    z = np.arange(-depth, depth + 1, dtype=np.float32)
    occ = (np.abs(z)[None, None, :] <= thick[..., None]) & m[..., None]
    vol = ndimage.gaussian_filter(np.pad(occ.astype(np.float32), 2), 1.)
    verts, faces, _, _ = marching_cubes(vol, .5)
    verts -= 2  # (the padding)
    rows, cols = m.shape
    cam = np.column_stack([verts[:, 1] - cols / 2, verts[:, 0] - rows / 2, verts[:, 2] - depth])  # x right, y down, z away
    pose = look_at(direction(0., elevation) * 10., (0., 0., 0.))
    mesh = trimesh.Trimesh(cam @ pose[:3, :3].T, faces, process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh, direction(0., elevation)


MAKERS = {'inflate': inflate}  # name -> maker(rgba, mask, **options) -> (trimesh, near or None)
ON_GPU = set()                  # makers that load a model: run in a process of their own (worker task `shape`)


def make(kind, rgba, mask, **options):
    if kind not in MAKERS:
        raise ValueError(f'guide shape {kind!r} is not available here (have: {", ".join(MAKERS)})')
    mesh, near = MAKERS[kind](rgba, mask, **options)
    return normalise(mesh), near


def ball(count=20000, seed=3):
    """points and normals of a ball as large as the object: framing (and the fit's first Gaussians) with no shape"""
    n = np.random.default_rng(seed).normal(size=(count, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n * SIZE / 2, n


def build(project):
    """the project's guide shape: work/shape.ply (normalised), shape.json, and points on it (shape-points.npz)"""
    from PIL import Image
    from .geom import surfels
    from .project import atomic_json
    s = project.settings
    if s['shape'] == 'none':
        (project.work / 'shape-points.npz').unlink(missing_ok=True)
        rep = {'kind': 'none', 'near': direction(0., s['root_elevation']).round(5).tolist(), 'faces': 0, 'watertight': None, 'extent': None}
        atomic_json(project.work / 'shape.json', rep)
        return rep
    frame, mask = Image.open(project.work / 'root.png'), np.asarray(Image.open(project.work / 'root-mask.png')) > 127
    rgba = frame.convert('RGBA')
    rgba.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    mesh, near = make(s['shape'], rgba, mask, **({'elevation': s['root_elevation']} if s['shape'] == 'inflate' else {}))
    mesh.export(project.work / 'shape.ply')
    w, h = project.size
    pts, nrm = surfels(mesh, 2 * w * h)
    np.savez(project.work / 'shape-points.npz', pts=pts, nrm=nrm)
    rep = {'kind': s['shape'], 'near': None if near is None else np.round(near, 5).tolist(), 'faces': int(len(mesh.faces)),
           'watertight': bool(mesh.is_watertight), 'extent': np.round(mesh.extents, 3).tolist()}
    atomic_json(project.work / 'shape.json', rep)
    return rep


def normalise(mesh):
    """the box centred on the origin, the largest side SIZE long"""
    lo, hi = mesh.bounds
    mesh = mesh.copy()
    mesh.apply_translation(-(lo + hi) / 2)
    mesh.apply_scale(SIZE / float((hi - lo).max()))
    return mesh
