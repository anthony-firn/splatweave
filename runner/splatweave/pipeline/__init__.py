"""One picture of any object -> 3D Gaussians, with open models, on one consumer NVIDIA GPU from 6 GB.

Stages (each resumable; `run` again goes on where it stopped):
  text     the prompt, encoded once (text.py; GPU)
  hero     a project from text: its picture, one frame of the video model drawn from the text alone (GPU)
  cutout   the object cut from the picture (rembg), placed as the root frame on a plain backdrop
  shape    the guide shape (picture + mask -> closed mesh; shape.py), used only to place cameras
  root     where the picture was taken from (the shape's outline fitted to the object's)
  plan     the camera network over the sphere (net.py)
  weave    clips of the video model through the network, each new view's camera fitted (weave.py; GPU per clip)
  fit      the Gaussians from the views (fit.py; GPU)
  export   out/gaussians.ply and out/gaussians.splat
"""
from __future__ import annotations

import time
import traceback

import numpy as np
from PIL import Image

from .project import STAGES, Project, atomic_json, gpu_command, read_json

CLIPS = 12  # clips made by `run` when no --clips was ever given (about an hour at fast quality)


def stage_cutout(p):
    from .cutout import root_frame
    frame, mask = root_frame(Image.open(p.input / 'picture.png'), *p.size)
    frame.save(p.work / 'root.png')
    Image.fromarray(mask.astype(np.uint8) * 255).save(p.work / 'root-mask.png')
    return f'object cut out: {mask.mean():.0%} of the frame'


def stage_shape(p):
    from . import shape
    kind = p.settings['shape']
    if kind in shape.ON_GPU:
        gpu_command(['shape', p.root], p.root)
    else:
        shape.build(p)
    rep = read_json(p.work / 'shape.json')
    if kind == 'none':
        return 'no guide shape: the first clips are drawn unguided, then the first fit guides the rest'
    return f"guide shape ({kind}): {rep['faces']:,} triangles, closed: {rep['watertight']}"


def stage_root(p):
    from .geom import find_root, sphere_view
    from .weave import Shape
    shape = Shape(p)
    mask = np.asarray(Image.open(p.work / 'root-mask.png')) > 127
    near = read_json(p.work / 'shape.json')['near']
    if shape.R is None:  # (no guide shape: the picture is taken to be from the usual height, the object filling it as usual)
        pose, K = sphere_view(np.asarray(near), shape.few, *p.size)
        atomic_json(p.work / 'root.json', {'pose': pose.tolist(), 'K': K.tolist(), 'overlap': 1., 'guess': True})
        return f"no guide shape: the picture is taken as seen from {p.settings['root_elevation']:.0f} degrees up"
    overlap, pose, K = find_root(shape.R, mask, near=None if near is None else np.asarray(near), sub=shape.sub)
    a = shape.R.alpha(pose, K, *p.size).cpu().numpy() > .5
    frame = np.asarray(Image.open(p.work / 'root.png').convert('RGB'), np.float32)
    Image.fromarray((frame * .5 + .5 * np.where(a[..., None], [0., 255., 80.], frame)).astype(np.uint8)).save(p.work / 'root-outline.png')
    atomic_json(p.work / 'root.json', {'pose': pose.tolist(), 'K': K.tolist(), 'overlap': round(overlap, 4)})
    return f'root camera found: outlines overlap {overlap:.0%}'


def stage_plan(p):
    from . import net
    from .weave import Shape
    s, root = p.settings, read_json(p.work / 'root.json')
    rep = net.plan(p.work / 'net', s['views'], Shape(p).few, *p.size, root['pose'], root['K'])
    Image.open(p.work / 'root.png').save(p.work / 'net' / 'pool' / 'root.png')
    Image.open(p.work / 'root-mask.png').save(p.work / 'net' / 'mask' / 'root.png')
    pose = np.asarray(root['pose'])
    atomic_json(p.work / 'net' / 'fitted.json', {'root': {'pose': root['pose'], 'K': root['K'], 'dir': (pose[:3, 3] / np.linalg.norm(pose[:3, 3])).round(5).tolist(),
                                                          'overlap': root['overlap'], 'moved_deg': 0., 'lens': 1., 'shift_px': [0., 0.],
                                                          'distance': round(float(np.linalg.norm(pose[:3, 3])), 3), 'given': True, 'guess': root.get('guess', False)}})
    return f"{rep['views']} views planned, {rep['links']} links, {rep['spacing_deg']} degrees apart"


def stage_text(p):
    from .text import texts
    have = read_json(p.work / 'prompt' / 'prompt.json', {})
    if all(have.get(k) == v for k, v in texts(p.settings['describe'], p.needs_picture).items()) and (p.work / 'prompt' / 'embeddings.npz').exists():
        return 'prompt already encoded'
    gpu_command(['text', p.root], p.root)
    return 'prompt encoded'


def stage_hero(p):
    if not p.needs_picture:
        return 'picture given' if p.meta.get('start') != 'text' else 'picture drawn from the text'
    gpu_command(['hero', p.root], p.root)
    rep = read_json(p.work / 'hero' / 'generated' / 'generation.json', {})
    return f"picture drawn from the text: input/picture.png ({rep.get('width')}x{rep.get('height')}, {rep.get('minutes')} min)"


def stage_weave(p, clips):
    from .weave import weave
    n = weave(p, clips)
    return f'{n} clips made'


def stage_fit(p, force=False):
    from .fit import fingerprint
    from .weave import open_net
    last = read_json(p.work / 'fit' / 'fit.json', {})
    if not force and last.get('fingerprint') == fingerprint(open_net(p)) and (p.out / 'gaussians.ply').exists():
        return 'the views have not changed since the last fit'
    gpu_command(['fit', p.root], p.root)
    rep = read_json(p.work / 'fit' / 'fit.json', {})
    return f"{rep.get('gaussians', 0):,} Gaussians, middle difference {rep.get('middle_difference')}"


def stage_export(p):
    from .export import ply_to_splat
    ply = p.out / 'gaussians.ply'
    if not ply.exists():
        raise RuntimeError('no Gaussians yet: the fit has not run')
    n = ply_to_splat(ply, p.out / 'gaussians.splat')
    return f"{n:,} Gaussians: out/gaussians.ply ({ply.stat().st_size / 1e6:.1f} MB), out/gaussians.splat ({(p.out / 'gaussians.splat').stat().st_size / 1e6:.1f} MB)"


def run(root, clips=None, quality=None, until=None):
    p = Project(root)
    p.set(quality=quality, clips=clips)
    clips = p.settings.get('clips') or CLIPS
    steps = {'text': stage_text, 'hero': stage_hero, 'cutout': stage_cutout, 'shape': stage_shape, 'root': stage_root, 'plan': stage_plan,
             'weave': lambda q: stage_weave(q, clips), 'fit': stage_fit, 'export': stage_export}
    for name in STAGES:
        if p.stage(name)['state'] == 'done' and name not in ('text', 'weave', 'fit', 'export'):
            continue
        t0 = time.time()
        p.mark(name, 'running', error=None)
        p.event(name, 'started', 0.)
        try:
            msg = steps[name](p)
        except BaseException as e:
            p.mark(name, 'failed', error=f'{type(e).__name__}: {e}')
            p.event(name, f'failed: {type(e).__name__}: {e}')
            (p.work / 'error.txt').write_text(traceback.format_exc())
            raise
        p.mark(name, 'done', seconds=round(time.time() - t0, 1))
        p.event(name, msg, 1., 0.)
        if name == until:
            break
    return p


def status(root):
    p = Project(root)
    st, s = p.state, p.settings
    lines = [f"{p.root}  ({s['quality']}: {s['width']}x{s['height']}, {s['steps']} steps a clip)"]
    for name in STAGES:
        row = st['stages'].get(name, {})
        extra = f" {row['progress']:.0%}" if row.get('progress') is not None and row.get('state') == 'running' else ''
        lines.append(f"  {name:7} {row.get('state', 'pending'):8}{extra}  {row.get('error') or row.get('msg') or ''}")
    net = p.work / 'net'
    if (net / 'lattice.json').exists():
        views = [k for k in read_json(net / 'lattice.json')['views'] if k != 'root']
        made = sum((net / 'pool' / f'{v}.png').exists() for v in views)
        lines.append(f"  views {made} of {len(views)} made; clips {len(list((net / 'clips').glob('*/done.json')))} of {s.get('clips') or CLIPS}")
    for f in ('gaussians.ply', 'gaussians.splat'):
        if (p.out / f).exists():
            lines.append(f"  out/{f}: {(p.out / f).stat().st_size / 1e6:.1f} MB")
    return '\n'.join(lines)
