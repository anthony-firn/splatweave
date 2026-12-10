"""Clips of the video model through the camera network (net.next_clip), and each new view's camera fitted to the
guide shape's outline.

A clip: the given views' pictures as frames that are kept (mask black), depth pictures of the guide shape for the
frames to make (mask white), BETWEEN in-between cameras from each view to the next (thrown away afterwards), the root
picture and a finished neighbour as reference pictures. After the clip: two held views with a smear between them
disagree (the one fitted farther off is redone later); each new view gets its mask (rembg, trimmed by the guide
shape where its camera was fitted: a shadow or a stray piece of floor is not the object) and its camera.
"""
from __future__ import annotations

import json
import math
import shutil
import time

import numpy as np
from PIL import Image, ImageFilter

from . import cutout
from .geom import RADIUS, angle, depth_picture, direction, iou, look_at, sphere_view
from .net import BETWEEN, Net, next_clip
from .project import Project, atomic_json, gpu_command, read_json

BOOT = 2           # no guide shape: unguided clips before the first fit takes over as the guide
FAR = 28. / 1280   # camera fit: the mask is trimmed to the guide shape's outline widened by this share of the width


class Shape:
    """what guides the clips and the camera fits, as points: the guide shape's (all of them for depth pictures, a sample
    for outlines), or with no guide shape the last fit's Gaussians, or nothing yet (R None: unguided, cameras as asked).
    `few` frames the views: a sample of the points, or a ball as large as the object."""

    def __init__(self, project, device='cpu'):
        import os

        import torch
        from .geom import PointRenderer
        from .shape import ball
        torch.set_num_threads(min(4, os.cpu_count() or 1))  # (small renders: more threads only fight the other jobs)
        self.kind = 'shape'
        if (project.work / 'shape-points.npz').exists():
            self.pts = np.load(project.work / 'shape-points.npz')['pts']
        else:
            self.pts, self.kind = gaussian_points(project.work / 'fit' / 'checkpoint.npz'), 'gaussians'
        if self.pts is None:
            self.kind, self.R, self.sub, self.few = 'none', None, None, ball()[0]
            return
        self.R = PointRenderer(self.pts, device)
        self.sub = self.R.t.from_numpy(np.random.default_rng(2).choice(len(self.pts), min(60000, len(self.pts)), replace=False)).to(self.R.dev)
        self.few = self.pts[np.random.default_rng(3).choice(len(self.pts), min(20000, len(self.pts)), replace=False)].astype(np.float64)


def gaussian_points(checkpoint):
    """the centres of the fit's solid Gaussians (more than half opaque), or None before the first fit"""
    if not checkpoint.exists():
        return None
    z = np.load(checkpoint)
    pts = z['means'][z['opacity'] > 0].astype(np.float32)
    return pts if len(pts) >= 1000 else None


def open_net(project, shape=None):
    s = project.settings
    return Net(project.work / 'net', pts=None if shape is None else shape.few, ring=s['ring'], allow_below=s['allow_below'])


def edge(path):
    return float(np.asarray(Image.open(path).convert('L').filter(ImageFilter.FIND_EDGES), np.float32).mean())


def run_clip(project, net, shape, name, frames, refs, seed, kind, label=None):
    """frames: [(view, given)] in order. Returns the clip's report (done.json). label: how events name the clip."""
    label = label or f'clip {name}'
    d = net.path / 'clips' / name
    if (d / 'done.json').exists():
        return read_json(d / 'done.json')
    w, h = net.w, net.h
    record = {'frames': [{'view': v, 'given': g} for v, g in frames], 'references': refs, 'seed': seed, 'kind': kind}
    if read_json(d / 'clip.json', {}).get('frames') != record['frames'] or not (d / 'vace-manifest.json').exists():
        shutil.rmtree(d, ignore_errors=True)
        (d / 'in').mkdir(parents=True)
        step = BETWEEN + 1
        at = lambda v, g: net.camera(v)[0][:3, 3] if g and v != 'root' else net.X[v]  # noqa: E731 (a given view where its camera was fitted)
        slots = []
        for i, (v, g) in enumerate(frames):
            if i:
                a, b = at(*frames[i - 1]), at(v, g)
                slots += [{'at': a * (1 - k / step) + b * (k / step)} for k in range(1, step)]
            slots.append({'given': v} if g else {'at': net.X[v]})
        spec = []
        for i, sl in enumerate(slots):
            if 'given' in sl:
                Image.open(net.path / 'pool' / f"{sl['given']}.png").convert('RGB').save(d / 'in' / f'p{i:02d}.png')
            else:
                x = np.asarray(sl['at'], np.float64)
                pose, K = sphere_view(x / np.linalg.norm(x), shape.few, w, h, dist=float(np.linalg.norm(x)))
                guide = np.full((h, w, 3), 128, np.uint8) if shape.R is None else depth_picture(shape.R.depth(pose, K, w, h))  # (grey: no guide)
                Image.fromarray(guide).save(d / 'in' / f'c{i:02d}.png')
            Image.new('L', (w, h), 0 if 'given' in sl else 255).save(d / 'in' / f'm{i:02d}.png')
            spec.append({'id': f'f{i:02d}', 'control': f"in/{'p' if 'given' in sl else 'c'}{i:02d}.png", 'mask': f'in/m{i:02d}.png'})
        for j, r in enumerate(refs):
            Image.open(net.path / 'pool' / f'{r}.png').convert('RGB').save(d / 'in' / f'ref{j}.png')
        atomic_json(d / 'vace-manifest.json', {'width': w, 'height': h, 'frames': spec, 'references': [f'in/ref{j}.png' for j in range(len(refs))]})
        atomic_json(d / 'clip.json', record)
    t0 = time.time()
    project.event('weave', f'{label}: {sum(not g for _, g in frames)} views to make, {sum(g for _, g in frames)} given')
    gpu_command(['clip', project.root, name], project.root)
    gen, step = d / 'generated', BETWEEN + 1
    kept = float(np.median([edge(gen / f'f{i * step:02d}.png') for i in range(len(frames))]))
    smears, pairs = [], read_json(net.path / 'disagree.json', [])
    pairs = [p for p in pairs if not any(v in p for v, g in frames if not g)]  # (a view made again is no longer accused)
    for i in range(len(frames) - 1):
        (a, ga), (b, gb) = frames[i], frames[i + 1]
        if ga and gb and 'root' not in (a, b):
            worst = min(edge(gen / f'f{i * step + k:02d}.png') for k in range(1, step))
            if worst < .6 * kept:
                pairs.append(sorted([a, b]))
                smears.append([a, b, round(worst / kept, 2)])
    atomic_json(net.path / 'disagree.json', [list(p) for p in dict.fromkeys(tuple(sorted(p)) for p in pairs)])
    sheet = Image.new('RGB', (w // 4 * 17, h // 4), (24, 24, 24))  # every frame of the clip, small: to look at
    for i in range(17):
        sheet.paste(Image.open(gen / f'f{i:02d}.png').convert('RGB').resize((w // 4, h // 4)), (i * (w // 4), 0))
    sheet.save(d / 'frames.jpg', quality=85)
    changed, new = [], []
    for i, (v, g) in enumerate(frames):
        if g:
            continue
        im = Image.open(gen / f'f{i * step:02d}.png').convert('RGB')
        pool = net.path / 'pool' / f'{v}.png'
        if pool.exists():
            changed.append(float(np.abs(np.asarray(im, np.float32) - np.asarray(Image.open(pool).convert('RGB'), np.float32)).mean() / 255))
        im.save(pool)
        new.append(v)
    rep = {'clip': name, 'kind': kind, 'made': len(new), 'given': sum(g for _, g in frames), 'change': round(float(np.mean(changed)), 4) if changed else None,
           'minutes': round((time.time() - t0) / 60, 1), 'smears_between_held_views': smears, **read_json(gen / 'generation.json', {})}
    shutil.rmtree(d / 'in')
    shutil.rmtree(gen)  # (the kept frames are in the pool; the inputs are copies)
    for v in new:
        net.asked[v] = net.X[v] / np.linalg.norm(net.X[v])  # where its guide was drawn from
    net.save_asked()
    atomic_json(d / 'done.json', rep)  # (the views exist: whatever stops now, settle() fits their cameras)
    settle(net, shape)
    return rep


def settle(net, shape):
    """every made view's camera fitted, then the shell: snaps and drops, new nodes in holes and at crossings"""
    guessed = lambda n: shape.R is not None and net.fitted[n].get('guess')  # noqa: E731 (taken as asked, and now there is a guide)
    fit_cameras(net, shape, [n for n in net.names if n != 'root' and net.made(n) and (n not in net.fitted or guessed(n))])  # (root: stage root)
    return {'snap': net.snap(), 'added': net.fill() + net.cross()}


def fit_cameras(net, shape, names):
    for n in names:
        if net.made(n):
            net.fitted[n] = fit_view(net, shape, n)
    net.save_fitted()
    net._links()


def fit_view(net, shape, n, scale=4):
    """Where the view's camera really was: the video model draws the object a little turned or larger than asked.
    Direction round the object, height, size, the picture's middle and the lens move until the guide shape's outline
    covers the object's (Nelder-Mead from ten starts), first against the object as rembg cuts it, then against that
    mask trimmed by the shape where the fit put it. Kept: the most overlap for the least cut away, the least moved
    from the plan, the least change of lens. The final mask is saved for the Gaussian fit (net/mask/VIEW.png)."""
    from scipy import ndimage
    from scipy.optimize import minimize
    w, h = net.w, net.h
    sw, sh = w // scale, h // scale
    picture = Image.open(net.path / 'pool' / f'{n}.png').convert('RGB')
    full = cutout.mask_of(picture)
    if shape.R is None:  # (nothing to fit the outline to yet: the camera as asked; the Gaussian fit corrects it)
        Image.fromarray(full.astype(np.uint8) * 255).save(net.path / 'mask' / f'{n}.png')
        pose, K = net.camera(n)
        return {'pose': pose.round(6).tolist(), 'K': np.asarray(K).round(4).tolist(), 'dir': (pose[:3, 3] / np.linalg.norm(pose[:3, 3])).round(5).tolist(),
                'overlap_planned': None, 'overlap': 1., 'moved_deg': 0., 'round_deg': 0., 'up_deg': 0., 'larger': 1., 'distance': round(float(np.linalg.norm(pose[:3, 3])), 3),
                'lens': 1., 'shift_px': [0., 0.], 'mask_trimmed': 0., 'guess': True}
    small = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((sw, sh), Image.BILINEAR), np.float32) / 255  # noqa: E731
    target = small(full)
    v = net.views[n]
    K0, d0 = np.asarray(v['K'], np.float64), np.asarray(v['dir'], np.float64)
    az0, el0 = math.atan2(d0[0], d0[2]), math.asin(float(np.clip(d0[1], -1, 1)))
    px = w / 1280.

    def cam(x):
        az, el = az0 + math.radians(x[0]) / max(math.cos(el0), .2), float(np.clip(el0 + math.radians(x[1]), -1.55, 1.55))
        d = direction(math.degrees(az), math.degrees(el))
        K = K0.copy()
        K[0, 2], K[1, 2] = K0[0, 2] + x[3] * px, K0[1, 2] + x[4] * px
        K[0, 0] = K[1, 1] = K0[0, 0] * math.exp(x[5])
        return look_at(d * RADIUS * math.exp(x[5] - x[2]), (0., 0., 0.)), K, d

    def miss(x):
        pose, K, _ = cam(x)
        Ks = K.copy()
        Ks[:2] /= scale
        a = shape.R.alpha(pose, Ks, sw, sh, pick=shape.sub).cpu().numpy()
        # (the outline says little about distance: a change of lens has to earn its keep)
        return 1 - iou(a, target) + .02 * abs(x[5]) + (1. if abs(x[5]) > .4 else 0.)

    def search(s0):
        r = minimize(miss, s0, method='Nelder-Mead', options={'initial_simplex': s0 + np.vstack([np.zeros(6), np.diag([3., 3., .05, 14., 14., .15])]),
                                                                 'xatol': .02, 'fatol': 1e-4, 'maxfev': 400})
        return r.fun, r.x
    x0 = np.zeros(6)
    before = 1 - miss(x0)
    starts = [x0] + [np.array([0, 0, 0, 0, 0, l_]) for l_ in (-.15, -.3, .2)] + [np.array([a, b, 0, 0, 0, 0.]) for a, b in ((8, 0), (-8, 0), (0, 8), (0, -8), (0, 16), (0, -16))]
    found = [search(s) for s in starts]
    cands = [found[0][1]]
    best_start = min(found, key=lambda q: q[0])[1]
    if np.abs(best_start - cands[0]).max() >= .5:
        cands.append(best_start)
    best = None
    for x in cands:
        pose, K, d = cam(x)
        near = ndimage.binary_dilation(shape.R.alpha(pose, K, w, h, pick=shape.sub).cpu().numpy() > .5, iterations=max(1, int(FAR * w)))
        trimmed = trim(full, near)
        target = small(trimmed)
        f, x = search(x)
        cut = float((full & ~trimmed).sum() / max(full.sum(), 1))
        score = 1 - f + .02 * abs(x[5]) - .3 * cut - .002 * angle(cam(x)[2], d0) - .05 * abs(x[5])
        if best is None or score > best[0]:
            best = (score, f, x, trimmed, cut)
    _, f, x, trimmed, cut = best
    pose, K, d = cam(x)
    Image.fromarray(trimmed.astype(np.uint8) * 255).save(net.path / 'mask' / f'{n}.png')
    return {'pose': pose.round(6).tolist(), 'K': K.round(4).tolist(), 'dir': d.round(5).tolist(), 'overlap_planned': round(before, 4),
            'overlap': round(1 - f + .02 * abs(x[5]), 4), 'moved_deg': round(angle(d, d0), 2), 'round_deg': round(float(x[0]), 2), 'up_deg': round(float(x[1]), 2),
            'larger': round(math.exp(x[2]), 3), 'distance': round(RADIUS * math.exp(x[5] - x[2]), 3), 'lens': round(math.exp(x[5]), 3),
            'shift_px': [round(float(x[3] * px), 1), round(float(x[4] * px), 1)], 'mask_trimmed': round(cut, 4)}


def trim(full, near):
    """the mask without what lies well outside the guide shape (a shadow, a piece of floor): the largest piece left"""
    from scipy import ndimage
    m = ndimage.binary_opening(full & near, iterations=3)
    lab, k = ndimage.label(m)
    if k > 1:
        m = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, k + 1))))
    return ndimage.binary_fill_holes(m) & full if m.any() else full


def weave(project, clips):
    """Clips until the project has `clips` finished clips (or every view above the horizon exists)."""
    s = project.settings
    shape = Shape(project)
    net = open_net(project, shape)
    settle(net, shape)  # (stopped between a clip and its camera fit)
    clips_dir = net.path / 'clips'
    done = lambda: sorted(c.parent.name for c in clips_dir.glob('*/done.json'))  # noqa: E731
    minutes = [r['minutes'] for r in (read_json(clips_dir / n / 'done.json') for n in done()) if r.get('minutes')]
    failed = 0
    while len(done()) < clips:
        if shape.R is None and len(done()) >= BOOT and not (project.work / 'fit' / 'checkpoint.npz').exists():
            project.event('weave', f'no guide shape: a first fit of the {len(done())} unguided clips, to guide the rest')
            gpu_command(['fit', project.root, '--quick'], project.root)
            shape = Shape(project)
            net = open_net(project, shape)
            settle(net, shape)
        marks = read_json(project.work / 'fit' / 'marks.json', {})
        nxt = next_clip(net, marks)
        if nxt is None:
            project.event('weave', 'every view above the horizon is made and cross-linked', 1.)
            break
        kind, frames = nxt
        open_ = [c for c in clips_dir.iterdir() if (c / 'clip.json').exists() and not (c / 'done.json').exists()]
        name = next((c.name for c in open_ if read_json(c / 'clip.json')['frames'] == [{'view': v, 'given': g} for v, g in frames]), None)
        for c in open_:
            if c.name != name:  # (begun and never finished, and not what comes next)
                (net.path / 'retired').mkdir(exist_ok=True)
                shutil.move(c, net.path / 'retired' / f"{c.name}-{time.strftime('%m%d-%H%M%S')}")
        if name is None:
            used = [int(c.name.split('-')[1]) for c in list(clips_dir.iterdir()) + list((net.path / 'retired').glob('*')) if c.name.split('-')[0] == kind and c.name.split('-')[1].isdigit()]
            name = f'{kind}-{1 + max(used, default=-1):03d}'
        k = int(name.split('-')[1])
        path = [v for v, _ in frames if v != 'root']
        mid = path[len(path) // 2]
        ref = next((x for x in net.views[mid]['nb'] if net.made(x) and x not in path and x not in net.doubt), None)
        label = f'clip {len(done()) + 1} of {clips} ({name})'  # (one count everywhere: the log, the stage line, the worker's steps)
        atomic_json(project.work / 'weave-now.json', {'done': len(done()), 'target': clips, 'label': label,
                                                       'clip_seconds': 60 * float(np.mean(minutes or [s['clip_minutes']]))})
        try:
            rep = run_clip(project, net, shape, name, frames, ['root'] + ([ref] if ref else []), s['seed'] + k + (5000 if kind == 'cross' else 0), kind, label)
        except RuntimeError as e:
            failed += 1
            project.event('weave', f'{label} failed ({e}); {failed} in a row')
            if failed >= 3 or 'licence' in str(e):
                raise
            net = open_net(project, shape)
            settle(net, shape)
            continue
        failed = 0
        minutes.append(rep['minutes'])
        n_done, made = len(done()), sum(net.made(n) for n in net.names)
        eta = (clips - n_done) * float(np.mean(minutes)) * 60
        project.event('weave', f"{label} done in {rep['minutes']} min: {made} of {len(net.names)} views exist, {len(net.ok)} cameras fitted, "
                      f"{len(net.doubt)} doubtful", n_done / clips, eta, clip=name)
        if s['fit_every'] and n_done % s['fit_every'] == 0:
            gpu_command(['fit', project.root, '--quick'], project.root)
    return len(done())
