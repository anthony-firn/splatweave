"""Each record's numbers for the judge (SPEC.md, stages 1-4), from c5's pictures, outlines and cameras, compared only
with the views the run held when the record was judged (c5.Run.pool_at). Cached outside the repository: the numbers
derive from c5's private pictures (SPLATWEAVE_JUDGE_WORK, default the job's tmp, agents/judge/splatweave)."""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from . import c5 as C5
from . import geometry as G

NEAREST, NB_MAX_DEG, HERO_MAX_DEG = 3, 40., 40.
STEP_M, ALLOW = .03, 1  # hull voxel (m) and votes against a voxel that still keep it


def work():
    p = Path(os.environ.get('SPLATWEAVE_JUDGE_WORK', '/tmp/splatweave/judge'))
    p.mkdir(parents=True, exist_ok=True)
    return p


def all_views(run):
    return [run.hero()] + [v for v in run.versions]


# --- likeness (stage 3) ---
def dino_all(run, log=print):
    """DINOv2 features of every version (and the hero), cached as WORK/dino/KEY.npz"""
    out = work() / 'dino'
    out.mkdir(exist_ok=True)
    todo = [v for v in all_views(run) if not (out / f"{v['key']}.npz").exists()]
    if not todo:
        return
    from .dino import Dino
    eyes = Dino()
    for v in todo:
        p = out / f"{v['key']}.npz"
        if p.exists():
            continue
        im = Image.open(v['image']).convert('RGB')
        m = C5.mask(v['alpha'])
        np.savez(p, **eyes.features(im, m))
        log('dino', v['key'])


_DINO, _PAIR = {}, {}


def dino(key):
    if key not in _DINO:
        z = np.load(work() / 'dino' / f'{key}.npz')
        _DINO[key] = {k: z[k] for k in z.files}
    return _DINO[key]


def pair_patch(a, b):
    """patch likeness of view a to view b, remembered (keys)"""
    if (a, b) not in _PAIR:
        _PAIR[a, b] = patch_likeness(dino(a), dino(b))
    return _PAIR[a, b]


def directions(run):
    """every camera's direction from the object's middle (the point nearest all optical axes)"""
    cams = {k: G.cam(e) for k, e in run.world.items()}
    mid = G.centre(list(cams.values()))
    d = {k: G.direction(c, mid) for k, c in cams.items()}
    for r in run.records:  # (a borrowed camera for the few frames no solve kept)
        if r['key'] not in d and r['camera']:
            d[r['key']] = G.direction(G.cam(r['camera']), mid)
    return d, mid


def neighbours(r, pool, dirs, k=NEAREST, max_deg=NB_MAX_DEG, hero_max_deg=HERO_MAX_DEG):
    """the k kept views nearest the record by camera angle within max_deg (the hero only within hero_max_deg)"""
    me = dirs[r['key']]
    near = []
    for v in pool:
        if v['key'] not in dirs:
            continue
        a = G.angle(me, dirs[v['key']])
        if a <= (hero_max_deg if v['name'] == 'hero' else max_deg):
            near.append((a, v))
    near.sort(key=lambda x: x[0])
    return near[:k]


def patch_likeness(a, b, min_share=.5):
    """local likeness of view a to view b: over a's object patches, the best cosine among b's object patches, averaged
    (each part of a should look like some part of b)"""
    pa = a['patches'][a['share'] >= min_share].astype(np.float32)
    pb = b['patches'][b['share'] >= min_share].astype(np.float32)
    if not len(pa) or not len(pb):
        return float('nan')
    return float((pa @ pb.T).max(1).mean())


PAIR_MAX_DEG, PAIR_MIN = 45., 8


def expected_likeness(pool, dirs, key='global'):
    """what kept views show of each other at a given angle, in this run's own pool: a line through (angle, likeness)
    of every pair of kept views within PAIR_MAX_DEG (None with fewer than PAIR_MIN pairs: too early in a run)"""
    keys = [v['key'] for v in pool if v['key'] in dirs]
    xs, ys = [], []
    F = {k: dino(k) for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = G.angle(dirs[a], dirs[b])
            if d <= PAIR_MAX_DEG:
                xs.append(d)
                ys.append(float(F[a]['global'] @ F[b]['global']) if key == 'global' else pair_patch(a, b))
    if len(xs) < PAIR_MIN:
        return None
    b, a = np.polyfit(xs, ys, 1)
    sd = float(np.std(np.asarray(ys) - (a + b * np.asarray(xs))))
    return float(a), float(b), sd, len(xs)


def likeness(r, pool, dirs):
    f = dino(r['key'])
    hero = dino('hero')
    near = neighbours(r, pool, dirs)
    g = [float(f['global'] @ dino(v['key'])['global']) for _, v in near]
    p = [pair_patch(r['key'], v['key']) for _, v in near]
    out = {'same_hero_local': float(f['global'] @ hero['global']), 'nb': [v['name'] for _, v in near], 'nb_deg': [round(a, 1) for a, _ in near],
           'id_nb': float(np.mean(g)) if g else None, 'id_nb_min': float(np.min(g)) if g else None,
           'id_patch': float(np.mean(p)) if p else None, 'id_patch_min': float(np.min(p)) if p else None,
           'hero_round_deg': round(G.angle(dirs[r['key']], dirs['hero']), 1)}
    for name, vals, kind in (('id_def', g, 'global'), ('patch_def', p, 'patch')):
        e = expected_likeness(pool, dirs, kind) if vals else None
        out[f'{name}_line'] = e
        # the shortfall from what kept views show each other at the same angles (larger is worse)
        out[name] = float(np.mean([e[0] + e[1] * a - x for (a, _), x in zip(near, vals)])) if e else None
    return out


# --- shape (stage 2) ---
class Carver:
    """each version's say on a voxel grid over the object, computed once (packed bits)"""

    def __init__(self, run, mid, step=STEP_M, log=print):
        self.run = run
        views = [v for v in all_views(run) if v['camera']]
        fin = [run.hero()] + [v for v in run.versions if v['camera'] and run.fitted.get(v['name'], {}).get('frame') == v['key']]
        coarse = G.Grid(mid - 4, mid + 4, .12)
        says = [G.carve(coarse, G.cam(v['camera'], G.SCALE), G.outline_for_carving(C5.mask(v['alpha'], (360, 640)))) for v in fin]
        inside = G.hull(says, allow=2, min_seen=len(says) // 2)  # (seen by half the views: no stray corners of the box)
        X = coarse.X[inside]
        lo, hi = X.min(0) - .15 * (X.max(0) - X.min(0)) - .12, X.max(0) + .15 * (X.max(0) - X.min(0)) + .12
        self.grid = G.Grid(lo, hi, step)
        log(f'grid {self.grid.n} ({len(self.grid.X)} voxels of {step} m), box {np.round(lo, 2)} .. {np.round(hi, 2)}')
        assert len(self.grid.X) < 4e6, 'grid too large for this machine'
        self.says = {}
        for v in views:
            s, o = G.carve(self.grid, G.cam(v['camera'], G.SCALE), G.outline_for_carving(C5.mask(v['alpha'], (360, 640))))
            self.says[v['key']] = (np.packbits(s), np.packbits(o))
        self.n = len(self.grid.X)

    def hull(self, keys, allow=ALLOW, min_seen=3):
        seen = np.zeros(self.n, np.int16)
        out = np.zeros(self.n, np.int16)
        for k in keys:
            if k in self.says:
                seen += np.unpackbits(self.says[k][0], count=self.n)
                out += np.unpackbits(self.says[k][1], count=self.n)
        return (seen >= min_seen) & (out <= allow)

    def measure(self, r, pool, allow=ALLOW):
        inside = self.hull([v['key'] for v in pool], allow)
        c = G.cam(r['camera'], G.SCALE)
        m = C5.mask(r['alpha'], (360, 640))
        sil = G.silhouette(self.grid, inside, c, m.shape)
        out = G.measures(m, sil) or {}
        out['hull_views'] = len(pool)
        return out, m, sil

    def self_check(self, near, pool, allow=ALLOW):
        """how well the kept views' hull predicts each of the nearest kept views when that view is left out of it: the
        hull's own error there (a loose hull at a ring's open end, outlines that disagree a little)"""
        out = []
        for _, v in near:
            if v['camera'] is None:
                continue
            rest = [u for u in pool if u['key'] != v['key']]
            mm, _, _ = self.measure(v, rest, allow)
            if mm.get('A'):
                out.append(mm)
        return out


def geometry_numbers(r):
    """stage 1, the parts measurable from the picture and the clip's log: edge margin (full size), size wander in the clip"""
    m = C5.mask(r['alpha'])
    fr = r['framing'].get('size', {})
    wander = (max(fr.values()) / min(fr.values()) - 1) if fr else None
    return {'edge_px': G.edge_margin(m), 'size_wander': wander}


def record_features(run, carver, dirs, log=print, records=None, name='records.json'):
    """each record's numbers (default: the calibration's 122), written to WORK/name"""
    rows = []
    for r in (run.calibration() if records is None else records):
        pool = run.pool_at(r['at'], exclude_clip=r['clip'])
        row = {'clip': r['clip'], 'view': r['view'], 'slot': r['slot'], 'key': r['key'], 'verdict': r['verdict'], 'by_hand': r['set_aside_by_hand'],
               'held_out_view': r['held_out_view'], 'camera_borrowed': r['camera_borrowed'], 'at': r['at'].isoformat(),
               'logged': r['logged'], 'claude': r['claude']}
        row.update(geometry_numbers(r))
        if r['key'] not in dirs:  # no camera yet (not placed or not solved): stages 2 and 3 are weak
            rows.append(row)
            log(r['clip'], r['view'], r['verdict'], 'no camera')
            continue
        row.update(likeness(r, pool, dirs))
        sh, _, _ = carver.measure(r, pool)
        row.update({f'shape_{k}': v for k, v in sh.items()})
        ref = carver.self_check(neighbours(r, pool, dirs), pool)
        row['shape_ref_n'] = len(ref)
        for k in ('A', 'W', 'H', 'out', 'miss', 'iou'):
            row[f'shape_ref_{k}'] = float(np.median([x[k] for x in ref])) if ref else None
        rows.append(row)
        log(r['clip'], r['view'], r['verdict'], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k.startswith(('id_', 'shape_A', 'shape_W', 'shape_iou'))})
    (work() / name).write_text(json.dumps(rows, indent=1, default=str))
    return rows
