"""Read-only access to c5's records for the judge's calibration (SPEC.md, "Calibration data").

Nothing here writes to the run. The run's folder comes from SPLATWEAVE_C5 (default: the research repo's c5).

A *record* is one view one clip made and c5's Claude judge judged. The calibration used the 122 judged up to
CALIBRATED_UNTIL (52 keep, 54 doubt, 16 retire); c5 is live, and the records judged after it are the forward test's.
A *version* is any view a clip made, with when it joined the pool and when (if ever) it left; the pool at a time is
rebuilt from versions, so a record is compared only with views the run held when it was judged.
"""
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

DEFAULT = os.path.expanduser('~/data/splatweave-c5')
# The fit's nine held-out judge views (c5 notes): in the records like any other view; reported with and without.
HELD_OUT = ('v324', 'v306', 'v390', 'v364', 'v304', 'v579', 'v301', 'v314', 'v322')
CALIBRATED_UNTIL = datetime(2026, 12, 7, 20, 50, 56)  # grow-056's verdicts: the last records the thresholds saw


def root():
    return Path(os.environ.get('SPLATWEAVE_C5', DEFAULT))


def _t(s):
    return datetime.fromisoformat(s[:19]) if len(s) >= 19 else datetime.fromisoformat(s[:16])


def _json(p):
    return json.loads(Path(p).read_text())


class Run:
    """c5's orbit folder, read once"""

    def __init__(self, base=None):
        self.base = Path(base) if base else root()
        self.orbit = self.base / 'orbit'
        self.world = _json(self.orbit / 'world.json')['frames']
        self.fitted = _json(self.orbit / 'fitted.json')
        self.snaps = _json(self.orbit / 'snaps.json')
        self.records, self.versions = [], []
        self._read_clips()

    # --- pictures and cameras ---
    def frame_path(self, clip, i):
        return self.orbit / 'clips' / clip / 'frames' / f'f{i:02d}.png'

    def alpha_path(self, key):
        return self.orbit / 'alpha' / f'{key}.png'

    def hero(self):
        return {'name': 'hero', 'key': 'hero', 'image': self.base / 'orbit/given/hero.png', 'alpha': self.alpha_path('hero'),
                'camera': self.world['hero'], 'clip': None, 'made': datetime.min, 'gone': None}

    # --- the clips ---
    def _read_clips(self):
        drops = sorted(((e['dropped'], _t(e['at']), e) for e in self.snaps if 'dropped' in e), key=lambda x: x[1])
        for d in sorted((self.orbit / 'clips').iterdir()):
            if not (d / 'judge.json').exists() or not (d / 'clip.json').exists():
                continue
            clip, judged = d.name, _json(d / 'judge.json')
            slots = _json(d / 'clip.json')['frames']
            frames = sorted((d / 'frames').glob('f*.png'))
            step = (len(frames) - 1) // max(1, len(slots) - 1)
            at = _t(judged['at'])
            done = _json(d / 'done.json') if (d / 'done.json').exists() else {}
            given = [{'name': s['view'].lstrip('~'), 'i': k * step} for k, s in enumerate(slots) if s['given']]
            new = [(k, s) for k, s in enumerate(slots) if not s['given']]
            names = list(judged['views'])  # the judge's names, in slot order (a snap may rename a view afterwards)
            assert len(names) == len(new), (clip, names, new)
            for (k, s), v in zip(new, names):
                slot = s['view'].lstrip('~')
                i = k * step
                key = f'{clip}_f{i:02d}'
                gone = None
                if s['view'].startswith('~'):  # set aside at some point after it was made: the first drop of its name from then
                    gone = next((t for n, t, _ in drops if n == slot and t >= at.replace(second=0)), at)
                x = judged['views'][v]
                ver = {'name': slot, 'key': key, 'clip': clip, 'i': i, 'image': self.frame_path(clip, i), 'alpha': self.alpha_path(key),
                       'camera': self.world.get(key), 'made': at, 'gone': gone, 'verdict': x['verdict']}
                self.versions.append(ver)
                self.records.append({
                    'clip': clip, 'view': v, 'slot': slot, 'i': i, 'key': key, 'at': at, 'image': ver['image'], 'alpha': ver['alpha'],
                    'camera': self.world.get(key) or self._borrowed(slot), 'camera_borrowed': key not in self.world,
                    'verdict': x['verdict'], 'claude': {s_: x.get(s_) for s_ in ('identity', 'proportions', 'sharpness', 'drift')},
                    'logged': x.get('numbers', {}), 'given': given, 'set_aside_by_hand': False,
                    'held_out_view': v in HELD_OUT or slot in HELD_OUT,
                    'framing': done.get('framing', {}), 'edge': done.get('edge', {}).get(f'f{i:02d}', {}),
                })
        hand = {(e['clip'], e['dropped']) for e in self.snaps if 'dropped' in e and 'coordinator' in str(e.get('why', ''))}
        for r, v in zip(self.records, self.versions):
            r['set_aside_by_hand'] = v['by_hand'] = (r['clip'], r['slot']) in hand

    def calibration(self):
        out = [r for r in self.records if r['at'] <= CALIBRATED_UNTIL]
        assert len(out) == 122, len(out)
        return out

    def after(self, t=CALIBRATED_UNTIL):
        return [r for r in self.records if r['at'] > t]

    def _borrowed(self, name):
        """a frame no camera survives for (its clip's frames were left out of the last solve): the camera of the same
        node's version in the pool now (the same planned camera, made again)"""
        f = self.fitted.get(name)
        return {'pose': f['pose'], 'K': f['K']} if f and 'pose' in f else None

    def pool_at(self, t, exclude_clip=None, admit=('keep', 'doubt')):
        """the views the run held just before time t: for each name the latest version made before t, unless set aside
        by then; the hero always. c5 ran its judge in watch mode, so its pool also held views Claude retired: a version
        counts only if its verdict is in `admit` and no one set it aside by hand (the views a judge would have kept).
        Versions without a camera are left out (nothing to project)."""
        latest = {}
        for v in self.versions:
            if v['made'] < t and v['clip'] != exclude_clip:
                if v['name'] not in latest or v['made'] >= latest[v['name']]['made']:
                    latest[v['name']] = v
        out = [self.hero()]
        for v in latest.values():
            if v['gone'] is not None and v['gone'] <= t:
                continue
            if v['camera'] is None or v['verdict'] not in admit or v['by_hand']:
                continue
            out.append(v)
        return out


FEAT, PIX, FAR = 1.8, 1.4, 12.  # car_admit.py's region flags and domain


def admit_ratio(run, r):
    """c5's admission check of this record, where c5 recorded one (WEAVE_ADMIT=watch, from 2026-12-07 03:29): the worst
    redrawn region's b / B(deg) (>= 1 is 'plainly other'), or None when unrecorded or out of the fit's domain (weak)"""
    p = run.orbit / 'clips' / r['clip'] / 'admit' / 'admit.json'
    if not p.exists():
        return None
    e = _json(p)['views'].get(r['slot'])
    if not e or e['nearest_seen_deg'] > FAR:
        return None
    red = [c['b'] for c in e.get('cells', {}).values() if c['a'] >= FEAT and c['b'] >= PIX]
    return max(red) / e['severe_b'] if red else 0.


def labels(r):
    """'keep', 'doubt', 'retire' (Claude), and whether the owner's side set it aside by hand"""
    return r['verdict'], r['set_aside_by_hand']


def degrees_round(r):
    """the logged 'where' of the record: degrees round from the hero, degrees up"""
    w = r['logged'].get('where', '')
    try:
        a, b = w.split(',')
        return float(a.split('°')[0]), float(b.split('°')[0]) * (1 if 'up' in b else -1)
    except ValueError:
        return float('nan'), float('nan')


def mask(path, shape=None):
    from PIL import Image
    im = Image.open(path)
    if shape is not None and im.size != (shape[1], shape[0]):
        im = im.resize((shape[1], shape[0]), Image.BILINEAR)
    return np.asarray(im) > 127
