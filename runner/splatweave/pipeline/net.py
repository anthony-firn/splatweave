"""The camera network: views over the whole sphere round the object, links between neighbours, and the order in
which clips of the video model make them.

  views    golden angle over the sphere, pushed apart until even; each camera RADIUS from the middle with the lens that
           makes the object fill its picture. The user's picture is the root.
  links    neighbours nearer than 1.45 times the middle spacing; a clip is a smooth walk along links (never turning
           more than TURN, never along a link where the picture would roll more than ROLL).
  clips    17 frames carrying 5 views: three in-between frames from each view to the next (one view per step of the
           camera was drawn as motion blur), and the in-betweens are thrown away (each exists in one clip only, nothing
           cross-checks it). Given views are shown to the model and kept; the others are made.
  order    (next_clip) repairs first (a doubtful or badly marked view redone between two sound neighbours), then the
           ring (option: one line of views all round in a band of heights, from both ends), then growth from the root
           (the start fewest clips from the root first; below the horizon last), with cross-linking clips (a walk
           through finished views along links no clip has walked: every other view held, the ones between made again)
           before growing on from a view farther out than any cross-linked one.
  shell    after each clip the new views' cameras are fitted to the guide shape's outline (weave.fit_view); finished
           views stand where fitted, the rest are carried with their neighbours (deform). A view nearer another free
           node moves there (snap); one far from where it was asked for, or whose camera cannot be fitted, is dropped
           and made again (twice, then kept as doubtful). Holes in the shell and crossings of links get new nodes when
           two paths can pass through them (fill, cross).
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from .geom import RADIUS, angle, az_el, look_at, sphere_view
from .project import atomic_json, read_json

BETWEEN = 3                          # in-between frames from one view to the next (never kept)
FRAMES = 17                          # frames in a clip
VIEWS = (FRAMES - 1) // (BETWEEN + 1) + 1  # views in a clip (5)
TURN = 50.                           # degrees: the sharpest turn of a walk
ROLL = 22.                           # degrees: the most the picture may turn about its middle from one view to the next
MARK = .4                            # the fit's mark (rank) from which a view is redone
REDO = 2                             # so often at most is a view redone by a repairing clip
OVERLAP = .93                        # camera fit: outline overlap below this is doubtful
LENS = (.8, 1.2)                     # camera fit: lens change outside this is doubtful
SHIFT = 100. / 1280                  # camera fit: picture shift beyond this share of the width is doubtful
DROP_DEPTH = .07                     # a camera this share nearer or farther than the shell around it is dropped
HORIZON = math.sin(math.radians(-10.))
# In units of the middle spacing between neighbours (8.73 degrees for 560 views, where these were measured):
LINK_X, GAP_X, CLEAR_X, DROP_X, SAME_X, FIT_X = 1.45, .756, .40, .687, .23, 1.49


def plan(path, count, pts, w, h, root_pose, root_K, push=200):
    """A new network: count views over the sphere, the root picture's camera as 'root'. pts: the guide shape's points."""
    i = np.arange(count)
    y = -1 + 2 * (i + .5) / count
    az = i * math.pi * (3 - math.sqrt(5))
    P = np.column_stack([np.sqrt(1 - y * y) * np.sin(az), y, np.sqrt(1 - y * y) * np.cos(az)])
    for _ in range(push):  # (the seeds push each other apart until none is crowded)
        D = P[:, None, :] - P[None, :, :]
        r2 = (D * D).sum(-1) + np.eye(count)
        F = (D / r2[..., None] ** 2).sum(1)
        F -= (F * P).sum(1, keepdims=True) * P
        P = P + .0075 * F / (np.linalg.norm(F, axis=1).max() + 1e-12)
        P /= np.linalg.norm(P, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(P @ P.T, -1, 1))) + np.eye(count) * 999
    near = np.sort(ang, 1)[:, 0]
    link = float(np.median(near)) * LINK_X
    views = {}
    for k in range(count):
        pose, K = sphere_view(P[k], pts, w, h)
        a, e = az_el(P[k])
        views[f'v{k:03d}'] = {'pose': pose.tolist(), 'K': K.tolist(), 'az': round(a, 2), 'el': round(e, 2), 'dir': P[k].round(5).tolist(),
                              'nb': [f'v{j:03d}' for j in np.argsort(ang[k]) if ang[k, j] < link][:8]}
    rp = np.asarray(root_pose, np.float64)
    a, e = az_el(rp[:3, 3])
    views['root'] = {'pose': rp.tolist(), 'K': np.asarray(root_K).tolist(), 'az': round(a, 2), 'el': round(e, 2), 'dir': (rp[:3, 3] / np.linalg.norm(rp[:3, 3])).round(5).tolist(), 'nb': []}
    path.mkdir(parents=True, exist_ok=True)
    for sub in ('pool', 'mask', 'clips'):
        (path / sub).mkdir(exist_ok=True)
    atomic_json(path / 'lattice.json', {'views': views, 'link_deg': round(link, 2), 'size': [w, h],
                                        'nearest_deg': {'median': round(float(np.median(near)), 2), 'min': round(float(near.min()), 2), 'max': round(float(near.max()), 2)}})
    return {'views': count, 'links': sum(len(v['nb']) for v in views.values()) // 2, 'spacing_deg': round(float(np.median(near)), 2), 'link_deg': round(link, 2)}


class Net:
    def __init__(self, path, pts=None, ring='', allow_below=False):
        self.path = Path(path)
        lat = read_json(self.path / 'lattice.json')
        self.views, self.w, self.h = lat['views'], *lat['size']
        sp = lat['nearest_deg']['median']
        self.LINK, self.GAP, self.CLEAR, self.DROP, self.SAME, self.FIT = (x * sp for x in (LINK_X, GAP_X, CLEAR_X, DROP_X, SAME_X, FIT_X))
        self.ring, self.allow_below, self.pts = ring, allow_below, pts
        self.names = sorted(n for n in self.views if n != 'root')
        self.P0 = {n: np.asarray(self.views[n]['dir'], np.float64) for n in self.views}
        self.P = dict(self.P0)
        self.fitted = read_json(self.path / 'fitted.json', {})
        self.asked = {n: np.asarray(d, np.float64) for n, d in read_json(self.path / 'asked.json', {}).items()}
        self._links()

    # ---------------------------------------------------------------- the shell
    def made(self, n):
        return (self.path / 'pool' / f'{n}.png').exists()

    def off(self, n):
        """degrees between the fitted camera of n and where it was asked for (the plan, for a view with no record)"""
        return angle(self.fitted[n]['dir'], self.asked.get(n, self.P0[n]))

    def deform(self):
        """The shell follows the video model: a finished view whose camera was fitted near where it was asked for
        holds the shell where it stands; every other view is carried along with its neighbours."""
        names = [n for n in self.views if n != 'root']
        here = self.made
        self.fit = {n for n, f in self.fitted.items() if n in self.P0 and here(n) and f['overlap'] >= OVERLAP and self.off(n) <= self.FIT}
        self.doubt = {n for n in self.fitted if n in self.P0 and here(n)} - self.fit
        self.doubt |= {n for n in self.fit if self.off(n) > self.DROP or self.fitted[n].get('kept')}
        self.doubt |= {n for n in self.fit if float(np.linalg.norm(self.fitted[n].get('shift_px', [0, 0]))) > SHIFT * self.w or not LENS[0] <= self.fitted[n].get('lens', 1.) <= LENS[1]}
        # (of two held views between which the video model could only draw a smear, the one fitted farther off)
        self.doubt |= {max(pair, key=lambda n: self.fitted.get(n, {}).get('moved_deg', 0)) for pair in read_json(self.path / 'disagree.json', []) if all(here(n) for n in pair)}
        self.ok = self.fit - self.doubt
        self.X = self.carry(self.fit)
        self.X['root'] = np.asarray(self.views['root']['pose'])[:3, 3]
        for n in names:
            self.P[n] = self.X[n] / np.linalg.norm(self.X[n])

    def carry(self, hold):
        names = [n for n in self.views if n != 'root']
        off = {n: (np.asarray(self.fitted[n]['dir']) * self.fitted[n]['distance'] - self.P0[n] * RADIUS if n in hold else np.zeros(3)) for n in names}
        for _ in range(40):
            for n in names:
                if n not in hold:
                    off[n] = .8 * np.mean([off[m] for m in self.views[n]['nb']], 0)
        return {n: self.P0[n] * RADIUS + off[n] for n in names}

    def _links(self):
        self.deform()
        self.right = {n: np.asarray(self.views[n]['pose'])[:3, 0] for n in self.names}
        self.nb = {n: [m for m in self.views[n]['nb'] if self.roll(n, m) <= ROLL and float(self.P[n] @ self.P[m]) < math.cos(math.radians(self.SAME))] for n in self.names}

    def camera(self, n):
        """pose and lens as far as known: the fitted camera of a made view, else the planned one moved with the shell"""
        if n in self.fitted and self.made(n):
            return np.asarray(self.fitted[n]['pose']), np.asarray(self.fitted[n]['K'])
        if n == 'root':
            return np.asarray(self.views[n]['pose']), np.asarray(self.views[n]['K'])
        return look_at(self.X[n], (0., 0., 0.)), np.asarray(self.views[n]['K'])

    def save_fitted(self):
        atomic_json(self.path / 'fitted.json', self.fitted)

    def save_asked(self):
        atomic_json(self.path / 'asked.json', {n: d.round(5).tolist() for n, d in sorted(self.asked.items())})

    def _log(self, rows):
        if rows:
            atomic_json(self.path / 'snaps.json', read_json(self.path / 'snaps.json', []) + rows)

    def _rename(self, old, new):
        for c in (self.path / 'clips').glob('*/clip.json'):
            t = c.read_text()
            if f'"{old}"' in t:
                c.write_text(t.replace(f'"{old}"', f'"{new}"'))

    def snap(self):
        """A picture whose fitted camera lies nearer another node with no picture moves there; one still too far from
        its node, or whose camera could not be fitted, is dropped (it served its clip like an in-between) and its node is
        made again. A node dropped twice keeps the third, as doubtful."""
        moved, dropped, kept = [], [], []
        for n in sorted((n for n in self.fitted if n in self.P0 and n != 'root'), key=lambda n: -self.off(n)):
            f = self.fitted[n]
            if not self.made(n) or f['overlap'] < OVERLAP:
                continue
            d = np.asarray(f['dir'])
            j = max((m for m in self.names if m != n), key=lambda m: float(self.P[m] @ d))
            if self.made(j) or self.off(n) - angle(d, self.P[j]) < 1.5:
                continue
            for sub in ('pool', 'mask'):
                if (self.path / sub / f'{n}.png').exists():
                    shutil.move(self.path / sub / f'{n}.png', self.path / sub / f'{j}.png')
            self.fitted[j] = {**self.fitted.pop(n), 'moved_deg': round(angle(d, self.P0[j]), 2), 'snapped_from': n}
            self.asked[j] = self.P[j].copy()
            self.asked.pop(n, None)
            self._rename(n, j)
            moved.append({'from': n, 'to': j, 'at': time.strftime('%Y-%m-%dT%H:%M')})
        past = read_json(self.path / 'snaps.json', [])

        def off_shell(n):
            near = {m for k in self.views[n]['nb'] for m in [k] + self.views[k]['nb']} - {n}
            ds = [self.fitted[m]['distance'] for m in near if m in self.fitted and self.made(m)]
            return abs(self.fitted[n]['distance'] / (float(np.median(ds)) if len(ds) >= 3 else RADIUS) - 1)
        for n in sorted(self.fitted, key=lambda n: -off_shell(n) if n in self.P0 and n != 'root' else 0):
            f = self.fitted[n]
            if n not in self.P0 or n == 'root' or not self.made(n) or (f['overlap'] >= OVERLAP and self.off(n) <= self.DROP and off_shell(n) <= DROP_DEPTH):
                continue
            if sum(1 for e in past + dropped if e.get('dropped') == n) >= 2:
                if not f.get('kept'):
                    f['kept'] = True
                    kept.append(n)
                continue
            (self.path / 'dropped').mkdir(exist_ok=True)
            shutil.move(self.path / 'pool' / f'{n}.png', self.path / 'dropped' / f"{n}-{time.strftime('%H%M%S')}.png")
            (self.path / 'mask' / f'{n}.png').unlink(missing_ok=True)
            self._rename(n, '~' + n)  # (~: this frame of the clip is no view any more)
            dropped.append({'dropped': n, 'from_asked_deg': round(self.off(n), 2), 'overlap': f['overlap'], 'off_shell': round(off_shell(n), 3), 'at': time.strftime('%Y-%m-%dT%H:%M')})
            del self.fitted[n]
            self.asked.pop(n, None)
        if moved or dropped or kept:
            self.save_fitted()
            self.save_asked()
            self._log(dropped + moved)
        self._links()
        return {'snapped': [(e['from'], e['to']) for e in moved], 'dropped': [e['dropped'] for e in dropped]}

    def ways(self, x, around):
        """how many separate paths can pass through x: pairs of neighbours nearly opposite (a bend of at most TURN)"""
        def bend(a, b):
            return angle(x - a, b - x)
        pairs = sorted((bend(around[i], around[j]), i, j) for i in range(len(around)) for j in range(i + 1, len(around)))
        used, n = set(), 0
        for b, i, j in pairs:
            if b <= TURN and i not in used and j not in used:
                used |= {i, j}
                n += 1
        return n

    def fill(self, limit=6):
        """A node in each hole of the shell between settled views, placed so the links through it run on straight; only
        where two paths can pass through it (nothing that is not cross-referenced)."""
        from scipy.optimize import minimize
        i = np.arange(20000)
        y = -1 + 2 * (i + .5) / len(i)
        az = i * math.pi * (3 - math.sqrt(5))
        S = np.column_stack([np.sqrt(1 - y * y) * np.sin(az), y, np.sqrt(1 - y * y) * np.cos(az)])
        skip, added = np.zeros(len(S), bool), []
        while len(added) < limit:
            names = list(self.names)
            P = np.array([self.P[n] for n in names])
            root = self.X['root'] / np.linalg.norm(self.X['root'])
            far = np.degrees(np.arccos(np.clip(np.maximum((S @ P.T).max(1), S @ root), -1, 1)))
            far[skip] = 0
            k = int(far.argmax())
            if far[k] < self.GAP:
                break
            c = S[k]
            skip |= S @ c > math.cos(math.radians(self.GAP))
            if sum(1 for n in names if n in self.ok and angle(self.P[n], c) < self.LINK + 2) < 3:
                continue
            e1 = np.cross(c, [0., 1., 0.] if abs(c[1]) < .9 else [1., 0., 0.])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(c, e1)

            def at(u):
                v = c + u[0] * e1 + u[1] * e2
                return v / np.linalg.norm(v)

            def cost(u):
                x = at(u)
                d = np.degrees(np.arccos(np.clip(P @ x, -1, 1)))
                nb = [j for j in np.argsort(d) if d[j] < self.LINK][:8]
                if len(nb) < 3:
                    return 1e3
                through = np.mean([min(angle(x - P[a], P[b] - x) for b in nb if b != a) for a in nb])
                onward = np.mean([min([angle(P[a] - x, self.P[m] - P[a]) for m in self.views[names[a]]['nb']] or [90.]) for a in nb])
                return through + onward + 4. * float((np.maximum(0, self.GAP - np.append(d, angle(x, root))) ** 2).sum()) + 2. * float(d[nb].std())
            r = minimize(cost, np.zeros(2), method='Nelder-Mead', options={'initial_simplex': np.array([[0, 0], [.03, 0], [0, .03]]), 'xatol': 1e-4, 'fatol': 1e-3, 'maxfev': 300})
            x = at(r.x)
            d = np.degrees(np.arccos(np.clip(P @ x, -1, 1)))
            nb = [names[j] for j in np.argsort(d) if d[j] < self.LINK][:8]
            if len(nb) < 3 or d.min() < self.GAP - 1.5 or self.ways(x, [self.P[m] for m in nb]) < 2:
                continue
            added.append({'added': self._node(x, nb), 'links': nb, 'hole_deg': round(float(far[k]), 1), 'at': time.strftime('%Y-%m-%dT%H:%M')})
        return self._save(added)

    def _node(self, x, nb):
        """a new node in direction x (as the shell stands now), linked to nb"""
        off = .8 * np.mean([self.X[m] - self.P0[m] * RADIUS for m in nb], 0)
        p0 = x * float(np.mean([np.linalg.norm(self.X[m]) for m in nb])) - off
        p0 /= np.linalg.norm(p0)
        pose, K = sphere_view(p0, self.pts, self.w, self.h)
        name = f"v{1 + max(int(n[1:]) for n in self.names):03d}"
        a, e = az_el(p0)
        self.views[name] = {'pose': pose.tolist(), 'K': K.tolist(), 'az': round(a, 2), 'el': round(e, 2), 'dir': p0.round(5).tolist(), 'nb': list(nb), 'added': True}
        for m in nb:
            self.views[m]['nb'].append(name)
        self.names = sorted(self.names + [name])
        self.P0[name] = p0
        self._links()
        return name

    def _unlink(self, a, b):
        self.views[a]['nb'].remove(b)
        self.views[b]['nb'].remove(a)

    def _save(self, added):
        if added:
            lat = read_json(self.path / 'lattice.json')
            lat['views'] = self.views
            atomic_json(self.path / 'lattice.json', lat)
            self._log(added)
        return added

    def cross(self, limit=8):
        """Where two links cross between settled views, a node at the crossing with both links through it: a frame made
        there is on two clips' ways, so it has its cross reference and is a view to keep."""
        added = []
        for n in [n for n in self.names if self.views[n].get('added')]:  # a link that runs through an added node is cut there
            for a in list(self.views[n]['nb']):
                for b in list(self.views[n]['nb']):
                    if a < b and b in self.views[a]['nb'] and angle(self.P[a], self.P[n]) + angle(self.P[n], self.P[b]) - angle(self.P[a], self.P[b]) < .3:
                        self._unlink(a, b)
                        added.append({'link_through_node': [a, n, b], 'at': time.strftime('%Y-%m-%dT%H:%M')})
        settled = lambda n: n in self.ok or self.views[n].get('added')  # noqa: E731
        while sum('added' in e for e in added) < limit:
            E = sorted({tuple(sorted((n, m))) for n in self.names for m in self.views[n]['nb']})
            if not E:
                break
            A, B = np.array([self.P[a] for a, _ in E]), np.array([self.P[b] for _, b in E])
            N = np.cross(A, B)
            mid = A + B
            mid /= np.linalg.norm(mid, axis=1, keepdims=True)
            allP = np.array([self.P[n] for n in self.names])
            found = None
            for i, (a, b) in enumerate(E):
                for j in np.where(mid @ mid[i] > math.cos(math.radians(self.LINK)))[0]:
                    c, d = E[j]
                    if j <= i or len({a, b, c, d}) < 4 or sum(map(bool, map(settled, (a, b, c, d)))) < 3:
                        continue
                    x = np.cross(N[i], N[j])
                    x = x / np.linalg.norm(x) * (1 if x @ mid[i] > 0 else -1)
                    if not all(np.cross(p, x) @ n_ > 0 and np.cross(x, q) @ n_ > 0 for p, q, n_ in ((A[i], B[i], N[i]), (A[j], B[j], N[j]))):
                        continue
                    clear = float(np.degrees(np.arccos(np.clip((allP @ x).max(), -1, 1))))
                    if clear >= self.CLEAR and (found is None or clear > found[0]):
                        found = (clear, x, (a, b), (c, d))
            if found is None:
                break
            clear, x, e1, e2 = found
            self._unlink(*e1)
            self._unlink(*e2)
            added.append({'added': self._node(x, list(e1 + e2)), 'at_crossing_of': [list(e1), list(e2)], 'nearest_deg': round(clear, 1), 'at': time.strftime('%Y-%m-%dT%H:%M')})
        if added:
            self._links()
        return self._save(added)

    # ---------------------------------------------------------------- walks
    def roll(self, a, b):
        """how far the picture turns about its middle between two views: a's right carried the shortest way to b"""
        da, db, r = self.P[a], self.P[b], self.right[a]
        ax = np.cross(da, db)
        sn, cs = float(np.linalg.norm(ax)), float(da @ db)
        if sn > 1e-9:
            ax = ax / sn
            r = r * cs + np.cross(ax, r) * sn + ax * float(ax @ r) * (1 - cs)
        return angle(r, self.right[b])

    def turn(self, a, b, c):
        return angle(self.P[b] - self.P[a], self.P[c] - self.P[b])

    def walk(self, path, length, want):
        """on from path (two views or more) to `length` views, never turning more than TURN, taking the neighbour that
        `want` likes best (lower is better; None: not allowed)"""
        path = list(path)
        while len(path) < length:
            best = None
            for c in self.nb[path[-1]]:
                if c in path:
                    continue
                t = self.turn(path[-2], path[-1], c)
                if t > TURN:
                    continue
                w = want(path[-1], c)
                if w is not None and (best is None or t / TURN + w < best[0]):
                    best = (t / TURN + w, c)
            if best is None:
                break
            path.append(best[1])
        return path

    def history(self):
        """the finished clips replayed in order: each view's clips from the root (depth), how often a cross-linking clip
        has redone it, which links have been walked (2 growing, 3 cross-linking), the clip being made now"""
        depth, redone, walked, now = {'root': 0}, {}, {}, None
        dirs = [d for d in (self.path / 'clips').iterdir() if (d / 'clip.json').exists()]
        for d in sorted(dirs, key=lambda d: (d / 'done.json').stat().st_mtime if (d / 'done.json').exists() else 9e18):
            fr = read_json(d / 'clip.json')['frames']
            ids = [f['view'] for f in fr if f['view'] != 'root']
            if not (d / 'done.json').exists():
                now = {'name': d.name, 'ids': ids}
                continue
            cross = d.name.startswith('cross')
            g = 1 + min([depth.get(f['view'], 0) for f in fr if f['given']] or [0])
            for f in fr:
                if not f['given']:
                    depth[f['view']] = min(depth.get(f['view'], 99), g) if cross else g
                    if cross:
                        redone[f['view']] = redone.get(f['view'], 0) + 1
            for e in zip(ids, ids[1:]):
                e = tuple(sorted(e))
                walked[e] = max(walked.get(e, 0), 3 if cross else 2)
        return depth, redone, walked, now

    def below(self, n):
        return not self.allow_below and float(self.P0[n][1]) < HORIZON


def trim(path):
    """a clip has 4k + 1 frames, BETWEEN of them from each view to the next"""
    n = len(path)
    while n > 2 and ((n - 1) * (BETWEEN + 1)) % 4:
        n -= 1
    return path[:n]


def next_clip(net, marks=None, head_len=2):
    """('cross' | 'grow', [(view, given)]) or None when every view above the horizon exists and is cross-linked."""
    depth, redone, walked, _ = net.history()
    made = {n for n in net.names if net.made(n)}
    key = lambda x, y: tuple(sorted((x, y)))  # noqa: E731
    want, side = wanted(net, depth, redone, made, marks or {})
    fix = repair(net, depth, walked, made, want, side)
    if fix:
        return 'cross', [(n, i % 2 == 0) for i, n in enumerate(fix)]
    ring = net.ring and ring_clip(net, depth, made)
    if ring:
        return 'grow', ring
    among = lambda cur, c: (None if c not in made else (-1. if key(cur, c) not in walked else .3))  # noqa: E731
    best = None
    for u in sorted(made):
        for v in net.nb[u]:
            if v not in made or key(u, v) in walked:
                continue
            path = net.walk(net.walk([u, v], 3, among)[::-1], VIEWS, among)
            path = path[:len(path) - (len(path) + 1) % 2]  # (an odd number: both ends are held)
            if len(path) < 3:
                continue
            again = path[1::2]
            if any(x in net.doubt for x in path[::2]):
                continue  # (a doubtful view holds nothing)
            if any(x not in net.doubt and (redone.get(x, 0) >= 1 or depth.get(x, 9) <= 1) for x in again):
                continue
            new = sum(1 for e in zip(path, path[1:]) if key(*e) not in walked)
            if new < len(path) - 2:
                continue
            score = new + 2. * sum(x in net.doubt for x in again) - .3 * min(depth.get(x, 9) for x in path)
            if best is None or score > best[0]:
                best = (score, path)
    cross = best and ('cross', [(n, i % 2 == 0) for i, n in enumerate(best[1])])
    fresh = lambda cur, c: (-1. if c not in made else .2)  # noqa: E731
    given = lambda n: n == 'root' or n in made  # noqa: E731
    heads = [['root', s] for s in net.names if float(net.P[s] @ net.P['root']) > math.cos(math.radians(net.LINK))]
    heads += [net.walk([v, u], head_len, lambda cur, c: (0. if c in made else None))[::-1] for u in sorted(made) for v in net.nb[u] if v in made]
    ask = {t for t in side.values() if t not in made and t in net.names and not net.below(t)}
    best = None
    for strict, least in [(s, l_) for s in (True, False) for l_ in (min(3, VIEWS - head_len), 2, 1)]:
        for head in heads:
            path = trim(net.walk(head, VIEWS, fresh))
            new = [n for n in path if not given(n)]
            if len(new) < least:
                continue
            start = path[:path.index(new[0])]
            if strict and any(x in net.doubt for x in path if given(x)):
                continue  # (nothing is built on a doubtful view while a clip can start elsewhere)
            hd = max(depth.get(x, 9) for x in start)
            below = any(net.below(n) for n in new)
            score = -10000. * below - 100. * hd + len(new) + .25 * (len(path) - len(new)) + (.8 if given(path[-1]) else 0) + 3. * sum(n in ask for n in new)
            if best is None or score > best[0]:
                best = (score, path, hd)
        if best and best[0] > -5000:
            break
    farthest = max([depth.get(n, 0) for n in made] or [0])
    if best and best[0] < -5000:
        best = None  # (what is left to grow is below the horizon)
    if best and (not cross or best[2] < farthest):
        return 'grow', [(n, given(n)) for n in best[1]]
    if cross:
        return cross
    above = lambda cur, c: (None if c not in made and net.below(c) else fresh(cur, c))  # noqa: E731
    pair = next(((m, n) for n in net.names if n not in made and not net.below(n) for m in net.nb[n] if m in made), None)
    if pair:
        return 'grow', [(n, n in made) for n in trim(net.walk(list(pair), VIEWS, above))]
    return None


def ring_clip(net, depth, made):
    """The growing clip that reaches farthest into the widest stretch round the object, inside the ring's band of
    heights, where no view stands; the two ends of the line take turns (the one fewer clips from the root first) and
    the clip in which they meet is held from both sides. None: the ring is closed, or no clip can go on."""
    low, high = (float(x) for x in net.ring.split(','))
    az = lambda n: math.degrees(math.atan2(net.P[n][0], net.P[n][2])) % 360  # noqa: E731
    up = lambda n: math.degrees(math.asin(float(np.clip(net.P[n][1], -1, 1))))  # noqa: E731
    band = lambda n: low <= up(n) <= high  # noqa: E731
    have = sorted(az(n) for n in ['root'] + [n for n in made if band(n)])
    gap, a0 = max(((b - a) % 360 or 360., a) for a, b in zip(have, have[1:] + have[:1]))
    if gap < net.LINK:
        return None
    into = lambda n: min((az(n) - a0) % 360, (a0 + gap - az(n)) % 360) if 0 < (az(n) - a0) % 360 < gap else None  # noqa: E731
    given = lambda n: n == 'root' or n in made  # noqa: E731
    free = lambda c: c not in made and band(c)  # noqa: E731
    away = lambda n, e: abs((az(n) - e + 180) % 360 - 180)  # noqa: E731
    side = lambda n: away(n, a0 + gap) < away(n, a0)  # noqa: E731
    reach = lambda n: into(n) if into(n) is not None else -min(away(n, a0), away(n, a0 + gap))  # noqa: E731
    heads = [['root', s] for s in net.names if (s in made or free(s)) and float(net.P[s] @ net.P['root']) > math.cos(math.radians(net.LINK))]
    heads += [[v, u] for u in sorted(made) for v in net.nb[u] if v in made]

    def walks(path):
        if len(path) == VIEWS or given(path[-1]) and not given(path[-2]):
            yield path
            return
        on = [c for c in net.nb[path[-1]] if c not in path and (free(c) or c in made and not given(path[-1])) and net.turn(path[-2], path[-1], c) <= TURN]
        if not on and not given(path[-1]):
            yield path
        for c in on:
            yield from walks(path + [c])
    best = {}
    for head in heads:
        if any(x in net.doubt for x in head if x != 'root'):
            continue
        hd = max(depth.get(x, 9) for x in head if given(x))
        for path in walks(head):
            path = trim(path)
            new = [n for n in path if not given(n)]
            if not new or given(path[-1]) and path[-1] in net.doubt:
                continue
            last = new[-1]
            on = given(path[-1]) or any(free(c) and into(c) is not None and c not in path and net.turn(path[-2], last, c) <= TURN for c in net.nb[last])
            score = reach(last) - abs(up(last) - (low + high) / 2) - 8. * hd + (2. * net.LINK if given(path[-1]) and side(path[-1]) != side(path[path.index(new[0]) - 1]) else 0.) - (0. if on else 2. * net.LINK)
            if side(last) not in best or score > best[side(last)][0]:
                best[side(last)] = (score, path, hd)
    best = min(best.values(), key=lambda b: (b[2], -b[0]), default=None)
    return best and [(n, given(n)) for n in best[1]]


def wanted(net, depth, redone, made, marks):
    """Views to redo first, with how much: a doubtful one (camera fit), and one the Gaussian fit marks as far from the
    object all views make (marks: {view: {rank, toward, at}}); also the neighbour on whose side the fit's difference
    sits. A mark older than its picture does not count, nor one for a view of the first clips, nor a view redone REDO
    times."""
    want, side = {n: 2. for n in net.doubt if n in made}, {}
    for n, m in marks.items():
        if n not in made or (net.path / 'pool' / f'{n}.png').stat().st_mtime > m.get('at', 0):
            continue
        if m.get('rank', 0) >= MARK and (n in want or depth.get(n, 9) > 1):
            want[n] = want.get(n, 0.) + 1. + m['rank']
        if n in want and m.get('toward'):
            side[n] = m['toward']
    want = {n: w for n, w in want.items() if redone.get(n, 0) < REDO}
    return want, {n: t for n, t in side.items() if n in want}


def repair(net, depth, walked, made, want, side):
    """The clip that redoes the most wanted view: straight through it from one finished neighbour to the one opposite,
    both held, and on through a second wanted view where the line goes on to a view that can be held."""
    key = lambda x, y: tuple(sorted((x, y)))  # noqa: E731
    best = None
    for x in sorted(want):
        for a in net.nb[x]:
            for b in net.nb[x]:
                if a == b or a not in made or b not in made or net.turn(a, x, b) > TURN:
                    continue
                paths = [[a, x, b]] if a < b else []
                paths += [[a, x, b, y, c] for y in net.nb[b] if y in want and y not in (a, x) and net.turn(x, b, y) <= TURN
                          for c in net.nb[y] if c in made and c not in (a, x, b) and net.turn(b, y, c) <= TURN]
                for path in paths:
                    links = [walked.get(key(*e), 0) for e in zip(path, path[1:])]
                    if min(links) >= 3:
                        continue  # (made before)
                    again = path[1::2]
                    if any(path[2 * i] in net.doubt and path[2 * i + 2] in net.doubt for i in range(len(again))):
                        continue  # (between two doubtful views nothing is learnt)
                    score = (-3. * sum(n in net.doubt for n in path[::2]) + max(want[n] for n in again) + .5 * sum(want[n] for n in again)
                             + 1.5 * sum(side.get(n) in (path[2 * i], path[2 * i + 2]) for i, n in enumerate(again))
                             + .3 * sum(k == 0 for k in links) / len(links) - .5 * max(net.turn(*path[i:i + 3]) for i in range(len(path) - 2)) / TURN
                             - .5 * sum(n in want for n in path[::2]) - .5 * min(depth.get(n, 9) for n in again))
                    if best is None or score > best[0]:
                        best = (score, path)
    return best and best[1]
