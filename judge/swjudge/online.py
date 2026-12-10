"""Thresholds learned online from the run's own judged views (SPEC.md, "Online thresholds"; priors.json).

Nothing here is about one object. For each calibrated signal the run keeps two numbers over the views it has judged so
far: the usual value (median) and the 90th percentile. Each starts from a prior counted as n0 views, the way
the weave's guide check starts its usual cover (car_weave.guide_usual):

    usual = (n0 * usual0 + n * median(seen)) / (n0 + n)
    p90   = (n0 * p900   + n * p90(seen))    / (n0 + n)
    threshold = usual + z * (p90 - usual)

A view is judged with the thresholds of the moment; after its clip, its views join the counts, set aside or not (rank
statistics shrug off a minority of bad views; learning only from kept views would ratchet the judge tighter). A weak
signal (missing value) never joins. A preset may instead fix the thresholds (c5's)."""
import json
import math
from pathlib import Path

import numpy as np

from . import rule as RU

PRIORS = Path(__file__).resolve().parents[1] / 'priors.json'
LEARNED = ('outside', 'unlike', 'soft', 'drift')


def load(path=PRIORS):
    return json.loads(Path(path).read_text())


def preset(name, path=PRIORS):
    d = load(path)
    p = dict(d['presets'][name])
    p.setdefault('z', d['z'])
    return p


def threshold(prior, seen, n0, z):
    """prior: {'usual', 'p90'}; seen: this run's values so far (n0 = inf: the prior alone)"""
    n = len(seen)
    if math.isinf(n0) or n == 0:
        u, q = prior['usual'], prior['p90']
    else:
        x = np.asarray(seen, float)
        u = (n0 * prior['usual'] + n * float(np.median(x))) / (n0 + n)
        q = (n0 * prior['p90'] + n * float(np.percentile(x, 90))) / (n0 + n)
    return u + z * max(q - u, 0.)


class Judge:
    """the local judge with online thresholds: thresholds() now, then learn() from the views it judged"""

    def __init__(self, p):
        self.p = p
        self.seen = {s: [] for s in LEARNED}

    def thresholds(self):
        if 'fixed' in self.p:
            th = dict(self.p['fixed'])
        else:
            th = {s: threshold(self.p['signals'][s], self.seen[s], float(self.p['n0']), float(self.p['z'])) for s in LEARNED}
        th.update(RU.FIXED)
        return th

    def learn(self, views, aside=None, only_kept=False):
        for k, n in enumerate(views):
            if only_kept and aside is not None and aside[k]:  # (for comparison only: the ratchet)
                continue
            for s, v in RU.signals(n).items():
                if s in self.seen and v is not None and not (isinstance(v, float) and math.isnan(v)):
                    self.seen[s].append(float(v))


def replay(rows, p, only_kept=False):
    """judge rows clip by clip in time order with online thresholds -> (set aside per row, thresholds per clip)"""
    order = sorted({(r['at'], r['clip']) for r in rows})
    by_clip = {}
    for i, r in enumerate(rows):
        by_clip.setdefault(r['clip'], []).append(i)
    j = Judge(p)
    aside = np.zeros(len(rows), bool)
    per = {}
    for _, c in order:
        th = j.thresholds()
        idx = by_clip[c]
        for i in idx:
            aside[i] = RU.judge(rows[i], th)['set_aside']
        per[c] = th
        j.learn([rows[i] for i in idx], aside[idx], only_kept)
    return aside, per, j
