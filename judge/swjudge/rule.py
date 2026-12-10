"""The local judge's decision (SPEC.md, "Decision"): numbers in, verdict out. Each stage can only set a view aside,
never promote one. Pure and small, so the Rust port is a transcription.

A signal is a number read from a view's measurements, oriented so that larger is worse. A view is set aside when any
active signal exceeds its threshold. A signal whose inputs are missing (no kept view near enough, no hull) is weak and
never sets aside.
"""
import json
import math
from pathlib import Path

EDGE_PX = 24  # stage 1, c5's edge check (full-size pixels), not calibrated here


def _get(n, *path):
    for p in path:
        n = n.get(p) if isinstance(n, dict) else None
    return n


def _diff(n, a, b, f=lambda x: x):
    return None if n.get(a) is None or n.get(b) is None else f(n[a]) - f(n[b])


# name: (stage, reader); every reader returns None when its inputs are missing (the signal is then weak)
SIGNALS = {
    # 1. geometry (c5's, fixed): the object nearer than 24 px to a picture edge, unless it is the node's third picture
    'edge': (1, lambda n: None if n.get('edge_px') is None or n.get('picture_no', 1) >= 3 else EDGE_PX - n['edge_px']),
    # 2. shape against the kept views' hull, beyond the hull's own error at the nearest kept views (left out in turn)
    'narrow': (2, lambda n: _diff(n, 'shape_A', 'shape_ref_A', math.log)),   # taller for its width
    'outside': (2, lambda n: n.get('shape_out')),                            # object where the kept views see none (a loose
                                                                             # hull only lowers it, so no self-reference)
    # 3. likeness to the nearest kept views, below what kept views show each other at the same angles
    'unlike': (3, lambda n: n.get('id_def')),                                # DINOv2 mean patch feature
    'unlike_parts': (3, lambda n: n.get('patch_def')),                       # patch by patch
    # 4. sharpness and drift (c5's logged numbers; LPIPS in the browser after phase 5)
    'soft': (4, lambda n: None if _get(n, 'logged', 'sharp') is None else 1 - _get(n, 'logged', 'sharp')),  # fine detail / the given views'
    'drift': (4, lambda n: _get(n, 'logged', 'drift')),                     # LPIPS steps from the nearest given frame
    # 5. admission once a fit exists (c5's, fixed): b / B of the worst plainly-other region
    'admit': (5, lambda n: n.get('admit_ratio')),
}
# the same numbers raw (no self-reference), for comparison only
RAW = {
    'narrow_raw': (2, lambda n: None if n.get('shape_A') is None else math.log(n['shape_A'])),
    'outside_rel': (2, lambda n: _diff(n, 'shape_out', 'shape_ref_out')),
    'unlike_raw': (3, lambda n: None if n.get('id_nb') is None else 1 - n['id_nb']),
    'unlike_hero': (3, lambda n: None if n.get('same_hero_local') is None else 1 - n['same_hero_local']),
}
FIXED = {'edge': 0.0, 'admit': 1.0 - 1e-9}  # c5's own rules, not calibrated here: margin < 24 px; b >= B (with a >= 1.8)


def signals(n, raw=False):
    return {k: f(n) for k, (_, f) in (SIGNALS | RAW if raw else SIGNALS).items()}


def judge(n, th):
    """n: a view's numbers; th: {signal: threshold or None (off)} -> {'set_aside', 'why', 'weak'}"""
    s = signals(n)
    why, weak = [], []
    for k, t in th.items():
        if t is None or k not in s:
            continue
        v = s[k]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            weak.append(k)
            continue
        if v > t:
            why.append(f'{k} {v:.3f} > {t:.3f} (stage {SIGNALS[k][0]})')
    return {'set_aside': bool(why), 'why': why, 'weak': weak}


def load(path):
    d = json.loads(Path(path).read_text())
    return {k: v for k, v in d['thresholds'].items()}
