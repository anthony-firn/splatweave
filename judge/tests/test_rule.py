"""The decision on synthetic numbers (no c5 data)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swjudge import report as RP  # noqa: E402
from swjudge import rule as RU  # noqa: E402
from swjudge import stats as ST  # noqa: E402

TH = {'narrow': .1, 'outside': .02, 'unlike': .05, 'unlike_parts': None, 'soft': .3, 'drift': .7, **RU.FIXED}


def view(**kw):
    n = {'edge_px': 100, 'picture_no': 1, 'shape_A': 1.0, 'shape_ref_A': 1.0, 'shape_out': .01, 'shape_ref_out': .01,
         'id_def': 0., 'patch_def': 0., 'logged': {'sharp': 1., 'drift': .2}, 'admit_ratio': None}
    n.update(kw)
    return n


def test_a_good_view_is_kept():
    assert RU.judge(view(), TH) == {'set_aside': False, 'why': [], 'weak': ['admit']}


def test_each_stage_can_set_aside():
    assert RU.judge(view(edge_px=10), TH)['why'][0].startswith('edge')
    assert RU.judge(view(shape_A=1.2), TH)['why'][0].startswith('narrow')
    assert RU.judge(view(shape_out=.05), TH)['why'][0].startswith('outside')
    assert RU.judge(view(id_def=.08), TH)['why'][0].startswith('unlike')
    assert RU.judge(view(logged={'sharp': .5, 'drift': .1}), TH)['why'][0].startswith('soft')
    assert RU.judge(view(admit_ratio=1.0), TH)['why'][0].startswith('admit')


def test_relative_to_the_hulls_own_error():
    # a loose hull at a ring's open end: the neighbours read as tall as the view, so the view is not narrow
    assert not RU.judge(view(shape_A=1.25, shape_ref_A=1.2), TH)['set_aside']


def test_missing_inputs_are_weak_never_set_aside():
    r = RU.judge(view(shape_A=None, id_def=None), TH)
    assert not r['set_aside'] and {'narrow', 'unlike'} <= set(r['weak'])


def test_edge_spares_a_nodes_third_picture():
    assert RU.judge(view(edge_px=0, picture_no=2), TH)['set_aside']
    assert not RU.judge(view(edge_px=0, picture_no=3), TH)['set_aside']


def test_auc_and_logistic():
    assert ST.auc([3, 4], [1, 2]) == 1 and ST.auc([1], [1]) == .5
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] + .1 * rng.normal(size=200) > 0).astype(float)
    w = ST.logistic(X, y)
    assert w[1] > 2 and abs(w[2]) < 1


def test_fit_keeps_the_budget():
    # 40 keeps and 6 retires on one signal: in-sample the fit spends at most half of 5% of the keeps (1), never puts a
    # threshold inside the keeps' bulk (median + 3 robust sd), and catches what lies above
    keeps = np.random.default_rng(1).normal(0, .01, 40)
    rows = [{'verdict': 'keep', 'by_hand': False, **view(id_def=x)} for x in keeps]
    rows += [{'verdict': 'retire', 'by_hand': False, **view(id_def=x)} for x in (.02, .06, .08, .1, .12, -.02)]
    th = RP.fit(rows, cand=('unlike',))
    aside = RP.decide(rows, th)
    keep = np.array([r['verdict'] == 'keep' for r in rows])
    assert aside[keep].sum() <= 1 and aside[~keep].sum() >= 4
    assert th['unlike'] >= RP.floor_of(np.array(keeps), np.ones(40, bool)) and not math.isinf(th['unlike'])


def test_online_threshold_starts_at_the_prior_and_follows_the_run():
    from swjudge import online as ON
    prior = {'usual': .0, 'p90': .1}
    assert ON.threshold(prior, [], 10, 2) == .2
    assert ON.threshold(prior, [5.] * 100, float('inf'), 2) == .2
    t = ON.threshold(prior, list(np.linspace(0, 1, 1000)), 10, 2)  # the run's own: median .5, p90 .9 -> 1.3
    assert 1.2 < t < 1.3
