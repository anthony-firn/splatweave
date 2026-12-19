"""The phase-4 report: baselines, leave-one-clip-out calibration of the judge's thresholds, the test, thresholds.json.

Classes: keep, doubt, retire (Claude's verdicts); 'hand': set aside by hand on the owner's side (snaps.json:
v330 and v317 of grow-000, v403 of cross-002). Positives for the catch rate: retire or hand. Stage 1 (c5's edge rule)
and stage 5 (c5's admission rule) are fixed; stages 2-4 are calibrated so that at most 5% of the keeps stage 1 lets
through are set aside.
"""
import itertools
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from . import c5 as C5
from . import online as ON
from . import rule as RU
from . import stats as ST
from .features import work

BUDGET = .05
FIT_SHARE = .5  # in-sample, spend at most this share of the budget: a threshold fitted at the edge of the keeps moves on new data
Z_FLOOR = 3.    # and never below the keeps' median + 3 robust sd (1.4826 MAD): no threshold inside the keeps' bulk
CAND = ('outside', 'unlike', 'soft', 'drift')  # one number a stage (two for stage 4), the ones the fit on all 122 uses
RECORDED = ('narrow', 'unlike_parts')  # measured and reported, off: long keep tails (loose early hulls, early pools)
MAX_ACTIVE = 6
REAR_DEG = 60.
# keeps whose keep verdict is in dispute (evidence outside the judge's labels): counted apart, not as false set-asides
DISPUTED = {
    'grow-042/v295': "its outline is 0.874 of the width of the hull carved from the other kept views (run median 0.952, "
                     "p10 0.923: a width check of the kept views made during the run), the end of the drifting chain v303 -> v316 -> v295",
    'grow-006/v306': "drift 0.66 is the LPIPS path of the clip's last frame; its shape is usual (width check 0.950, "
                     "height 0.918 against medians 0.952, 0.926) and it is the keep most like its neighbours (unlike -0.072): "
                     "drift measures how far the view is down its clip, not an error seen in it",
}


def classes(rows):
    v = np.array([r['verdict'] for r in rows])
    hand = np.array([bool(r['by_hand']) for r in rows])
    return v == 'keep', v == 'doubt', v == 'retire', hand


def values(rows, s):
    return np.array([np.nan if (x := RU.signals(r, raw=True)[s]) is None else float(x) for r in rows])


def fixed_aside(rows, fixed=RU.FIXED):
    out = np.zeros(len(rows), bool)
    for s, t in fixed.items():
        v = values(rows, s)
        out |= ~np.isnan(v) & (v > t)
    return out


# --- calibration ---
def floor_of(vals, keep, z=Z_FLOOR):
    kv = vals[keep & ~np.isnan(vals)]
    return float(np.median(kv) + z * 1.4826 * np.median(np.abs(kv - np.median(kv)))) if len(kv) else math.inf


def options(vals, keep, pos, allowed, z=Z_FLOOR):
    """thresholds for one signal: off, or letting through all but j of the keeps (j = 0..allowed), each placed midway
    between the j-th worst keep and the nearest positive above it (the widest margin that catches the same positives),
    and never below the keeps' robust floor"""
    kv = np.sort(vals[keep & ~np.isnan(vals)])[::-1]
    pv = np.sort(vals[pos & ~np.isnan(vals)])
    fl = floor_of(vals, keep, z)
    out = [None]
    for j in range(min(allowed, len(kv) - 1) + 1):
        lo, hi = kv[j], (kv[j - 1] if j else math.inf)
        above = pv[(pv > lo) & (pv <= hi)]
        if len(above):
            t = max(fl, (lo + above[0]) / 2)
            if t not in out:
                out.append(t)
    return out


def fit(rows, cand=CAND, budget=BUDGET, max_active=MAX_ACTIVE, share=FIT_SHARE, z=Z_FLOOR):
    """thresholds for stages 2-4 that catch the most retires and hand set-asides while setting aside at most
    share x budget of the keeps stage 1 lets through (in-sample); ties: fewer keeps set aside, then more signals on
    (a signal that costs no keep stays on: it may catch what the others miss in a new clip)"""
    keep, doubt, retire, hand = classes(rows)
    base = fixed_aside(rows)
    pos = (retire | hand) & ~base
    k_in = keep & ~base
    allowed = int(math.floor(share * budget * k_in.sum() + 1e-9))
    V = {s: values(rows, s) for s in cand}
    opts = {s: options(V[s], k_in, pos, allowed, z) for s in cand}
    hit = {(s, t): (~np.isnan(V[s]) & (V[s] > t)) for s in cand for t in opts[s] if t is not None}
    best, best_key = {}, None
    for combo in itertools.product(*[opts[s] for s in cand]):
        act = [(s, t) for s, t in zip(cand, combo) if t is not None]
        if len(act) > max_active:
            continue
        aside = np.zeros(len(rows), bool)
        for a in act:
            aside |= hit[a]
        k = int((aside & k_in).sum())
        if k > allowed:
            continue
        key = (int((aside & pos).sum()), -k, len(act))
        if best_key is None or key > best_key:
            best, best_key = dict(act), key
    th = {s: best.get(s) for s in cand}
    th.update(RU.FIXED)
    return th


def decide(rows, th):
    return np.array([RU.judge(r, th)['set_aside'] for r in rows])


def loco(rows, **kw):
    """each clip judged with thresholds fitted on all the other clips"""
    clips = np.array([r['clip'] for r in rows])
    aside = np.zeros(len(rows), bool)
    per = {}
    for c in np.unique(clips):
        th = fit([r for r, cc in zip(rows, clips) if cc != c], **kw)
        te = clips == c
        aside[te] = decide([r for r, cc in zip(rows, clips) if cc == c], th)
        per[c] = th
    return aside, per


# --- the report ---
def line(name, aside, cls, sel=None, base=None):
    keep, doubt, retire, hand = cls
    sel = np.ones(len(aside), bool) if sel is None else sel
    f = lambda m: f'{int((aside & m & sel).sum())}/{int((m & sel).sum())}'  # noqa: E731
    k = (keep & sel).sum()
    tot = f'{int((aside & keep & sel).sum())}/{int(k)} ({100 * (aside & keep & sel).sum() / max(k, 1):.1f}%)'
    if base is not None:
        kin = keep & sel & ~base
        tot += f'; stages 2-5 {int((aside & kin).sum())}/{int(kin.sum())} ({100 * (aside & kin).sum() / max(kin.sum(), 1):.1f}%)'
    return f'| {name} | {tot} | {f(retire)} | {f(hand)} | {f(retire | hand)} | {f(doubt)} |'


HEAD = ['| records | keeps set aside (all stages; stages 2-5 on the keeps stage 1 passes) | retires caught | hand set-asides caught | retire or hand caught | doubts set aside |',
        '| --- | --- | --- | --- | --- | --- |']


def enrich(rows):
    run = C5.Run()
    by_key = {r['key']: r for r in run.records}
    for r in rows:
        r['admit_ratio'] = C5.admit_ratio(run, by_key[r['key']])
        r['picture_no'] = 1 + sum(1 for o in rows if o['slot'] == r['slot'] and o['at'] < r['at'])
    return rows


def main(rows, here=None):
    """here: where to write thresholds.json (None: the work folder only; the repository's copy is frozen)"""
    rows = enrich(rows)
    cls = classes(rows)
    keep, doubt, retire, hand = cls
    pos = retire | hand
    held = np.array([bool(r['held_out_view']) for r in rows])
    rear = np.array([r['hero_round_deg'] >= REAR_DEG for r in rows])
    clips = np.array([r['clip'] for r in rows])
    base = fixed_aside(rows)
    out = []
    P = out.append

    P("## Baseline: the plan's logged numbers (reproduced)\n")
    P('| number | keep vs retire | keep vs doubt or retire |')
    P('| --- | --- | --- |')
    logged = {'same_hero': 1, 'same_given': 1, 'sharp_hero': 1, 'drift': -1}
    for k, sg in logged.items():
        x = np.array([sg * r['logged'][k] for r in rows])
        P(f'| {k} | {ST.auc(x[keep], x[retire]):.3f} | {ST.auc(x[keep], x[~keep]):.3f} |')
    X = np.array([[r['logged'][k] for k in logged] for r in rows])
    s = ST.loco_logistic(X, keep, clips, train_mask=keep | retire)
    base_auc = ST.auc(s[keep], s[retire])
    P(f'| all four, logistic (keep vs retire), leave-one-clip-out | {base_auc:.3f} | {ST.auc(s[keep], s[~keep]):.3f} |')

    P("\n## Each signal alone (AUC; larger is worse; 'all' and 'rear' = views >= 60 deg from the hero)\n")
    P('| signal | stage | keep vs retire | keep vs retire or hand | keep vs doubt or retire | rear: keep vs retire | missing |')
    P('| --- | --- | --- | --- | --- | --- | --- |')
    for sname in ('edge',) + CAND + RECORDED + ('admit',) + tuple(RU.RAW):
        v = values(rows, sname)
        st = RU.SIGNALS.get(sname, RU.RAW.get(sname))[0]
        P(f'| {sname} | {st} | {ST.auc(v[retire], v[keep]):.3f} | {ST.auc(v[pos], v[keep]):.3f} | {ST.auc(v[~keep], v[keep]):.3f} | '
          f'{ST.auc(v[retire & rear], v[keep & rear]):.3f} | {int(np.isnan(v).sum())} |')
    Xl = np.c_[[values(rows, s_) for s_ in CAND + RECORDED]].T
    Xl = np.where(np.isnan(Xl), np.nanmedian(Xl, 0), Xl)
    sl = ST.loco_logistic(Xl, keep, clips, train_mask=keep | retire)
    local_auc = ST.auc(sl[keep], sl[retire])
    P(f'| stages 2-4, logistic (keep vs retire), leave-one-clip-out | | {local_auc:.3f} | {ST.auc(sl[keep], sl[pos]):.3f} | {ST.auc(sl[keep], sl[~keep]):.3f} | '
      f'{ST.auc(sl[keep & rear], sl[retire & rear]):.3f} | |')

    P('\n## The calibrated rule, leave-one-clip-out (each clip judged with thresholds fitted on the other 65)\n')
    out.extend(HEAD)
    aside, per = loco(rows)
    P(line('all 122', aside, cls, base=base))
    P(line('without the 9 held-out views', aside, cls, ~held, base))
    P(line('the 9 held-out views only', aside, cls, held, base))
    P(line('rear (>= 60 deg from the hero)', aside, cls, rear, base))
    th_all = fit(rows)
    P(line('in-sample: thresholds fitted on all 122', decide(rows, th_all), cls, base=base))
    held_fit = fit([r for r, h in zip(rows, held) if not h])
    P(line('fitted without the 9 held-out views, applied to them', decide(rows, held_fit), cls, held, base))
    P(line('stage 1 alone (c5 edge rule)', base, cls))
    P('\nThe same, leave-one-clip-out, under other calibration settings (the settings above: the four signals, '
      f'in-sample share of the budget {FIT_SHARE}, robust floor z {Z_FLOOR:g}; chosen after a first pass with all six '
      'signals, share 1, no floor):\n')
    out.extend(HEAD)
    for c_, sh_, z_ in ((CAND + RECORDED, 1., 0.), (CAND + RECORDED, FIT_SHARE, Z_FLOOR), (CAND, 1., 0.), (CAND, 1., Z_FLOOR), (CAND, FIT_SHARE, 0.)):
        a_, _ = loco(rows, cand=c_, share=sh_, z=z_)
        P(line(f'{len(c_)} signals, share {sh_:g}, floor z {z_:g}', a_, cls, base=base))
    used = {}
    for th in per.values():
        for k_, v_ in th.items():
            if v_ is not None and k_ not in RU.FIXED:
                used[k_] = used.get(k_, 0) + 1
    P(f'\nSignals active across the {len(per)} folds: ' + ', '.join(f'{k} {v}' for k, v in sorted(used.items(), key=lambda x: -x[1])))
    P('\nThresholds fitted on all 122: ' + ', '.join(f'{k} > {v:.4f}' for k, v in th_all.items() if v is not None))
    carry = {k: [0, 0, 0] for k in CAND + ('edge', 'admit')}  # positives caught, caught by it alone, keeps set aside
    for r, a in zip(rows, aside):
        if not a:
            continue
        hits = [k for k in carry if (v := RU.signals(r)[k]) is not None and per[r['clip']].get(k) is not None and v > per[r['clip']][k]]
        if r['verdict'] == 'retire' or r['by_hand']:
            for k in hits:
                carry[k][0] += 1
                carry[k][1] += len(hits) == 1
        elif r['verdict'] == 'keep':
            for k in hits:
                carry[k][2] += 1
    P('\nWhat carries the decision (leave-one-clip-out): ' + '; '.join(f'{k}: {a} retire/hand caught ({b} by it alone), {c} keeps set aside'
                                                                        for k, (a, b, c) in carry.items()))
    P('\nWhich stage catches what (leave-one-clip-out):')
    for r, a in zip(rows, aside):
        if a and (r['verdict'] == 'retire' or r['by_hand']):
            P(f"- {r['clip']} {r['view']} ({'hand' if r['by_hand'] else r['verdict']}): {'; '.join(RU.judge(r, per[r['clip']])['why'])}")

    P('\n## Online thresholds (priors.json): no rule tuned to one object\n')
    P('Each clip judged in time order with the thresholds of that moment: a prior counted as n0 views, then the run\'s '
      'own judged views (median and 90th percentile; threshold = usual + z x (p90 - usual)).\n')
    out.extend(HEAD)
    gen = ON.preset('general')
    online_rows = {}
    for name, p_, ok in (("c5 preset (thresholds.json, fixed; fitted on these labels)", ON.preset('c5'), False),
                         (f"a new object, no history: general priors alone (z {gen['z']:g})", {**gen, 'n0': math.inf}, False),
                         (f"general priors, n0 {gen['n0']}, learning online (z {gen['z']:g})", gen, False),
                         ('  the same, n0 3', {**gen, 'n0': 3}, False), ('  the same, n0 30', {**gen, 'n0': 30}, False),
                         ('  the same, z 1.75', {**gen, 'z': 1.75}, False), ('  the same, z 2.25', {**gen, 'z': 2.25}, False),
                         ('  the same, learning only from the views it kept (the ratchet)', gen, True)):
        a_, per_, j_ = ON.replay(rows, p_, only_kept=ok)
        online_rows[name] = (a_, per_, j_)
        P(line(name, a_, cls, base=base))
    a_on, per_on, j_on = online_rows[f"general priors, n0 {gen['n0']}, learning online (z {gen['z']:g})"]
    P('\nOnline thresholds at the end of the run: ' + ', '.join(f'{k} > {v:.3f}' for k, v in j_on.thresholds().items() if k in ON.LEARNED)
      + '; priors alone: ' + ', '.join(f'{k} > {v:.3f}' for k, v in ON.Judge({**gen, 'n0': math.inf}).thresholds().items() if k in ON.LEARNED))
    P('Keeps the online judge sets aside: ' + '; '.join(f"{r['clip']} {r['view']} ({'; '.join(RU.judge(r, per_on[r['clip']])['why'])})"
                                                         + (' [disputed]' if f"{r['clip']}/{r['view']}" in DISPUTED else '')
                                                         for r, a in zip(rows, a_on) if a and r['verdict'] == 'keep' and not base[rows.index(r)]))
    order = [c for _, c in sorted({(r['at'], r['clip']) for r in rows})]
    t_ = np.array([order.index(r['clip']) for r in rows])
    half = len(order) // 2
    P(f'\nWhy run-wide statistics lag: views get harder as a run moves away from its given pictures (first {half} clips '
      f'against the last {len(order) - half}; median of the keeps, retires per half {int((retire & (t_ < half)).sum())} / {int((retire & (t_ >= half)).sum())}): '
      + ', '.join(f"{s_} {np.nanmedian(values(rows, s_)[keep & (t_ < half)]):.3f} -> {np.nanmedian(values(rows, s_)[keep & (t_ >= half)]):.3f}" for s_ in CAND)
      + '. A usual conditioned on difficulty (as unlike conditions likeness on the angle) would follow it.')
    weak_first = [(c, sum(1 for r in rows if r['clip'] == c), sum(1 for r in rows if r['clip'] == c and RU.signals(r)['outside'] is None and RU.signals(r)['unlike'] is None))
                  for c in order[:4]]
    P('A new object\'s first clips (views, of which stages 2 and 3 are weak): ' + ', '.join(f'{c} {n} ({w})' for c, n, w in weak_first)
      + ': until three kept views carve a hull and eight kept pairs give a likeness line, only the edge, sharpness and drift judge.')

    P('\n## Rear check\n')
    hero_unlike = values(rows, 'unlike_hero')
    hk = np.sort(hero_unlike[keep])[::-1]
    allowed = int(math.floor(BUDGET * keep.sum()))
    aside_h = hero_unlike > (hk[allowed] + hk[allowed - 1]) / 2
    out.extend(HEAD)
    P(line('hero likeness alone, at <= 5% of keeps, all', aside_h, cls))
    P(line('hero likeness alone, rear', aside_h, cls, rear))
    P(line('the local judge, rear', aside, cls, rear, base))
    P('')
    for r, a, ah in zip(rows, aside, aside_h):
        if r['view'] == 'v324' or (r['hero_round_deg'] >= REAR_DEG and r['verdict'] == 'keep'):
            sg = RU.signals(r)
            P(f"- {r['clip']} {r['view']} ({r['verdict']}, {r['hero_round_deg']:.0f} deg from the hero): likeness to the hero {r['same_hero_local']:.3f}, "
              f"to {','.join(r['nb'])} at {r['nb_deg']} deg {r['id_nb']:.3f} (shortfall {sg['unlike'] if sg['unlike'] is None else round(sg['unlike'], 3)}); "
              f"narrow {sg['narrow'] if sg['narrow'] is None else round(sg['narrow'], 3)}, outside {sg['outside'] if sg['outside'] is None else round(sg['outside'], 3)}: "
              f"local judge {'SETS ASIDE' if a else 'keeps'}, hero alone {'sets aside' if ah else 'keeps'}")

    idx = {f"{r['clip']}/{r['view']}": i for i, r in enumerate(rows)}
    rk = keep & rear & ~base
    by_like = [rows[i]['clip'] + ' ' + rows[i]['view'] for i in np.flatnonzero(aside & rk)
               if any(w.startswith('unlike') for w in RU.judge(rows[i], per[rows[i]['clip']])['why'])]
    rear_check = {'v324 of grow-054 kept': not aside[idx['grow-054/v324']],
                  'rear keeps set aside by likeness': by_like,
                  'rear keeps set aside (any stage 2-5)': [rows[i]['clip'] + ' ' + rows[i]['view'] for i in np.flatnonzero(aside & rk)],
                  'rear retires caught': f'{int((aside & retire & rear).sum())}/{int((retire & rear).sum())}',
                  'hero likeness alone, rear retires caught': f'{int((aside_h & retire & rear).sum())}/{int((retire & rear).sum())}'}
    rear_check['passes'] = bool(rear_check['v324 of grow-054 kept'] and not by_like and (aside & retire & rear).sum() >= (aside_h & retire & rear).sum())
    P(f'\nRear check (v324 kept; no rear keep set aside for looking unlike; rear retires caught at least as the hero alone): {rear_check}')

    P('\n## What it still misses (retire or hand that the leave-one-clip-out rule keeps)\n')
    for r, a in zip(rows, aside):
        if (r['verdict'] == 'retire' or r['by_hand']) and not a:
            sg = {k: (None if v is None else round(v, 3)) for k, v in RU.signals(r).items() if k in CAND}
            P(f"- {r['clip']} {r['view']} ({'hand' if r['by_hand'] else r['verdict']}, {r['hero_round_deg']:.0f} deg): {sg}")
    P('\n## Keeps it sets aside (leave-one-clip-out)\n')
    for r, a in zip(rows, aside):
        if r['verdict'] == 'keep' and a:
            dis = DISPUTED.get(f"{r['clip']}/{r['view']}")
            P(f"- {r['clip']} {r['view']}: {'; '.join(RU.judge(r, per[r['clip']])['why'])}" + (f' -- disputed: {dis}' if dis else ''))

    text = '\n'.join(out)
    print(text)
    kin = keep & ~base
    test = {
        'keeps': int(keep.sum()), 'keeps_set_aside_all_stages': int((aside & keep).sum()),
        'keeps_passing_stage1': int(kin.sum()), 'keeps_set_aside_stages_2_5': int((aside & kin).sum()),
        'retires_caught': int((aside & retire).sum()), 'retires': int(retire.sum()),
        'hand_caught': int((aside & hand).sum()), 'hand': int(hand.sum()),
        'doubts_set_aside': int((aside & doubt).sum()), 'doubts': int(doubt.sum()),
        'baseline_auc_keep_vs_retire': round(base_auc, 3), 'stages_2_4_logistic_auc_keep_vs_retire': round(local_auc, 3),
        'unlike_auc_keep_vs_retire': round(ST.auc(values(rows, 'unlike')[retire], values(rows, 'unlike')[keep]), 3),
        'rear_check': rear_check,
        'dino_matches_logged_same_hero_max_abs': round(float(max(abs(r['same_hero_local'] - r['logged']['same_hero']) for r in rows)), 4),
        'keeps_set_aside_stages_2_5_disputed': sorted(f"{r['clip']}/{r['view']}" for r, a, b in zip(rows, aside, base)
                                                       if a and not b and r['verdict'] == 'keep' and f"{r['clip']}/{r['view']}" in DISPUTED),
        'online': {k: {'keeps_set_aside_stages_2_5': int((a_ & keep & ~base).sum()), 'retires_caught': int((a_ & retire).sum()),
                       'hand_caught': int((a_ & hand).sum())} for k, (a_, _, _) in online_rows.items()},
        'per_record_loco': {f"{r['clip']}/{r['view']}": bool(a) for r, a in zip(rows, aside)},
    }
    (Path(here) if here else work()).joinpath('thresholds.json' if here else 'thresholds-fitted.json').write_text(json.dumps({
        'made': datetime.now().isoformat(timespec='seconds'), 'from': "c5's 122 judged views, calibrate.py report",
        'budget': f'at most {BUDGET:.0%} of the keeps stage 1 passes are set aside by stages 2-4',
        'thresholds': {**th_all, **{s_: None for s_ in RECORDED}}, 'test': {k: v for k, v in test.items() if k != 'per_record_loco'}}, indent=1) + '\n')
    (work() / 'report.md').write_text(text + '\n')
    (work() / 'test.json').write_text(json.dumps(test, indent=1))
    return text, test
