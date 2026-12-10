#!/usr/bin/env python3
"""The forward test: c5's views judged after the thresholds were frozen (grow-058 on), scored with the frozen
thresholds.json (the c5 preset) and with the general online preset (priors.json, warmed on the run's earlier views),
and compared with c5's verdicts. Reads c5 (SPLATWEAVE_C5) only; writes WORK/forward-records.json, forward.md and
forward.json (SPLATWEAVE_JUDGE_WORK), nothing in the repository.

  forward.py                  every view judged after the calibration's last (grow-056)
  forward.py --from CLIP      from that clip's verdicts on (a clip the calibration saw is marked as such)

The numbers are heavy (DINOv2 on new views, the hull over every view): the script waits for 4 GB of available memory
and takes the build lock (SPLATWEAVE_BUILD_LOCK) for them, then releases it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from swjudge import c5 as C5  # noqa: E402
from swjudge import features as FE  # noqa: E402
from swjudge import machine as M  # noqa: E402
from swjudge import online as ON  # noqa: E402
from swjudge import report as RP  # noqa: E402
from swjudge import rule as RU  # noqa: E402


def heavy(run, new):
    """the new records' numbers, under the build lock with enough memory"""
    t0 = time.time()
    with M.heavy(log=lambda m: print(m, flush=True)):
        FE.dino_all(run, log=lambda *a: None)
        dirs, mid = FE.directions(run)
        carver = FE.Carver(run, mid, log=lambda *a: None)
        rows = FE.record_features(run, carver, dirs, log=lambda *a: None, records=new, name='forward-records.json')
    print(f'numbers for {len(rows)} views: {time.time() - t0:.0f} s', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--from', dest='frm', help='first clip (default: everything judged after grow-056)')
    a = ap.parse_args()
    run = C5.Run()
    if a.frm:
        at = {r['clip']: r['at'] for r in run.records}
        if a.frm not in at:
            sys.exit(f'{a.frm}: no verdicts yet')
        new = [r for r in run.records if r['at'] >= at[a.frm]]
    else:
        new = run.after()
    if not new:
        sys.exit(f'no views judged after {C5.CALIBRATED_UNTIL:%Y-%m-%d %H:%M} yet')
    fwd = heavy(run, new)
    keys = {r['key'] for r in fwd}
    hist = [r for r in json.loads((FE.work() / 'records.json').read_text()) if r['key'] not in keys]
    rows = RP.enrich(hist + fwd)
    is_new = np.array([r['key'] in keys for r in rows])
    seen = np.array([r['key'] in keys and C5._t(r['at']) <= C5.CALIBRATED_UNTIL for r in rows])
    cls = RP.classes(rows)
    base = RP.fixed_aside(rows)
    frozen = ON.preset('c5')
    a_fz, per_fz, _ = ON.replay(rows, frozen)
    gen = ON.preset('general')
    a_on, per_on, _ = ON.replay(rows, gen)

    out = []
    P = out.append
    clips = sorted({r['clip'] for r, n in zip(rows, is_new) if n}, key=lambda c: min(r['at'] for r in rows if r['clip'] == c))
    P(f'## Forward test: {int(is_new.sum())} views from {len(clips)} clips ({clips[0]} .. {clips[-1]})'
      + (f'; {int(seen.sum())} of them were in the calibration' if seen.any() else ', none seen by the calibration') + '\n')
    P(RP.HEAD[0])
    P(RP.HEAD[1])
    P(RP.line('frozen thresholds.json (c5 preset)', a_fz, cls, is_new, base))
    P(RP.line(f"general online preset (priors.json, n0 {gen['n0']}, z {gen['z']:g}, warmed on the run's earlier views)", a_on, cls, is_new, base))
    P('\n| clip | view | c5 verdict | frozen | online | outside | unlike | soft | drift | weak |')
    P('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    per_view = []
    for i in np.flatnonzero(is_new):
        r = rows[i]
        jf, jo = RU.judge(r, per_fz[r['clip']]), RU.judge(r, per_on[r['clip']])
        sg = RU.signals(r)
        f = lambda v: '-' if v is None else f'{v:.3f}'  # noqa: E731
        verdict = r['verdict'] + (' (set aside by hand)' if r['by_hand'] else '') + (' [calibration]' if seen[i] else '')
        P(f"| {r['clip']} | {r['view']} | {verdict} | {'SET ASIDE ' + '; '.join(jf['why']) if jf['set_aside'] else 'keep'} | "
          f"{'SET ASIDE ' + '; '.join(jo['why']) if jo['set_aside'] else 'keep'} | {f(sg['outside'])} | {f(sg['unlike'])} | {f(sg['soft'])} | "
          f"{f(sg['drift'])} | {', '.join(jf['weak'])} |")
        per_view.append({'clip': r['clip'], 'view': r['view'], 'c5': r['verdict'], 'by_hand': r['by_hand'], 'in_calibration': bool(seen[i]),
                         'frozen': jf, 'online': jo, 'signals': {k: sg[k] for k in ON.LEARNED}})
    keep, doubt, retire, hand = cls
    m = is_new & ~base
    summary = {name: {'keeps_set_aside_stages_2_5': int((a_ & keep & m).sum()), 'keeps': int((keep & m).sum()),
                      'retires_caught': int((a_ & retire & is_new).sum()), 'retires': int((retire & is_new).sum()),
                      'hand_caught': int((a_ & hand & is_new).sum()), 'hand': int((hand & is_new).sum()),
                      'doubts_set_aside': int((a_ & doubt & is_new).sum()), 'doubts': int((doubt & is_new).sum())}
               for name, a_ in (('frozen', a_fz), ('online', a_on))}
    text = '\n'.join(out)
    print(text)
    (FE.work() / 'forward.md').write_text(text + '\n')
    (FE.work() / 'forward.json').write_text(json.dumps({'clips': clips, 'summary': summary, 'views': per_view}, indent=1, default=str))
    print(f"\nwritten: {FE.work() / 'forward.md'}, forward.json")


if __name__ == '__main__':
    main()
