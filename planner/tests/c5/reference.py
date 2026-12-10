#!/usr/bin/env python3
"""car_weave's own choices on a snapshot (snap.py), as the reference for the Rust planner's replay test.

Run with c5's settings in the environment (the weave's own environment) and a copy of car_weave.py first on the path:
    reference.py WEAVE_DIR SNAPSHOT [LABEL]   -> one JSON line
WEAVE_DIR holds the car_weave.py to try (its md5 is recorded); its helpers come from $SPLATWEAVE_C5_TOOLS (default
c5's tools folder). It only reads the snapshot (car_refine writes its refine.json beside the snapshot's marks).
With a LABEL (another car_weave, e.g. 'orig' from before the ring-retry fix and the yield planner, or other settings
in the environment) only the next clip is asked for, as 'next_LABEL'. Without: the next clip with the yield planner
off and on, and the planner's intermediate state (to find where a difference starts)."""
import hashlib
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path[:0] = [sys.argv[1], os.environ.get('SPLATWEAVE_C5_TOOLS', os.path.expanduser('~/data/c5-tools'))]
import car_weave as CW  # noqa: E402

run = Path(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else None
md5 = hashlib.md5(open(CW.__file__, 'rb').read()).hexdigest()[:8]
fr = lambda c: c and [c[0], [[n, bool(g)] for n, g in c[1]]]  # noqa: E731
log = io.StringIO()
out = {'snapshot': run.name, 'weave_md5': md5}
with redirect_stdout(log):
    net = CW.Net(run)
    if label:
        out['next_' + label] = fr(CW.next_clip(net))
    else:
        CW.YIELD = False
        out['next'] = fr(CW.next_clip(net))
        CW.YIELD = True
        out['next_yield'] = fr(CW.next_clip(net))
        CW.YIELD = False
        depth, redone, walked, _ = net.history()
        made = {n for n in net.names if net.made(n)}
        want, side = CW.wanted(net, depth, redone, made)
        ref = __import__('car_refine').next_clip(net, depth, redone, walked, made) if CW.REFINE else None
        ring = CW.ring_clip(net, depth, made)
        out.update({
            'made': sorted(made), 'doubt': sorted(net.doubt), 'fit': sorted(net.fit), 'ok': sorted(net.ok),
            'P': {n: [float(x) for x in net.P[n]] for n in net.names + ['hero']},
            'X_hero': [float(x) for x in net.X['hero']],
            'nb': net.nb, 'depth': depth, 'redone': redone, 'walked': sorted([a, b, k] for (a, b), k in walked.items()),
            'maker': {n: [float(x) for x in t] for n, t in net.maker.items()}, 'done': [n for n, _ in net.done],
            'twice': sorted([[list(f) for f in k] for k in net.twice]),
            'want': want, 'repair': CW.repair(net, depth, walked, made, want, side), 'refine': fr(ref),
            'ring': ring and [[n, bool(g)] for n, g in ring],
            'arm': (lambda a: a and [[n, bool(g)] for n, g in a])(CW.arm_clip(net, depth, made, ring)) if CW.ARMS else None,
        })
        CW.YIELD = True
        tries, _, _ = CW.tried(net, made)
        out['parked'] = sorted(tries) if CW.judged(net) else []
        out['arm_yield'] = (lambda a: a and [[n, bool(g)] for n, g in a])(CW.arm_clip(net, depth, made, CW.ring_clip(net, depth, made))) if CW.ARMS else None
        CW.YIELD = False
out['said'] = [x for x in log.getvalue().splitlines() if x.strip()][-4:]
print(json.dumps(out))
