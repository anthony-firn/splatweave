#!/usr/bin/env python3
"""Derived states for the replay test: a snapshot (snap.py) with a picture for every lattice node above the horizon.

Nothing is left to grow there, so car_weave's later choosers (the cross-linking walk among made views and the last
resort) decide the next clip; c5's own run never reached that state. The pictures are empty files stamped just after the
snapshot's newest picture. Only the snapshot copies are touched (never c5's run).
    fill.py SNAPS OUT [EVERY]   -> OUT/<name>/ for every EVERY-th snapshot and 'now', and OUT/index.json"""
import json
import math
import os
import shutil
import sys
from pathlib import Path

snaps, out = Path(sys.argv[1]), Path(sys.argv[2])
every = int(sys.argv[3]) if len(sys.argv) > 3 else 10
here = Path(__file__).resolve().parents[3]
if out.resolve().is_relative_to(here):
    sys.exit(f'{out} is inside the repository: the snapshots hold c5 records')
horizon = math.sin(math.radians(-10))
index = json.loads((snaps / 'index.json').read_text())
chosen = [s for i, s in enumerate(index['snapshots']) if i % every == every - 1 or s['name'] == 'now']
out.mkdir(parents=True, exist_ok=True)
made = []
for s in chosen:
    src, dst = snaps / s['name'], out / s['name']
    if dst.exists():
        dst.rename(dst.with_name(dst.name + '.old'))  # (no deletes: an earlier copy is moved aside)
    shutil.copytree(src, dst, copy_function=shutil.copy2, ignore=shutil.ignore_patterns('ref*.json', 'ref*.err'))
    pool = dst / 'orbit' / 'pool'
    t = max(p.stat().st_mtime_ns for p in pool.glob('*.png')) + 1_000_000
    lattice = json.loads((dst / 'orbit' / 'lattice.json').read_text())
    added = 0
    for n, v in lattice['views'].items():
        if v['dir'][1] >= horizon and not (pool / f'{n}.png').exists():
            (pool / f'{n}.png').touch()
            os.utime(pool / f'{n}.png', ns=(t, t))
            added += 1
    made.append({**s, 'name': s['name'], 'filled': added})
    print(s['name'], 'filled', added)
(out / 'index.json').write_text(json.dumps({'from': str(snaps), 'snapshots': made}, indent=1))
