#!/usr/bin/env python3
"""The c5 run as its weave saw it when each clip started, for replaying the planner (read only on c5).

The method is the cross agent's snapshot replayer (2026-12-07): for a moment of the run, the clips finished before it
(their judge record's time, else done.json's), their '~' marks as they stood then, the judge's record up to it, and
pool/ as empty files with the pictures' times (a view's latest event before the moment a make: a finished clip made
it, or a snap moved it there; not a drop: dropped/VIEW-*.png, its change time). The lattice, cameras and other notes
are the run's latest (they moved a little during the day: an approximation, the same for both planners).

A clip started when its vace-manifest.json was written (the weave log says "in the video model" 2-3 s later).
One snapshot per clip start (named after the clip) and one for now ('now'), each with its own orbit/ and grown/.

usage: snap.py OUT          (the run: $SPLATWEAVE_C5; OUT must not exist and must lie outside the repository)
Nothing is written to the run; no picture, view or Gaussian is copied (pool/ holds empty files)."""
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

RUN = Path(os.environ.get('SPLATWEAVE_C5', '~/data/splatweave-c5'))
NOTES = ('lattice.json', 'fitted.json', 'asked.json', 'weave.json', 'edge.json', 'disagree.json', 'head.json', 'admit.json', 'snaps.json')


def ts(s):
    return datetime.fromisoformat(s).timestamp()


def snapshot(run, at, out):
    O, Q = run / 'orbit', out / 'orbit'
    (Q / 'clips').mkdir(parents=True)
    (Q / 'pool').mkdir()
    (out / 'grown').mkdir()
    for f in NOTES:
        if (O / f).exists():
            shutil.copy2(O / f, Q / f)
    if (run / 'grown' / 'grown.json').exists():
        shutil.copy2(run / 'grown' / 'grown.json', out / 'grown' / 'grown.json')
    held = run / 'inconsistency' / 'refine-held.json'
    if held.exists() and held.stat().st_mtime < at:
        (out / 'inconsistency').mkdir()
        shutil.copy2(held, out / 'inconsistency' / 'refine-held.json')
    events, drop_t = {}, {}  # view -> [(time, 'make' | 'drop', mtime of the picture)]
    for p in (O / 'dropped').glob('*.png'):
        v = p.stem.split('-')[0]
        st = p.stat()
        events.setdefault(v, []).append((st.st_ctime, 'drop', st.st_mtime))
        events[v].append((st.st_mtime, 'make', st.st_mtime))  # (a dropped picture stood from when it was made)
        drop_t.setdefault(v, []).append(st.st_ctime)
    snapped = [e for e in (json.loads((O / 'snaps.json').read_text()) if (O / 'snaps.json').exists() else []) if 'from' in e and 'to' in e and 'at' in e]
    for e in snapped:
        events.setdefault(e['from'], []).append((ts(e['at']), 'drop', None))
        events.setdefault(e['to'], []).append((ts(e['at']) + 1, 'make', None))
    kept = []
    for d in sorted((O / 'clips').iterdir()):
        if not (d / 'clip.json').exists() or not (d / 'done.json').exists() or d.name.startswith('trial'):
            continue
        j = d / 'judge.json'
        fin = ts(json.loads(j.read_text())['at']) if j.exists() and json.loads(j.read_text()).get('at') else (d / 'done.json').stat().st_mtime
        if fin >= at:
            continue
        c = json.loads((d / 'clip.json').read_text())
        for f in c['frames']:
            v = f['view'].lstrip('~')
            if not f['given']:
                events.setdefault(v, []).append((fin, 'make', None))
            later = [t for t in drop_t.get(v, []) if t >= fin - 60]
            if f['view'].startswith('~') and later and min(later) >= at:
                f['view'] = v  # (set aside only after the moment: not yet then; with no drop found it stays as marked)
        (Q / 'clips' / d.name).mkdir()
        (Q / 'clips' / d.name / 'clip.json').write_text(json.dumps(c))
        shutil.copy2(d / 'done.json', Q / 'clips' / d.name / 'done.json')
        os.utime(Q / 'clips' / d.name / 'done.json', (fin, fin))
        kept.append(d.name)
    for e in sorted(snapped, key=lambda e: ts(e['at'])):  # (the clip records name a snapped picture by its new name: before the snap it stood under the old one)
        t = ts(e['at'])
        mv = [x for x in events.get(e['to'], []) if x[1] == 'make' and x[0] < t]
        events[e['to']] = [x for x in events.get(e['to'], []) if not (x[1] == 'make' and x[0] < t)]
        events.setdefault(e['from'], []).extend(mv)
    pool_now = {p.stem: p.stat().st_mtime for p in (O / 'pool').glob('*.png')}
    present = []
    for v in set(events) | set(pool_now):
        ev = sorted(e for e in events.get(v, []) if e[0] < at)
        if ev:
            if ev[-1][1] != 'make':
                continue
        elif not (v in pool_now and pool_now[v] < at):
            continue
        # the picture's own time (edge.json and head.json notes are for a picture by its time): the run's if it is older
        mt = pool_now.get(v) if v in pool_now and pool_now[v] < at else next((e[2] for e in sorted(events.get(v, []), key=lambda e: e[0]) if e[1] == 'drop' and e[0] >= at and e[2]), at - 1)
        (Q / 'pool' / f'{v}.png').touch()
        os.utime(Q / 'pool' / f'{v}.png', (mt, mt))
        present.append(v)
    with open(Q / 'judge.jsonl', 'w') as f:
        for line in ((O / 'judge.jsonl').read_text().splitlines() if (O / 'judge.jsonl').exists() else []):
            if line.strip() and ts(json.loads(line)['at']) < at:
                f.write(line + '\n')
    return {'clips': len(kept), 'pool': len(present)}


def main():
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        raise SystemExit(f'{out} exists: give a new folder')
    if Path(__file__).resolve().parents[2] in out.parents:
        raise SystemExit('the snapshots hold c5 records: keep them outside the repository')
    starts = []
    for d in sorted((RUN / 'orbit' / 'clips').iterdir()):
        m = d / 'vace-manifest.json'
        if m.exists() and not d.name.startswith('trial'):
            starts.append((m.stat().st_mtime + 2., d.name))
    starts.sort()
    starts.append((time.time(), 'now'))
    index = []
    for at, name in starts:
        r = snapshot(RUN, at, out / name)
        index.append({'name': name, 'at': datetime.fromtimestamp(at).isoformat(timespec='seconds'), **r})
        print(json.dumps(index[-1]), flush=True)
    (out / 'index.json').write_text(json.dumps({'run': str(RUN), 'made': time.strftime('%Y-%m-%dT%H:%M:%S'), 'snapshots': index}, indent=1))


if __name__ == '__main__':
    main()
