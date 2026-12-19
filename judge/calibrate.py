#!/usr/bin/env python3
"""Phase 4: the local judge's calibration on c5's records, on the CPU (SPEC.md). Reads c5 (SPLATWEAVE_C5) only; its
cache and per-view numbers go to SPLATWEAVE_JUDGE_WORK (default judge/ in the user's own folder, swjudge/machine.py
TMP), never into the repository.

  calibrate.py features      DINOv2-small features of every view, then each record's numbers (heavy: run under the
                             build lock with >= 4 GB available)
  calibrate.py report        baselines, leave-one-clip-out calibration, online thresholds, the phase-4 test (the
                             fitted thresholds go to the work folder; thresholds.json is frozen for the forward test)
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from swjudge import c5 as C5  # noqa: E402
from swjudge import features as FE  # noqa: E402


def mem_gb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable'):
            return int(line.split()[1]) / 2**20
    return 0.


def features():
    if mem_gb() < 4:
        sys.exit(f'only {mem_gb():.1f} GB available: wait for 4 GB')
    t0 = time.time()
    run = C5.Run()
    FE.dino_all(run, log=lambda *a: None)
    print(f'dino features: {time.time() - t0:.0f} s', flush=True)
    dirs, mid = FE.directions(run)
    carver = FE.Carver(run, mid)
    print(f'carved: {time.time() - t0:.0f} s', flush=True)
    FE.record_features(run, carver, dirs)
    print(f'records: {time.time() - t0:.0f} s', flush=True)


def report():
    from swjudge import report as RP
    RP.main(json.loads((FE.work() / 'records.json').read_text()))  # (thresholds.json stays frozen: fitted ones go to the work folder)


if __name__ == '__main__':
    {'features': features, 'report': report}[sys.argv[1] if len(sys.argv) > 1 else 'report']()
