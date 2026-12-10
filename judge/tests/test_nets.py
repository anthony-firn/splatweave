"""Phase 5 (logic half): the op graphs against their published references (nets/goldens.py writes meta.json), and
web/nn.js on SwiftShader against the goldens (tools/web_test.py writes web-test.json). Both are heavy and run on
their own; this reads what they wrote, and skips when they have not run. The op semantics are checked here directly."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nets.graph import Graph  # noqa: E402
from swjudge import features as FE  # noqa: E402

NETS = FE.work() / 'nets'


def test_graph_records_shapes_and_exports(tmp_path):
    g = Graph('t')
    x = g.input('x', np.ones((2, 5, 5), np.float32))
    y = g.conv2d(x, g.weight('w', np.ones((3, 2, 3, 3))), None, 2, 1, act='relu')
    z = g.maxpool(y, 2, 2, True)
    g.output(z)
    assert g.shapes[y] == [3, 3, 3] and g.shapes[z] == [3, 2, 2]
    d = g.export(tmp_path)
    assert d['ops'][0]['op'] == 'conv2d' and (tmp_path / 'weights.bin').stat().st_size == 3 * 2 * 9 * 4
    assert float(g.vals[y][0, 1, 1]) == 18.0


def test_resize_rules_match_torch():
    g = Graph('t')
    x = g.input('x', np.arange(12, dtype=np.float32).reshape(1, 3, 4))
    half = g.vals[g.resize(x, [6, 8], 'half')][0]
    assert float(half[0, 0]) == 0.0 and abs(float(half[0, 1]) - .25) < 1e-12  # src = max(0, (1 + .5) / 2 - .5) = .25
    corners = g.vals[g.resize(x, [5, 7], 'corners')][0]
    assert float(corners[-1, -1]) == 11.0 and abs(float(corners[0, 1]) - .5) < 1e-12


def _meta():
    return [json.loads(p.read_text()) for p in sorted(NETS.glob('*/meta.json'))] if NETS.exists() else []


@pytest.mark.skipif(not any(m.get('reference') for m in _meta()), reason='goldens not built (nets/goldens.py)')
def test_graphs_match_their_references():
    for m in _meta():
        for what, r in (m.get('reference') or {}).items():
            print(m['model'], what, r)
            if m['model'] == 'u2net':
                assert r['mask_iou'] >= .995 and r['max_abs'] < 1e-3
            elif m['model'] == 'dinov2':
                assert (r.get('feature') or {}).get('cos', 1) >= .99999 and r['tokens']['cos'] >= .99999
            elif m['model'] == 'depth':
                assert r['r'] >= .99999
            elif m['model'] == 'lpips':
                assert r['pass']


@pytest.mark.skipif(not (FE.work() / 'web-test.json').exists(), reason='web test not run (tools/web_test.py)')
def test_webgpu_matches_goldens():
    d = json.loads((FE.work() / 'web-test.json').read_text())
    for r in d['results']:
        print(r['model'], {k: v for k, v in r.items() if k in ('mask_iou', 'feature_cos', 'r', 'lpips', 'golden', 'worst_rel', 'ms')})
        assert r['pass'], r['model']
    assert torch is not None


@pytest.mark.skipif(not (FE.work() / 'web-test-gpu.json').exists(), reason='GPU run not made (tools/web_test.py --backend gpu)')
def test_gpu_matches_goldens_and_swiftshader():
    d = json.loads((FE.work() / 'web-test-gpu.json').read_text())
    if 'nvidia' not in json.dumps(d.get('adapter') or {}).lower():
        pytest.skip(f"the last GPU run ({d['at']}) did not reach the card: {d.get('adapter') or d.get('error')}")
    for r in d['results']:
        print(r['model'], r.get('warm_ms'), r.get('vs_swiftshader'))
        assert r['pass'] and r.get('vs_swiftshader', {}).get('pass', True), r['model']
