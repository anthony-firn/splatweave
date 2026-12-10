#!/usr/bin/env python3
"""Every op of graph.py once, on small random tensors with awkward sizes (odd, not multiples of 4 or 16, ceil-mode
windows, resizes both ways): a light golden for web/nn.js, exported to WORK/nets/ops. Light: no lock needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from nets.graph import Graph  # noqa: E402
from swjudge import features as FE  # noqa: E402


def build():
    r = np.random.default_rng(5)
    R = lambda *s: r.standard_normal(s).astype(np.float32)  # noqa: E731
    g = Graph('ops')
    x = g.input('x', R(5, 13, 11))
    outs = []
    c1 = g.conv2d(x, g.weight('c1w', R(7, 5, 3, 3) * .3), g.weight('c1b', R(7)), 1, 1, act='relu')
    c2 = g.conv2d(c1, g.weight('c2w', R(6, 7, 3, 3) * .3), None, 2, 1)
    c3 = g.conv2d(c1, g.weight('c3w', R(9, 7, 3, 3) * .3), g.weight('c3b', R(9)), 1, 2, 2, act='sigmoid')
    c4 = g.conv2d(x, g.weight('c4w', R(3, 5, 4, 4) * .3), g.weight('c4b', R(3)), 4, 0)
    outs += [c2, c3, c4]
    outs.append(g.conv_t(c2, g.weight('tw', R(6, 5, 2, 2) * .3), g.weight('tb', R(5)), 2))
    outs.append(g.maxpool(c1, 2, 2, True))
    outs.append(g.maxpool(c1, 3, 2, False))
    outs.append(g.resize(c3, [20, 17], 'half'))
    outs.append(g.resize(c3, [5, 4], 'half'))
    outs.append(g.resize(c3, [26, 22], 'corners'))
    outs.append(g.concat([c1, g.weight('cc', R(2, 13, 11))]))
    outs.append(g.sqdiff(g.add(c1, c1), g.sub(c1, g.act(c1, 'gelu'))))
    outs.append(g.affine_c(c1, g.weight('aa', R(7)), g.weight('ab', R(7))))
    outs.append(g.chnorm(c1))
    outs.append(g.mean_all(c3))
    t = g.to_tokens(c1)  # [143, 7]
    h = g.linear(t, g.weight('l1w', R(48, 7) * .3), g.weight('l1b', R(48)), 'gelu')  # [143, 48]
    h = g.layernorm(h, g.weight('lng', R(48)), g.weight('lnb', R(48)), 1e-6)
    q, k, v = (g.linear(h, g.weight(f'{n}w', R(48, 48) * .2), g.weight(f'{n}b', R(48))) for n in 'qkv')
    a = g.attention(q, k, v, 3)
    a = g.mul_row(a, g.weight('ls', R(48)))
    outs += [a, g.linear(a, g.weight('l2w', R(17, 48) * .2))]
    outs.append(g.to_chw(g.rows(a, 0, 143), 13, 11))
    outs.append(g.l2norm_rows(g.mean_rows(g.rows(a, 3, 40))))
    g.output(*outs)
    return g


if __name__ == '__main__':
    g = build()
    g.export(FE.work() / 'nets' / 'ops')
    import json
    (FE.work() / 'nets' / 'ops' / 'meta.json').write_text(json.dumps({'model': 'ops', 'ops': len(g.ops), 'macs': g.macs()}))
    print(len(g.ops), 'ops,', len(g.outputs), 'outputs')
