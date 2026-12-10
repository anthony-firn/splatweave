"""A small op graph: the four judge networks written once as a list of ops that the WGSL runtime (web/nn.js) runs op
for op, and that this file runs with torch (float64 for goldens, float32 to check against the published reference).

Tensors are batch-free and row-major: images [C, H, W], token rows [T, C]. Every op is listed in OPS with its exact
meaning; web/nn.js implements the same list and nothing else. The graph is built eagerly: each call runs the op at
once and records it with its output shape, so a graph is always a traced, shape-checked program.

Export: graph.json (ops, tensor shapes, weight offsets) and weights.bin (float32, little-endian)."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OPS = {
    'conv2d': 'y[o,i,j] = b[o] + sum_{c,u,v} w[o,c,u,v] x[c, i*sy - py + u*d, j*sx - px + v*d] (zero outside), then act',
    'conv_t': 'transposed conv, kernel = stride = k, no padding: y[o, i*k+u, j*k+v] = b[o] + sum_c x[c,i,j] w[c,o,u,v]',
    'maxpool': 'k x k, stride s, no padding, ceil_mode as PyTorch (a last window starting past the input is dropped)',
    'resize': "bilinear to (H, W); align 'corners': src = dst (in-1)/(out-1); 'half': src = max(0, (dst+.5) in/out - .5)",
    'concat': 'along the first axis (channels of [C,H,W], rows of [T,C]): contiguous appends',
    'add': 'a + b, same size', 'sub': 'a - b', 'sqdiff': '(a - b)^2',
    'act': "relu | sigmoid | gelu (exact: x/2 (1 + erf(x / sqrt 2)))",
    'linear': 'y[t,n] = b[n] + sum_k x[t,k] w[n,k], then act',
    'layernorm': 'per row: (x - mean) / sqrt(var + eps) * g + b (biased variance)',
    'attention': 'q, k, v [T, C], h heads of C/h: softmax(q k^T / sqrt(C/h)) v, heads side by side',
    'mul_row': 'x[t,c] * g[c]', 'affine_c': 'x[c,i,j] * a[c] + b[c]',
    'to_tokens': '[C,H,W] -> [H*W, C]', 'to_chw': '[H*W, C] -> [C,H,W]', 'rows': 'rows start..end of [T,C]',
    'mean_rows': '[T,C] -> [1,C]', 'l2norm_rows': 'each row / max(|row|, 1e-12)',
    'chnorm': 'x[c,i,j] / (sqrt(sum_c x[c,i,j]^2) + 1e-10)', 'mean_all': 'mean of every element -> [1]',
}


class Graph:
    def __init__(self, name, dtype=torch.float64):
        self.name, self.dtype = name, dtype
        self.ops, self.shapes, self.vals = [], {}, {}
        self.weights, self.inputs, self.outputs = {}, {}, []
        self._n = 0

    # --- tensors ---
    def _new(self, v):
        name = f't{self._n}'
        self._n += 1
        self.vals[name], self.shapes[name] = v, list(v.shape)
        return name

    def v(self, name):
        return self.vals[name] if name in self.vals else self.weights[name]

    def input(self, name, x):
        x = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
        self.vals[name] = torch.as_tensor(np.asarray(x), dtype=self.dtype)
        self.shapes[name] = list(self.vals[name].shape)
        self.inputs[name] = self.shapes[name]
        return name

    def weight(self, name, w):
        if isinstance(w, torch.Tensor):
            w = w.detach().float().cpu().numpy()
        w = torch.as_tensor(np.asarray(w, dtype=np.float32)).to(self.dtype)  # (weights are stored as float32)
        if name in self.weights:
            assert torch.equal(self.weights[name], w), name
        self.weights[name] = w
        return name

    def output(self, *names):
        self.outputs += list(names)

    def _op(self, op, out, **kw):
        y = self._new(out)
        self.ops.append({'op': op, 'y': y, **kw})
        return y

    # --- ops ---
    def conv2d(self, x, w, b=None, stride=1, pad=0, dil=1, act=''):
        sy, sx = (stride, stride) if isinstance(stride, int) else stride
        py, px = (pad, pad) if isinstance(pad, int) else pad
        y = F.conv2d(self.v(x)[None], self.v(w), None if b is None else self.v(b), (sy, sx), (py, px), dil)[0]
        return self._op('conv2d', self._act(y, act), x=x, w=w, b=b, stride=[sy, sx], pad=[py, px], dil=dil, act=act)

    def conv_t(self, x, w, b, k):
        y = F.conv_transpose2d(self.v(x)[None], self.v(w), self.v(b), stride=k)[0]
        assert self.v(w).shape[2] == self.v(w).shape[3] == k
        return self._op('conv_t', y, x=x, w=w, b=b, k=k)

    def maxpool(self, x, k, s, ceil=True):
        return self._op('maxpool', F.max_pool2d(self.v(x)[None], k, s, 0, ceil_mode=ceil)[0], x=x, k=k, s=s, ceil=ceil)

    def resize(self, x, size, align):
        y = F.interpolate(self.v(x)[None], size=tuple(size), mode='bilinear', align_corners=(align == 'corners'))[0]
        return self._op('resize', y, x=x, size=list(size), align=align)

    def concat(self, xs):
        return self._op('concat', torch.cat([self.v(x) for x in xs], 0), xs=list(xs))

    def add(self, a, b):
        assert self.v(a).shape == self.v(b).shape, (self.v(a).shape, self.v(b).shape)
        return self._op('add', self.v(a) + self.v(b), a=a, b=b)

    def sub(self, a, b):
        return self._op('sub', self.v(a) - self.v(b), a=a, b=b)

    def sqdiff(self, a, b):
        return self._op('sqdiff', (self.v(a) - self.v(b)) ** 2, a=a, b=b)

    @staticmethod
    def _act(y, act):
        return {'': lambda t: t, 'relu': F.relu, 'sigmoid': torch.sigmoid, 'gelu': lambda t: F.gelu(t)}[act](y)

    def act(self, x, act):
        return self._op('act', self._act(self.v(x), act), x=x, act=act)

    def linear(self, x, w, b=None, act=''):
        y = F.linear(self.v(x), self.v(w), None if b is None else self.v(b))
        return self._op('linear', self._act(y, act), x=x, w=w, b=b, act=act)

    def layernorm(self, x, g, b, eps):
        y = F.layer_norm(self.v(x), (self.v(x).shape[-1],), self.v(g), self.v(b), eps)
        return self._op('layernorm', y, x=x, g=g, b=b, eps=eps)

    def attention(self, q, k, v, heads):
        Q, K, V = (self.v(t) for t in (q, k, v))
        T, C = Q.shape
        d = C // heads
        sp = lambda t: t.reshape(T, heads, d).transpose(0, 1)  # noqa: E731
        p = torch.softmax(sp(Q) @ sp(K).transpose(1, 2) / math.sqrt(d), -1)
        return self._op('attention', (p @ sp(V)).transpose(0, 1).reshape(T, C), q=q, k=k, v=v, heads=heads)

    def mul_row(self, x, g):
        return self._op('mul_row', self.v(x) * self.v(g), x=x, g=g)

    def affine_c(self, x, a, b):
        return self._op('affine_c', self.v(x) * self.v(a)[:, None, None] + self.v(b)[:, None, None], x=x, a=a, b=b)

    def to_tokens(self, x):
        C, H, W = self.v(x).shape
        return self._op('to_tokens', self.v(x).reshape(C, H * W).T.contiguous(), x=x)

    def to_chw(self, x, h, w):
        T, C = self.v(x).shape
        assert T == h * w
        return self._op('to_chw', self.v(x).T.reshape(C, h, w).contiguous(), x=x, h=h, w=w)

    def rows(self, x, start, end):
        return self._op('rows', self.v(x)[start:end].contiguous(), x=x, start=start, end=end)

    def mean_rows(self, x):
        return self._op('mean_rows', self.v(x).mean(0, keepdim=True), x=x)

    def l2norm_rows(self, x):
        return self._op('l2norm_rows', F.normalize(self.v(x), dim=1, eps=1e-12), x=x)

    def chnorm(self, x):
        t = self.v(x)
        return self._op('chnorm', t / (torch.sqrt((t ** 2).sum(0, keepdim=True)) + 1e-10), x=x)

    def mean_all(self, x):
        return self._op('mean_all', self.v(x).mean().reshape(1), x=x)

    # --- export ---
    def export(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        used = set()
        for o in self.ops:
            for k, n in o.items():
                if k in ('y', 'op'):
                    continue
                for t in (n if isinstance(n, list) else [n]):
                    if isinstance(t, str) and t in self.weights:
                        used.add(t)
        offs, parts, at = {}, [], 0
        for n in sorted(used):
            a = self.weights[n].to(torch.float32).numpy().ravel()
            offs[n] = {'offset': at, 'shape': list(self.weights[n].shape)}
            parts.append(a)
            at += a.size
        np.concatenate(parts).astype('<f4').tofile(folder / 'weights.bin')
        g = {'name': self.name, 'inputs': self.inputs, 'outputs': self.outputs, 'weights': offs,
             'shapes': {k: v for k, v in self.shapes.items() if k not in self.inputs}, 'ops': self.ops}
        (folder / 'graph.json').write_text(json.dumps(g))
        for n in self.inputs:
            self.vals[n].to(torch.float32).numpy().astype('<f4').tofile(folder / f'input-{n}.bin')
        for n in self.outputs:
            self.vals[n].to(torch.float64).numpy().astype('<f8').tofile(folder / f'golden-{n}.bin')
        return g

    def macs(self):
        """multiply-accumulates of the conv, linear and attention ops (for timing projections)"""
        t = 0
        for o in self.ops:
            y = self.shapes[o['y']]
            if o['op'] == 'conv2d':
                w = self.weights[o['w']].shape
                t += int(np.prod(y)) * w[1] * w[2] * w[3]
            elif o['op'] == 'conv_t':
                t += int(np.prod(self.shapes.get(o['x'], self.inputs.get(o['x'])))) * self.weights[o['w']].shape[1] * o['k'] ** 2
            elif o['op'] == 'linear':
                t += int(np.prod(y)) * self.weights[o['w']].shape[1]
            elif o['op'] == 'attention':
                T, C = y
                t += 2 * T * T * C
        return t
