"""The four judge networks as op graphs (graph.py), built from the local weights (read only):

  u2net(onnx, x)         rembg's U^2-Net (Apache-2.0) from its ONNX file: the cut-out; output d0 (sigmoid) [1, H, W]
  dinov2(dir, x)         DINOv2-small (Apache-2.0): last hidden state [1+T, 384] and the judge's feature [1, 384]
                         (unit-length mean of the patch tokens, swjudge/dino.py)
  depth(dir, x)          Depth Anything V2 Small (Apache-2.0), the transformers layout: relative depth [1, H, W]
  lpips_alex(..., a, b)  LPIPS v0.1 on AlexNet (BSD-2; torchvision's AlexNet, BSD-3): c5's drift step, [1]

Inputs are network inputs (normalised tensors); the picture-to-tensor steps stay in the callers. Position embeddings
are resized (bicubic) when the graph is built for an input size: a constant of the size, like the weights."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .graph import Graph
from . import onnx_read

PATCH = 14


# --- U^2-Net from ONNX ---
def u2net(onnx_path, x, dtype=torch.float64):
    """interpret the ONNX graph at the input's size: shape arithmetic is folded here, tensor ops become graph ops"""
    m = onnx_read.read(onnx_path)
    init = m['init']
    g = Graph('u2net', dtype)
    name = {m['inputs'][0]: g.input('x', x)}  # onnx tensor -> graph tensor
    shape = {m['inputs'][0]: [1] + list(np.shape(x))}
    const = {}
    uses = {}
    for n in m['nodes']:
        for i in n['input']:
            uses[i] = uses.get(i, 0) + 1
    nodes = m['nodes']
    fused = set()
    for k, n in enumerate(nodes):
        op, ins, out = n['op'], n['input'], n['output'][0]
        a = n['attrs']
        if k in fused:
            continue
        if op == 'Constant':
            const[out] = np.asarray(a['value'])
        elif op == 'Shape':
            const[out] = np.array(shape[ins[0]], np.int64)
        elif op == 'Gather':
            const[out] = np.take(const[ins[0]], const[ins[1]], axis=a.get('axis', 0))
        elif op == 'Unsqueeze':
            axes = a.get('axes') if 'axes' in a else list(const[ins[1]])
            v = const[ins[0]]
            for ax in sorted(axes):
                v = np.expand_dims(v, ax)
            const[out] = v
        elif op == 'Cast':
            const[out] = const[ins[0]].astype(np.float32 if a['to'] == 1 else np.int64)
        elif op == 'Slice':
            v = const[ins[0]]
            st, en = const[ins[1]], const[ins[2]]
            axes = const[ins[3]] if len(ins) > 3 and ins[3] else range(len(st))
            sl = [slice(None)] * v.ndim
            for s_, e_, ax in zip(st, en, axes):
                sl[int(ax)] = slice(int(s_), int(min(e_, 2**62)))
            const[out] = v[tuple(sl)]
        elif op == 'Concat' and all(i in const for i in ins):
            const[out] = np.concatenate([np.atleast_1d(const[i]) for i in ins], a['axis'])
        elif op == 'Concat':
            assert a['axis'] == 1
            name[out] = g.concat([name[i] for i in ins])
        elif op == 'Conv':
            assert a.get('group', 1) == 1 and len(set(a['pads'])) == 1 and len(set(a['strides'])) == 1 and len(set(a['dilations'])) == 1
            w = g.weight(f'u2.{ins[1]}', init[ins[1]])
            b = g.weight(f'u2.{ins[2]}', init[ins[2]]) if len(ins) > 2 else None
            act = ''
            nxt = nodes[k + 1] if k + 1 < len(nodes) else None
            if nxt and nxt['op'] in ('Relu', 'Sigmoid') and nxt['input'] == [out] and uses.get(out) == 1:
                act = nxt['op'].lower()
                fused.add(k + 1)
                out = nxt['output'][0]
            name[out] = g.conv2d(name[ins[0]], w, b, a['strides'][0], a['pads'][0], a['dilations'][0], act)
        elif op in ('Relu', 'Sigmoid'):
            name[out] = g.act(name[ins[0]], op.lower())
        elif op == 'MaxPool':
            assert a['kernel_shape'][0] == a['kernel_shape'][1] and not any(a.get('pads', [0]))
            name[out] = g.maxpool(name[ins[0]], a['kernel_shape'][0], a['strides'][0], bool(a.get('ceil_mode', 0)))
        elif op == 'Add':
            name[out] = g.add(name[ins[0]], name[ins[1]])
        elif op == 'Resize':
            assert a['mode'] == 'linear' and a['coordinate_transformation_mode'] in ('pytorch_half_pixel', 'align_corners')
            src = g.shapes[name[ins[0]]]
            if len(ins) > 3 and ins[3]:
                size = [int(s) for s in const[ins[3]][2:]]
            else:
                sc = const[ins[2]]
                size = [int(math.floor(src[1] * sc[2])), int(math.floor(src[2] * sc[3]))]
            name[out] = g.resize(name[ins[0]], size, 'corners' if a['coordinate_transformation_mode'] == 'align_corners' else 'half')
        else:
            raise NotImplementedError(op)
        if out in name:
            shape[out] = [1] + g.shapes[name[out]]
    outs = [name[o] for o in m['outputs']]
    g.output(outs[0])
    return g, outs


# --- DINOv2 (ViT-S/14) ---
def _vit(g, W, pre, x, heads, eps, layers, keep=()):
    """patch embedding, CLS, position embedding (bicubic to the grid), the blocks; -> (last hidden state, {layer: state})"""
    pe = W[pre + 'embeddings.position_embeddings']
    _, H, Wd = np.shape(x)
    gh, gw = H // PATCH, Wd // PATCH
    n = pe.shape[1] - 1
    s = int(round(math.sqrt(n)))
    if gh * gw == n and gh == gw:
        pos = pe[0]
    else:
        p = pe[:, 1:].reshape(1, s, s, -1).permute(0, 3, 1, 2).float()
        p = F.interpolate(p, size=(gh, gw), mode='bicubic', align_corners=False)
        pos = torch.cat([pe[0, :1].float(), p.permute(0, 2, 3, 1).reshape(gh * gw, -1)], 0)
    t = g.input('x', x)
    e = g.conv2d(t, g.weight('patch.w', W[pre + 'embeddings.patch_embeddings.projection.weight']),
                 g.weight('patch.b', W[pre + 'embeddings.patch_embeddings.projection.bias']), PATCH, 0)
    h = g.concat([g.weight('cls', W[pre + 'embeddings.cls_token'][0]), g.to_tokens(e)])
    h = g.add(h, g.weight(f'pos{gh}x{gw}', pos))
    got = {}
    for i in range(layers):
        p = f'{pre}encoder.layer.{i}.'
        w = lambda k: g.weight(f'l{i}.{k}', W[p + k])  # noqa: E731
        y = g.layernorm(h, w('norm1.weight'), w('norm1.bias'), eps)
        q, k_, v = (g.linear(y, w(f'attention.attention.{nm}.weight'), w(f'attention.attention.{nm}.bias')) for nm in ('query', 'key', 'value'))
        a = g.linear(g.attention(q, k_, v, heads), w('attention.output.dense.weight'), w('attention.output.dense.bias'))
        h = g.add(h, g.mul_row(a, w('layer_scale1.lambda1')))
        y = g.layernorm(h, w('norm2.weight'), w('norm2.bias'), eps)
        y = g.linear(g.linear(y, w('mlp.fc1.weight'), w('mlp.fc1.bias'), 'gelu'), w('mlp.fc2.weight'), w('mlp.fc2.bias'))
        h = g.add(h, g.mul_row(y, w('layer_scale2.lambda1')))
        if i + 1 in keep:
            got[i + 1] = h
    return h, got, (gh, gw)


def _load(dir_):
    from safetensors.torch import load_file
    d = Path(dir_)
    return {k: v.float() for k, v in load_file(str(d / 'model.safetensors')).items()}, json.loads((d / 'config.json').read_text())


def dinov2(dir_, x, dtype=torch.float64):
    W, cfg = _load(dir_)
    g = Graph('dinov2', dtype)
    h, _, (gh, gw) = _vit(g, W, '', x, cfg['num_attention_heads'], cfg['layer_norm_eps'], cfg['num_hidden_layers'])
    last = g.layernorm(h, g.weight('ln.w', W['layernorm.weight']), g.weight('ln.b', W['layernorm.bias']), cfg['layer_norm_eps'])
    feat = g.l2norm_rows(g.mean_rows(g.rows(last, 1, 1 + gh * gw)))
    g.output(feat, last)
    return g


# --- Depth Anything V2 Small (transformers' DepthAnythingForDepthEstimation) ---
def depth(dir_, x, dtype=torch.float64):
    W, cfg = _load(dir_)
    bc = cfg['backbone_config']
    eps = bc.get('layer_norm_eps', 1e-6)
    g = Graph('depth', dtype)
    outs = bc['out_indices']
    _, got, (gh, gw) = _vit(g, W, 'backbone.', x, bc['num_attention_heads'], eps, max(outs), keep=outs)
    lnw, lnb = g.weight('ln.w', W['backbone.layernorm.weight']), g.weight('ln.b', W['backbone.layernorm.bias'])
    w = lambda k: g.weight(k, W[k])  # noqa: E731
    feats = []
    for i, (li, f) in enumerate(zip(outs, cfg['reassemble_factors'])):
        t = g.to_chw(g.rows(g.layernorm(got[li], lnw, lnb, eps), 1, 1 + gh * gw), gh, gw)
        p = f'neck.reassemble_stage.layers.{i}.'
        t = g.conv2d(t, w(p + 'projection.weight'), w(p + 'projection.bias'))
        if f > 1:
            t = g.conv_t(t, w(p + 'resize.weight'), w(p + 'resize.bias'), int(f))
        elif f < 1:
            t = g.conv2d(t, w(p + 'resize.weight'), w(p + 'resize.bias'), int(round(1 / f)), 1)
        feats.append(g.conv2d(t, w(f'neck.convs.{i}.weight'), None, 1, 1))

    def rcu(t, p):
        r = g.conv2d(g.act(t, 'relu'), w(p + 'convolution1.weight'), w(p + 'convolution1.bias'), 1, 1, act='relu')
        return g.add(g.conv2d(r, w(p + 'convolution2.weight'), w(p + 'convolution2.bias'), 1, 1), t)

    rev = feats[::-1]
    fused = None
    for idx, hs in enumerate(rev):
        p = f'neck.fusion_stage.layers.{idx}.'
        size = g.shapes[rev[idx + 1]][1:] if idx + 1 < len(rev) else None
        if fused is None:
            t = hs
        else:
            res = hs
            if g.shapes[res] != g.shapes[fused]:
                res = g.resize(res, g.shapes[fused][1:], 'half')
            t = g.add(fused, rcu(res, p + 'residual_layer1.'))
        t = rcu(t, p + 'residual_layer2.')
        t = g.resize(t, size if size is not None else [2 * s for s in g.shapes[t][1:]], 'corners')
        fused = g.conv2d(t, w(p + 'projection.weight'), w(p + 'projection.bias'))
    t = g.conv2d(fused, w('head.conv1.weight'), w('head.conv1.bias'), 1, 1)
    t = g.resize(t, [gh * PATCH, gw * PATCH], 'corners')
    t = g.conv2d(t, w('head.conv2.weight'), w('head.conv2.bias'), 1, 1, act='relu')
    t = g.conv2d(t, w('head.conv3.weight'), w('head.conv3.bias'), act='relu')  # (relative depth: max_depth 1)
    g.output(t)
    return g


# --- LPIPS v0.1, AlexNet ---
ALEX = [(0, 4, 2, True), (3, 1, 2, True), (6, 1, 1, False), (8, 1, 1, False), (10, 1, 1, False)]  # (conv, stride, pad, pool before next)
SHIFT, SCALE = (-.030, -.088, -.188), (.458, .448, .450)


def lpips_alex(alex_pth, lin_pth, a, b, dtype=torch.float64):
    """a, b: pictures [3, H, W] in -1..1 (c5: 640 x 360, bilinear) -> LPIPS distance [1]"""
    net = torch.load(alex_pth, map_location='cpu', weights_only=True)
    lin = torch.load(lin_pth, map_location='cpu', weights_only=True)
    g = Graph('lpips_alex', dtype)
    sa = g.weight('scale.a', 1 / np.array(SCALE, np.float32))
    sb = g.weight('scale.b', -np.array(SHIFT, np.float32) / np.array(SCALE, np.float32))
    feats = []
    for nm, x in (('a', a), ('b', b)):
        t = g.affine_c(g.input(nm, x), sa, sb)
        fs = []
        for k, (ci, st, pd, pool) in enumerate(ALEX):
            t = g.conv2d(t, g.weight(f'alex.{ci}.w', net[f'features.{ci}.weight']), g.weight(f'alex.{ci}.b', net[f'features.{ci}.bias']), st, pd, act='relu')
            fs.append(t)
            if pool:
                t = g.maxpool(t, 3, 2, False)
        feats.append(fs)
    d = None
    for k, (fa, fb) in enumerate(zip(*feats)):
        r = g.mean_all(g.conv2d(g.sqdiff(g.chnorm(fa), g.chnorm(fb)), g.weight(f'lin{k}', lin[f'lin{k}.model.1.weight'])))
        d = r if d is None else g.add(d, r)
    g.output(d)
    return g
