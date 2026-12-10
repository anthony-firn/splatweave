"""DINOv2-small (facebook/dinov2-small, Apache-2.0) as a plain reference forward, for the judge's likeness numbers.

Written from the published weights (model.safetensors, 22.1M parameters) with no model library, so the WGSL port
(phase 5) has one short thing to match: SPEC.md, "Likeness features". Matches transformers' Dinov2Model
last_hidden_state (pre-norm ViT-S/14, layer scale, exact GELU, final layer norm; position embeddings resized bicubic,
align_corners False, without antialias).

The crop is c5's (car_judge.Eyes.feature): the object's box with a 6% margin, made square, filled with the backdrop's
median colour where it leaves the picture, resized to 336 px bicubic. 336 / 14 = a 24 x 24 patch grid.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SIZE, PATCH = 336, 14
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CANDIDATES = (os.path.expanduser('~/data/models/dinov2-small'),)  # read only: a local copy, never downloaded here


def model_dir():
    p = os.environ.get('SPLATWEAVE_DINO')
    for c in ([p] if p else []) + list(CANDIDATES):
        if c and (Path(c) / 'model.safetensors').exists():
            return Path(c)
    hub = Path.home() / '.cache/huggingface/hub/models--facebook--dinov2-small/snapshots'
    for s in sorted(hub.glob('*')) if hub.exists() else []:
        if (s / 'model.safetensors').exists():
            return s
    raise FileNotFoundError('no local DINOv2-small (set SPLATWEAVE_DINO); this harness downloads nothing')


# --- the crop (c5's) ---
def box(m, margin=.06):
    """the object's box (x0, y0, x1, y1) with a margin, made square"""
    ys, xs = np.nonzero(m)
    if not len(xs):
        h, w = m.shape
        return 0, 0, w, h
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = (x1 - x0) * (1 + 2 * margin), (y1 - y0) * (1 + 2 * margin)
    w, h = max(w, h), max(h, w)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(cx + w / 2)), int(round(cy + h / 2))


def backdrop(a, m):
    return tuple(int(x) for x in np.median(a[~m], 0)) if (~m).any() else (200, 200, 200)


def cut(im, b, fill, mode='RGB'):
    out = Image.new(mode, (b[2] - b[0], b[3] - b[1]), fill)
    out.paste(im.crop((max(b[0], 0), max(b[1], 0), min(b[2], im.width), min(b[3], im.height))), (max(-b[0], 0), max(-b[1], 0)))
    return out


def crop(im, m):
    """-> the network input (3, 336, 336) float32, and each patch's object share (24, 24)"""
    b = box(m)
    c = cut(im, b, backdrop(np.asarray(im), m)).resize((SIZE, SIZE), Image.BICUBIC)
    x = (np.asarray(c, np.float32) / 255 - MEAN) / STD
    mc = cut(Image.fromarray((m * 255).astype(np.uint8)), b, 0, 'L').resize((SIZE, SIZE), Image.BILINEAR)
    g = SIZE // PATCH
    share = (np.asarray(mc, np.float32) / 255).reshape(g, PATCH, g, PATCH).mean((1, 3))
    return x.transpose(2, 0, 1).astype(np.float32), share


class Dino:
    def __init__(self, path=None, threads=4):
        from safetensors.torch import load_file
        torch.set_num_threads(threads)
        p = Path(path) if path else model_dir()
        cfg = json.loads((p / 'config.json').read_text())
        self.w = {k: v.float() for k, v in load_file(str(p / 'model.safetensors')).items()}
        self.heads, self.eps, self.layers = cfg['num_attention_heads'], cfg['layer_norm_eps'], cfg['num_hidden_layers']
        self.path = p

    def pos(self, gh, gw):
        pe = self.w['embeddings.position_embeddings']
        n = pe.shape[1] - 1
        s = int(round(math.sqrt(n)))
        if gh * gw == n and gh == gw:
            return pe
        p = pe[:, 1:].reshape(1, s, s, -1).permute(0, 3, 1, 2)
        p = F.interpolate(p, size=(gh, gw), mode='bicubic', align_corners=False)
        return torch.cat([pe[:, :1], p.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)], 1)

    @torch.no_grad()
    def tokens(self, x):
        """x (B, 3, H, W), normalised -> last hidden state (B, 1 + patches, 384), after the final layer norm"""
        W = self.w
        x = torch.as_tensor(x).float()
        B = x.shape[0]
        e = F.conv2d(x, W['embeddings.patch_embeddings.projection.weight'], W['embeddings.patch_embeddings.projection.bias'], stride=PATCH)
        gh, gw = e.shape[2:]
        h = torch.cat([W['embeddings.cls_token'].expand(B, -1, -1), e.flatten(2).transpose(1, 2)], 1) + self.pos(gh, gw)
        D = h.shape[-1]
        nh = self.heads
        hd = D // nh
        for i in range(self.layers):
            p = f'encoder.layer.{i}.'
            y = F.layer_norm(h, (D,), W[p + 'norm1.weight'], W[p + 'norm1.bias'], self.eps)
            q, k, v = (F.linear(y, W[f'{p}attention.attention.{n}.weight'], W[f'{p}attention.attention.{n}.bias']).view(B, -1, nh, hd).transpose(1, 2)
                       for n in ('query', 'key', 'value'))
            a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(hd), -1) @ v
            a = F.linear(a.transpose(1, 2).reshape(B, -1, D), W[p + 'attention.output.dense.weight'], W[p + 'attention.output.dense.bias'])
            h = h + W[p + 'layer_scale1.lambda1'] * a
            y = F.layer_norm(h, (D,), W[p + 'norm2.weight'], W[p + 'norm2.bias'], self.eps)
            y = F.linear(F.gelu(F.linear(y, W[p + 'mlp.fc1.weight'], W[p + 'mlp.fc1.bias'])), W[p + 'mlp.fc2.weight'], W[p + 'mlp.fc2.bias'])
            h = h + W[p + 'layer_scale2.lambda1'] * y
        return F.layer_norm(h, (D,), W['layernorm.weight'], W['layernorm.bias'], self.eps)

    def features(self, im, m):
        """-> {'global': unit mean patch feature (384,), as c5's 'same' numbers; 'patches': unit patch features (576, 384)
        float16; 'share': each patch's object share (576,)}"""
        x, share = crop(im, m)
        h = self.tokens(x[None])[0, 1:]
        g = F.normalize(h.mean(0), dim=0).numpy()
        return {'global': g.astype(np.float32), 'patches': F.normalize(h, dim=1).numpy().astype(np.float16), 'share': share.ravel().astype(np.float16)}

