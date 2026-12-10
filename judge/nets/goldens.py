#!/usr/bin/env python3
"""Phase 5 goldens: each judge network built as an op graph at a test size, checked against its published reference,
and exported (graph.json, weights.bin, inputs, float64 goldens) to WORK/nets/<model>-<size>/ for web/nn.js. Reads
the local weights only (no downloads) and c5's pictures for realistic inputs (synthetic when c5 is absent). Writes
nothing in the repository.

  nets/goldens.py [--small | --full] [MODEL ...]     MODEL: u2net dinov2 depth lpips (default: all)

  --small (default): SwiftShader sizes (u2net 128, dinov2 and depth 112, lpips 128 x 72)
  --full:            the judge's sizes (u2net 320, dinov2 336, depth 518, lpips 640 x 360), for the GPU later

References: u2net against onnxruntime on the same ONNX file; dinov2 against transformers' Dinov2Model and the
phase-4 harness (swjudge/dino.py); depth against transformers' DepthAnythingForDepthEstimation; lpips against the
LPIPS steps c5 logged for its clips (3 decimals). Heavy: waits for 4 GB and takes the build lock."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from nets import models as NM  # noqa: E402
from swjudge import c5 as C5  # noqa: E402
from swjudge import features as FE  # noqa: E402
from swjudge import machine as M  # noqa: E402

U2NET = Path(os.environ.get('SPLATWEAVE_U2NET', Path.home() / '.u2net/u2net.onnx'))
MODELS = Path(os.environ.get('SPLATWEAVE_MODELS', os.path.expanduser('~/data/models')))
LPIPS_DIR = Path(os.environ.get('SPLATWEAVE_LPIPS', os.path.expanduser('~/data/eval-pkgs')))
SIZES = {'small': {'u2net': (128, 128), 'dinov2': (112, 112), 'depth': (112, 112), 'lpips': (72, 128)},
         'full': {'u2net': (320, 320), 'dinov2': (336, 336), 'depth': (518, 518), 'lpips': (360, 640)}}
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


def out_dir(model, size):
    return FE.work() / 'nets' / f'{model}-{size[1]}x{size[0]}'


def picture():
    """c5's hero picture and its outline (realistic inputs), or a synthetic shape"""
    run = C5.root() / 'orbit'
    if (run / 'given/hero.png').exists():
        return Image.open(run / 'given/hero.png').convert('RGB'), C5.mask(run / 'alpha/hero.png')
    yy, xx = np.mgrid[:360, :640]
    m = ((xx - 320) / 220) ** 2 + ((yy - 200) / 90) ** 2 < 1
    im = np.where(m[..., None], [180, 30, 40], [120, 120, 125]).astype(np.uint8) + np.random.default_rng(0).integers(0, 20, (360, 640, 3)).astype(np.uint8)
    return Image.fromarray(im), m


def transformers_offline():
    """transformers from the base environment, offline (its hub-version check is relaxed for the import only)"""
    import importlib.metadata as md
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    v = md.version
    md.version = lambda n: '0.36.0' if n.replace('_', '-').lower() == 'huggingface-hub' else v(n)
    try:
        import transformers
    finally:
        md.version = v
    transformers.logging.set_verbosity_error()
    return transformers


def stats(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return {'max_abs': float(np.abs(a - b).max()), 'max_ref': float(np.abs(b).max()), 'r': float(np.corrcoef(a, b)[0, 1]) if a.size > 1 else None,
            'cos': float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))}


# --- inputs ---
def u2net_input(size):
    im, _ = picture()
    x = np.asarray(im.resize((size[1], size[0]), Image.LANCZOS), np.float32)
    x = x / max(x.max(), 1e-6)
    return ((x - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def dino_input(size):
    from swjudge import dino as D
    im, m = picture()
    x, _ = D.crop(im, m)
    return torch.nn.functional.interpolate(torch.from_numpy(x)[None], size=size, mode='area')[0].numpy()


def depth_input(size):
    im, _ = picture()
    x = np.asarray(im.resize((size[1], size[0]), Image.BICUBIC), np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def lpips_pair(size):
    """two neighbouring frames of a c5 clip (the step c5 logged between them), else two shifted synthetic pictures"""
    clips = C5.root() / 'orbit/clips'
    for d in sorted(clips.glob('grow-0*'))[:20] if clips.exists() else []:
        j = d / 'judge.json'
        if j.exists() and (d / 'frames/f01.png').exists():
            steps = json.loads(j.read_text()).get('clip_numbers', {}).get('steps') or {}
            if 'f01' in steps:
                ims = [Image.open(d / f'frames/f{i:02d}.png').convert('RGB') for i in (0, 1)]
                return ims, steps['f01'], f'{d.name} f00 -> f01'
    im, _ = picture()
    return [im, im.transform(im.size, Image.AFFINE, (1, 0, 6, 0, 1, 2))], None, 'synthetic'


def lpips_tensor(im, size):
    return (np.asarray(im.resize((size[1], size[0]), Image.BILINEAR), np.float32).transpose(2, 0, 1) / 127.5 - 1).astype(np.float32)


# --- each model: build, check against the reference, export ---
def do_u2net(size):
    """onnxruntime runs the file at its fixed 320 x 320; the graph's shape arithmetic is the same at any size"""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(U2NET), providers=['CPUExecutionProvider'])
    rs = tuple(sess.get_inputs()[0].shape[2:])
    x = u2net_input(rs)
    want = sess.run(None, {sess.get_inputs()[0].name: x[None]})[0][0]
    got = NM.u2net(U2NET, x, torch.float32)[0]
    got = got.vals[got.outputs[0]].numpy()
    ref = {f'onnxruntime {rs[1]}x{rs[0]}': {**stats(got, want), 'mask_iou': iou(got, want)}}
    return NM.u2net(U2NET, u2net_input(size))[0], ref


def iou(a, b):
    a, b = norm01(a) > .5, norm01(b) > .5
    return float((a & b).sum() / max((a | b).sum(), 1))


def norm01(a):
    a = np.asarray(a, np.float64)
    return (a - a.min()) / max(a.max() - a.min(), 1e-12)


def do_dinov2(size):
    tf = transformers_offline()
    d = MODELS / 'dinov2-small'
    hf = tf.Dinov2Model.from_pretrained(str(d), local_files_only=True).eval()
    from swjudge import dino as D
    ref = {}
    for s in sorted({size, (336, 336)}):
        x = dino_input(s)
        with torch.no_grad():
            want = hf(pixel_values=torch.from_numpy(x)[None]).last_hidden_state[0].numpy()
        g = NM.dinov2(d, x, torch.float32)
        feat, last = (g.vals[o].numpy() for o in g.outputs)
        wf = want[1:].mean(0)
        ref[f'transformers {s[1]}x{s[0]}'] = {'feature': stats(feat[0], wf / np.linalg.norm(wf)), 'tokens': stats(last, want)}
        h = D.Dino(d).tokens(x[None])[0].numpy()
        ref[f'swjudge/dino.py {s[1]}x{s[0]}'] = {'tokens': stats(last, h)}
    return NM.dinov2(d, dino_input(size)), ref


def do_depth(size):
    tf = transformers_offline()
    d = MODELS / 'depth-anything-v2-small'
    hf = tf.DepthAnythingForDepthEstimation.from_pretrained(str(d), local_files_only=True).eval()
    x = depth_input(size)
    with torch.no_grad():
        want = hf(pixel_values=torch.from_numpy(x)[None]).predicted_depth[0].numpy()
    g = NM.depth(d, x, torch.float32)
    ref = {f'transformers {size[1]}x{size[0]}': stats(g.vals[g.outputs[0]].numpy()[0], want)}
    return NM.depth(d, x), ref


def do_lpips(size):
    alex = LPIPS_DIR / 'torch-home/hub/checkpoints/alexnet-owt-7be5be79.pth'
    lin = LPIPS_DIR / 'lpips/weights/v0.1/alex.pth'
    ims, logged, what = lpips_pair(size)
    ref = {}
    if logged is not None:
        full = [lpips_tensor(im, (360, 640)) for im in ims]
        g = NM.lpips_alex(alex, lin, *full, torch.float32)
        v = float(g.vals[g.outputs[0]][0])
        ref['c5 logged step'] = {'what': what, 'logged': logged, 'graph_640x360': round(v, 5), 'pass': abs(round(v, 3) - logged) <= .001}
    a, b = (lpips_tensor(im, size) for im in ims)
    return NM.lpips_alex(alex, lin, a, b), ref


DO = {'u2net': do_u2net, 'dinov2': do_dinov2, 'depth': do_depth, 'lpips': do_lpips}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('models', nargs='*', default=list(DO))
    ap.add_argument('--full', action='store_true')
    a = ap.parse_args()
    kind = 'full' if a.full else 'small'
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    with M.heavy(log=lambda m: print(m, flush=True)):
        for name in a.models:
            t0 = time.time()
            size = SIZES[kind][name]
            g, ref = DO[name](size)
            folder = out_dir(name, size)
            g.export(folder)
            meta = {'model': name, 'size': list(size), 'ops': len(g.ops), 'macs': g.macs(), 'weights': len(g.weights),
                    'reference': ref, 'made': time.strftime('%Y-%m-%dT%H:%M:%S'), 'seconds': round(time.time() - t0, 1)}
            (folder / 'meta.json').write_text(json.dumps(meta, indent=1))
            print(json.dumps(meta), flush=True)
            del g


if __name__ == '__main__':
    main()
