"""The object cut from its background (rembg, U-2-Net), for the user's picture and for every view the video model makes."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from .geom import FILL
from .models_stub import get_ensure

BACKDROP = (205, 205, 207)  # the plain light backdrop every view is drawn on
_SESSION = None


def session():
    global _SESSION
    if _SESSION is None:
        import torch
        os.environ['U2NET_HOME'] = str(get_ensure()('u2net').parent)
        os.environ.setdefault('OMP_NUM_THREADS', str(torch.get_num_threads()))  # (rembg's thread count for onnxruntime)
        from rembg import new_session
        _SESSION = new_session('u2net', providers=['CPUExecutionProvider'])  # (the card belongs to the video model)
    return _SESSION


def alpha_of(im):
    """the object's coverage 0..255 as rembg finds it"""
    import torch
    threads = torch.get_num_threads()  # (before onnxruntime is loaded: loading it sets the shared OpenMP pool to every core)
    from rembg import remove
    try:
        return np.asarray(remove(im.convert('RGB'), session=session(), only_mask=True, post_process_mask=True), np.uint8)
    finally:  # (torch's small outline renders on every core of a busy machine ran 20x slower)
        torch.set_num_threads(threads)


def clean(m):
    """the largest piece and the pieces of some size beside it (a handle, a part seen through a gap)"""
    from scipy import ndimage
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    size = ndimage.sum(m, lab, range(1, n + 1))
    big = 1 + int(np.argmax(size))
    near = ndimage.binary_dilation(lab == big, iterations=max(4, int(.02 * max(m.shape))))
    return np.isin(lab, [i + 1 for i in range(n) if i + 1 == big or (size[i] > .01 * size[big - 1] and near[lab == i + 1].any())])


def mask_of(im):
    return clean(alpha_of(im) > 127)


def root_frame(picture, w, h, fill=FILL):
    """The user's picture as the first frame of the network: the object cut out, scaled to fill the frame as every
    planned view does, in the middle, on the plain backdrop. Returns (frame RGB, mask)."""
    im = picture.convert('RGB')
    a = alpha_of(im)
    m = clean(a > 127)
    if m.sum() < 64:
        raise ValueError('no object found in the picture')
    a = np.where(m, a, 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    s = min(w * fill / (x1 - x0), h * fill / (y1 - y0))
    size = (max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s)))
    rgba = Image.fromarray(np.dstack([np.asarray(im)[y0:y1, x0:x1], a[y0:y1, x0:x1]]), 'RGBA').resize(size, Image.LANCZOS)
    frame = Image.new('RGB', (w, h), BACKDROP)
    at = ((w - size[0]) // 2, (h - size[1]) // 2)
    frame.paste(rgba, at, rgba)
    mask = np.zeros((h, w), bool)
    mask[at[1]:at[1] + size[1], at[0]:at[0] + size[0]] = np.asarray(rgba)[..., 3] > 127
    return frame, mask
