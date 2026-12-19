"""A project is a folder. Everything the pipeline knows about it lives there, so a run can stop at any point and go on.

  project.json   the picture, the description, the settings (fixed at `new`, quality can be changed at `run`)
  events.jsonl   one JSON object per line: {"t", "stage", "msg", "progress" (0..1 or null), "eta_s" (or null)}
  state.json     {"stages": {name: {"state": pending|running|done|failed, "progress", "msg", ...}}, "updated"}
  input/         the user's picture, copied
  work/          everything in between (cut-out, guide shape, camera network, clips, views, the fit)
  out/           gaussians.ply (standard 3DGS layout) and gaussians.splat
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

STAGES = ('text', 'hero', 'cutout', 'shape', 'root', 'plan', 'weave', 'fit', 'export')
PICTURE_FORMATS = ('PNG', 'JPEG', 'WEBP')  # the picture a project starts from: what the UI accepts too (server.magic_type)

# Both presets use the same open models (Wan 2.1 VACE 14B, streamed). Measured on a 6 GB laptop card (RTX 3050):
# fast about 5 min a clip, full about 81 min a clip (20 guided steps are clearly sharper than the 4-step shortcut).
QUALITY = {
    'fast': {'width': 832, 'height': 480, 'steps': 4, 'guidance': 1.0, 'scheduler': 'euler', 'flow_shift': 5.0, 'lora': True,
             'fit_steps': 6000, 'fit_scale': 1, 'fit_count': 150000, 'fit_every': 0, 'clip_minutes': 6.},
    'full': {'width': 1280, 'height': 720, 'steps': 20, 'guidance': 5.0, 'scheduler': 'unipc', 'flow_shift': 5.0, 'lora': False,
             'fit_steps': 24000, 'fit_scale': 2, 'fit_count': 200000, 'fit_every': 0, 'clip_minutes': 81.},
}
DEFAULTS = {'quality': 'fast', 'views': 560, 'ring': '0,30', 'allow_below': False, 'seed': 5200, 'shape': 'inflate',
            'root_elevation': 15., 'describe': 'one object', 'hero_width': 1280, 'hero_height': 720}


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


class Project:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.work, self.out, self.input = self.root / 'work', self.root / 'out', self.root / 'input'

    # ------------------------------------------------------------------ settings
    @property
    def meta(self):
        meta = read_json(self.root / 'project.json')
        if meta is None:
            raise SystemExit(f'{self.root} is not a project (no project.json): make one with `splatweave new`')
        return meta

    @property
    def settings(self):
        """the project's own settings over the defaults, and the quality preset under both"""
        own = self.meta.get('settings', {})
        quality = own.get('quality', DEFAULTS['quality'])
        return {**DEFAULTS, **QUALITY[quality], **own}

    @property
    def size(self):
        s = self.settings
        return s['width'], s['height']

    def create(self, image=None, describe=None, **settings):
        """from a picture (and maybe a few words on what it is), or from the words alone: the picture is then drawn first"""
        from PIL import Image, UnidentifiedImageError
        if image is None and not describe:
            raise SystemExit('give a picture (--image) or say what the object is (--prompt)')
        picture = None
        if image is not None:
            # (only the decoders the UI accepts, so no other file format reaches Pillow; read in full before anything is
            # written, so a broken picture leaves no half-made project behind)
            try:
                with Image.open(image, formats=PICTURE_FORMATS) as im:
                    if im.format not in PICTURE_FORMATS:  # (a JPEG decoder may hand back an MPO: several pictures)
                        raise SystemExit(f'{image}: the picture must be PNG, JPEG or WebP, not {im.format}')
                    picture = im.convert('RGBA')
            except UnidentifiedImageError:
                raise SystemExit(f'{image}: the picture must be PNG, JPEG or WebP') from None
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
                raise SystemExit(f'{image}: the picture could not be read ({e})') from None
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root / 'project.json').exists():
            raise SystemExit(f'{self.root} is a project already')
        for d in (self.input, self.work, self.out):
            d.mkdir(exist_ok=True)
        if picture is not None:
            picture.save(self.input / 'picture.png')  # (decoded and written again: no file is copied as it is)
        own = {k: v for k, v in settings.items() if v is not None}
        if describe:
            own['describe'] = ' '.join(str(describe).split())[:300]
        atomic_json(self.root / 'project.json', {'created': time.time(), 'start': 'picture' if image is not None else 'text', 'picture': 'input/picture.png',
                                                 'source': None if image is None else Path(image).name, 'settings': own})
        atomic_json(self.root / 'state.json', {'stages': {s: {'state': 'pending'} for s in STAGES}, 'updated': time.time()})
        self.event('project', 'project made', 1.)

    @property
    def needs_picture(self):
        """made from text, and the picture is not drawn yet"""
        return not (self.input / 'picture.png').exists()

    def set(self, **settings):
        meta = self.meta
        meta['settings'] = {**meta.get('settings', {}), **{k: v for k, v in settings.items() if v is not None}}
        atomic_json(self.root / 'project.json', meta)

    # ------------------------------------------------------------------ progress
    @property
    def state(self):
        return read_json(self.root / 'state.json', {'stages': {s: {'state': 'pending'} for s in STAGES}})

    def stage(self, name):
        return self.state['stages'].get(name, {'state': 'pending'})

    def mark(self, name, state=None, **more):
        st = self.state
        row = st['stages'].setdefault(name, {'state': 'pending'})
        if state:
            row['state'] = state
            row[{'running': 'started', 'done': 'finished', 'failed': 'failed_at'}.get(state, 'at')] = time.time()
        row.update(more)
        st['updated'] = time.time()
        atomic_json(self.root / 'state.json', st)

    def event(self, stage, msg, progress=None, eta_s=None, **more):
        row = {'t': round(time.time(), 3), 'stage': stage, 'msg': msg,
               'progress': None if progress is None else round(float(min(max(progress, 0.), 1.)), 4),
               'eta_s': None if eta_s is None else round(float(eta_s), 1), **more}
        with open(self.root / 'events.jsonl', 'a') as f:  # (one write per line: lines from two processes do not mix)
            f.write(json.dumps(row) + '\n')
        if stage in STAGES:
            self.mark(stage, progress=row['progress'], eta_s=row['eta_s'], msg=msg)
        print(f"[{stage}] {msg}" + (f" ({row['progress']:.0%})" if row['progress'] is not None else ''), flush=True)


def gpu_command(args, project=None):
    """Run a GPU step in its own process, so nothing of it stays on the card afterwards (6 GB is shared between the
    video model, the text encoder and the fit, one at a time). SPLATWEAVE_GPU_WRAP: a command put in front, such as a
    queue that waits for the card to be free."""
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(root)] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]),
           'PYTHONUNBUFFERED': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    cmd = shlex.split(os.environ.get('SPLATWEAVE_GPU_WRAP', '')) + [sys.executable, '-m', 'splatweave.pipeline.worker'] + [str(a) for a in args]
    log = None if project is None else open(Project(project).work / 'gpu.log', 'ab')
    try:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT if log else None)
    finally:
        if log:
            log.close()
    if r.returncode:
        raise RuntimeError(f'GPU step {args[0]} failed (exit {r.returncode}); see work/gpu.log')
