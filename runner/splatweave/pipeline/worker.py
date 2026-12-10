"""The GPU steps, each in a process of its own (project.gpu_command):

  python -m splatweave.pipeline.worker text PROJECT          encode the prompt
  python -m splatweave.pipeline.worker hero PROJECT          the first picture, drawn from the text (a project from text)
  python -m splatweave.pipeline.worker shape PROJECT         the guide shape (makers that load a model)
  python -m splatweave.pipeline.worker clip PROJECT NAME     make one clip of the video model
  python -m splatweave.pipeline.worker fit PROJECT [--quick] fit the Gaussians (--quick: go on from the last fit)
"""
from __future__ import annotations

import os
import sys
import time

from .models_stub import get_ensure
from .project import Project, atomic_json, read_json


def generate(project, folder, seed, progress, **more):
    """the video model on one folder's manifest (video.generate), with the project's quality settings"""
    from . import video
    s = project.settings
    model = (lambda i: None) if os.environ.get('SPLATWEAVE_VIDEO') == 'dry' else get_ensure()
    return video.generate(folder, model('wan2.1-vace-14b-q6_k'), model('wan2.1-vace-base'), project.work / 'prompt', s['steps'], s['guidance'],
                          scheduler=s['scheduler'], flow_shift=s['flow_shift'], lora=model('lightx2v-wan2.1-t2v-14b-lora') if s['lora'] else None,
                          seed=seed, progress=progress, **more)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    task, project = argv[0], Project(argv[1])
    s, ensure = project.settings, get_ensure()
    if task == 'text':
        from . import text
        t0 = time.time()
        project.event('text', 'encoding the prompt (UMT5-XXL, streamed from disk)', 0.)
        counts = text.encode(ensure('wan2.1-vace-base'), project.work / 'prompt', s['describe'], still=project.needs_picture)
        project.event('text', f"prompt encoded at {text.TEXT_LENGTH} places ({counts['prompt']} tokens) in {time.time() - t0:.0f} s", 1., 0.)
    elif task == 'hero':  # (a project from text: its first picture is one frame of the video model, from the text alone)
        from PIL import Image
        if os.environ.get('SPLATWEAVE_VIDEO') == 'dry':
            raise SystemExit('a dry run cannot draw a picture: make the project from a picture')
        d = project.work / 'hero'
        w, h = s['hero_width'], s['hero_height']
        if not (d / 'vace-manifest.json').exists():  # (written once: a stopped run goes on from its last step)
            (d / 'in').mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (w, h), (128, 128, 128)).save(d / 'in' / 'control.png')
            Image.new('L', (w, h), 255).save(d / 'in' / 'mask.png')
            atomic_json(d / 'vace-manifest.json', {'width': w, 'height': h, 'references': [],
                                                   'frames': [{'id': 'picture', 'control': 'in/control.png', 'mask': 'in/mask.png'}]})
        project.event('hero', f'drawing the picture from the text ({w}x{h}, {s["steps"]} steps)', 0.)
        rep = generate(project, d, s['seed'], lambda step, steps, sps: project.event('hero', f'step {step} of {steps} ({sps:.0f} s a step)', step / steps,
                                                                                (steps - step) * sps + 30), conditioning=0., positive='still')
        Image.open(d / 'generated' / 'picture.png').convert('RGBA').save(project.input / 'picture.png')
        project.event('hero', f'picture drawn: {rep}')
    elif task == 'clip':
        name = argv[2]
        clip = project.work / 'net' / 'clips' / name
        rec = read_json(clip / 'clip.json')
        now = read_json(project.work / 'weave-now.json', {})
        left = max(0, now.get('target', 1) - now.get('done', 0) - 1)

        def progress(step, steps, sps):
            eta = (steps - step) * sps + 60 + left * now.get('clip_seconds', s['clip_minutes'] * 60)
            done = (now.get('done', 0) + step / steps) / max(now.get('target', 1), 1)
            project.event('weave', f"{now.get('label', name)}: denoising step {step} of {steps} ({sps:.0f} s a step)", done, eta, clip=name)
        rep = generate(project, clip, rec['seed'], progress)
        project.event('weave', f"{now.get('label', name)} drawn in {rep.get('minutes')} min ({rep.get('seconds_per_step', '-')} s a step, at most "
                      f"{rep.get('peak_gpu_gb', '-')} GB on the card)",
                      clip=name)
    elif task == 'shape':
        from . import shape
        shape.build(project)
    elif task == 'fit':
        from . import fit
        fit.fit(project, quick='--quick' in argv)
    else:
        raise SystemExit(f'unknown task {task}')


if __name__ == '__main__':
    main()
