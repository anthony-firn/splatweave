"""splatweave: a few words or one picture of any object -> 3D Gaussians, on your own NVIDIA GPU (6 GB or more).

  splatweave doctor                     what this machine can run
  splatweave models [list|show|get ...] the open models: licences, downloads, checks
  splatweave ui                         the local web page (127.0.0.1 only)

  splatweave new PROJECT --prompt "what the object is and what it looks like" [--quality fast|full]
  splatweave new PROJECT --image PIC [--prompt "what it is"] [--quality fast|full]
  splatweave run PROJECT [--clips N] [--quality fast|full]
  splatweave status PROJECT
  splatweave export PROJECT

A project is a folder. `run` goes on where it stopped; progress is in PROJECT/events.jsonl and PROJECT/state.json,
results in PROJECT/out/ (gaussians.ply in the standard 3DGS layout, gaussians.splat for web viewers).
"""
from __future__ import annotations

import argparse
import sys


TOOLS = {'doctor': ('doctor', 'what this machine can run'), 'models': ('models', 'the open models: licences, downloads, checks'),
         'ui': ('server', 'the local web page')}  # (each parses its own arguments)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in TOOLS:
        import importlib
        return importlib.import_module(f'splatweave.{TOOLS[argv[0]][0]}').main(argv[1:]) or 0
    ap = argparse.ArgumentParser(prog='splatweave', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    for name, (_, what) in TOOLS.items():
        sub.add_parser(name, help=what, add_help=False)
    p = sub.add_parser('new', help='make a project from words or a picture')
    p.add_argument('project')
    p.add_argument('--prompt', '--describe', dest='prompt', help='the object and what it looks like, e.g. "a blue ceramic mug with a chipped rim"; '
                   'alone, the picture is drawn from it first')
    p.add_argument('--image', help='a picture of one object (any background)')
    p.add_argument('--shape', help='guide shape: inflate (default), none, or a shape model')
    p.add_argument('--seed', type=int, help='another seed draws another picture and other views')
    p.add_argument('--quality', choices=['fast', 'full'])
    p.add_argument('--views', type=int, help='views planned over the sphere (default 560)')
    p = sub.add_parser('run', help='make (or go on making) the Gaussians')
    p.add_argument('project')
    p.add_argument('--clips', type=int, help='stop weaving once the project has this many clips (kept for later runs)')
    p.add_argument('--quality', choices=['fast', 'full'])
    p.add_argument('--until', choices=['text', 'hero', 'cutout', 'shape', 'root', 'plan', 'weave', 'fit'], help='stop after this stage')
    for name in ('status', 'export'):
        sub.add_parser(name, help={'status': 'how far a project is', 'export': 'write out/gaussians.splat again from out/gaussians.ply'}[name]).add_argument('project')
    a = ap.parse_args(argv)
    from . import pipeline
    from .pipeline.project import Project
    if a.command == 'new':
        if not (a.image or a.prompt):
            ap.error('new: give --prompt "..." or --image PIC (or both)')
        Project(a.project).create(a.image, a.prompt, quality=a.quality, views=a.views, shape=a.shape, seed=a.seed)
        print(pipeline.status(a.project))
    elif a.command == 'run':
        try:
            pipeline.run(a.project, clips=a.clips, quality=a.quality, until=a.until)
        except KeyboardInterrupt:
            print('stopped; `splatweave run` goes on from here', file=sys.stderr)
            return 130
        print(pipeline.status(a.project))
    elif a.command == 'status':
        print(pipeline.status(a.project))
    elif a.command == 'export':
        print(pipeline.stage_export(Project(a.project)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
