"""What this machine can run, said plainly; and the one-time build of gsplat's GPU kernels.

    splatweave doctor                    checks GPU, driver, VRAM, RAM, disk, CUDA, torch, gsplat, models
    splatweave doctor --no-gpu-test      the same without starting CUDA (nothing is put on the card)
    splatweave doctor --json             the facts as JSON
    splatweave doctor --build-kernels    compile gsplat's CUDA kernels once (fetches nvcc 12.4 if none is installed)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from . import home

# Measured on this project's reference machine: a laptop with an RTX 3050 6 GB Laptop GPU (driver 580), 15 GB RAM,
# NVMe disk. The video model is Wan 2.1 VACE 14B as a Q6_K GGUF file, streamed block by block from disk.
REFERENCE = {
    'machine': 'RTX 3050 6 GB Laptop GPU, 15 GB RAM, NVMe',
    'times': [
        ('one 17-frame clip, 1280x720, 4-step LoRA', '13 min'),
        ('one 17-frame clip, 1280x720, 20 guided steps', '81 min (243 s a step)'),
        ('Gaussian fit, 78 views of 1280x720', '1.5 min per 1,000 steps'),
    ],
    'vram_peak_gb': 4.2,  # the video model at 1280x720, streamed
}
MIN_DRIVER = (525, 60)
MIN_VRAM_MIB = 5800
# nvcc 12.4 from the conda `nvidia` channel (NVIDIA CUDA Toolkit EULA), as used to build the kernels on the
# reference machine. Only the compiler and its C++ headers; the CUDA runtime comes from the torch install.
NVCC_EULA = 'https://docs.nvidia.com/cuda/eula/index.html'
NVCC_PARTS = [
    ('https://conda.anaconda.org/nvidia/linux-64/cuda-nvcc-12.4.131-0.tar.bz2', 65674958,
     '8342cc8ca1d82923bf46ee42f6f61e53b7b0f16cc5189573259ab9a655b78997'),
    ('https://conda.anaconda.org/nvidia/linux-64/cuda-cccl-12.4.127-0.tar.bz2', 1460617,
     '0818bede93df28b2ab7993b591f73f6e00a680145011a4a4ad8c3fb10f0c9df2'),
]


def _run(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_info():
    out = _run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,compute_cap',
                '--format=csv,noheader,nounits'])
    if not out:
        return None
    gpus = []
    for line in out.strip().splitlines():
        name, driver, total, used, cap = [x.strip() for x in line.split(',')]
        gpus.append({'name': name, 'driver': driver, 'vram_mib': int(total), 'vram_used_mib': int(used),
                     'compute_cap': cap})
    return gpus


def meminfo():
    vals = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            k, v = line.split(':', 1)
            vals[k] = int(v.split()[0]) * 1024
    except OSError:
        return {}
    return {'ram_gb': vals.get('MemTotal', 0) / 2**30, 'ram_free_gb': vals.get('MemAvailable', 0) / 2**30,
            'swap_gb': vals.get('SwapTotal', 0) / 2**30}


def _existing(p: Path) -> Path:
    p = p.expanduser().resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def free_gb(p) -> float:
    return shutil.disk_usage(_existing(Path(p))).free / 2**30


def find_nvcc(major=None):
    """An installed nvcc (CUDA_HOME, /usr/local/cuda, PATH, or ours), with its version: (cuda_home, 'X.Y') or None."""
    cands = [os.environ.get('CUDA_HOME'), str(home() / 'cuda'), '/usr/local/cuda']
    which = shutil.which('nvcc')
    if which:
        cands.append(str(Path(which).resolve().parent.parent))
    for c in cands:
        if not c or not (Path(c) / 'bin/nvcc').is_file():
            continue
        ver = re.search(r'release (\d+)\.(\d+)', _run([str(Path(c) / 'bin/nvcc'), '--version']) or '')
        if ver and (major is None or ver[1] == str(major)):
            return c, f'{ver[1]}.{ver[2]}'
    return None


def kernels_dir() -> Path:
    return Path(os.environ.get('TORCH_EXTENSIONS_DIR') or home() / 'kernels')


def torch_facts(gpu_test: bool):
    """torch, CUDA and gsplat as this Python has them, read from package metadata (nothing heavy is imported).
    With gpu_test, imports torch, starts CUDA and times a small matrix product."""
    import importlib.metadata as md
    import importlib.util

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None
    f = {'torch': version('torch'), 'gsplat': version('gsplat')}
    if not f['torch']:
        return {'torch': None}
    spec = importlib.util.find_spec('torch')
    try:
        text = (Path(spec.origin).parent / 'version.py').read_text()
        f['torch_cuda'] = (re.search(r"^cuda\s*(?::.*)?=\s*'([^']+)'", text, re.M) or [None, None])[1]
    except (OSError, AttributeError, TypeError):
        f['torch_cuda'] = None
    f['kernels_built'] = (kernels_dir() / 'gsplat_cuda' / 'gsplat_cuda.so').exists()
    if gpu_test:
        import torch
        f['cuda_ok'] = torch.cuda.is_available()
        if f['cuda_ok']:
            try:
                d = torch.device('cuda')
                a = torch.randn(2048, 2048, device=d, dtype=torch.float16)
                for _ in range(5):  # warm up: library start-up and kernel choice are not timed
                    b = a @ a
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(20):
                    b = a @ a
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t) / 20
                f['fp16_tflops'] = round(2 * 2048 ** 3 / dt / 1e12, 1)
                free, total = torch.cuda.mem_get_info()
                f['vram_free_mib'] = free // 2**20
                del a, b
                torch.cuda.empty_cache()
            except Exception as e:  # report, do not crash the doctor
                f['cuda_ok'], f['cuda_error'] = False, str(e).splitlines()[0][:200]
    return f


def models_facts():
    try:
        from . import models
        ms = models.manifest()
    except Exception as e:
        return {'error': str(e)}
    default = [m for m in ms.values() if m.get('default')]
    missing = [m for m in default if models.status(m)['state'] != 'here']
    return {'dir': str(models.models_dir()), 'default_gb': sum(models.size(m) for m in default) / 1e9,
            'missing': [m['id'] for m in missing], 'missing_gb': sum(models.size(m) for m in missing) / 1e9,
            'free_gb': free_gb(models.models_dir())}


def gather(gpu_test=True, workspace=None):
    f = {'os': f'{platform.system()} {platform.release()} {platform.machine()}', 'python': platform.python_version(),
         'gpus': gpu_info(), **meminfo(), 'models': models_facts(),
         'workspace_free_gb': free_gb(workspace or Path.cwd()), 'cxx': shutil.which('g++') or shutil.which('c++'),
         **torch_facts(gpu_test), 'reference': REFERENCE}
    major = (f.get('torch_cuda') or '12').split('.')[0]
    nv = find_nvcc(major)
    f['nvcc'] = {'home': nv[0], 'version': nv[1]} if nv else None
    try:
        from .pipeline.project import QUALITY
        f['presets'] = {k: {'clip_minutes': v.get('clip_minutes'), 'size': f'{v.get("width")}x{v.get("height")}',
                            'steps': v.get('steps')} for k, v in QUALITY.items()}
    except Exception:
        f['presets'] = None
    return f


def verdict(f):
    """[(level, sentence)] with level ok / warn / no: what will and will not work, in plain words."""
    out = []
    say = lambda level, text: out.append((level, text))
    gpu = (f.get('gpus') or [None])[0]
    if f['os'].split()[0] != 'Linux':
        say('warn', f'{f["os"]}: only Linux is tested (Windows: use WSL 2, untested).')
    if not gpu:
        say('no', 'No NVIDIA GPU or driver found: generation cannot run here. The UI, model downloads and the '
                  'viewer work.')
    else:
        drv = tuple(int(x) for x in gpu['driver'].split('.')[:2])
        if drv < MIN_DRIVER:
            say('no', f'NVIDIA driver {gpu["driver"]} is older than 525.60, which CUDA 12.4 needs: update the driver.')
        else:
            say('ok', f'{gpu["name"]}, driver {gpu["driver"]}.')
        if gpu['vram_mib'] < MIN_VRAM_MIB:
            say('no', f'{gpu["vram_mib"] / 1024:.1f} GB of GPU memory: the video model needs a 6 GB card '
                      f'(it peaks at about {REFERENCE["vram_peak_gb"]} GB at 1280x720 even when streamed).')
        else:
            say('ok', f'{gpu["vram_mib"] / 1024:.1f} GB of GPU memory: enough for the streamed 14B video model.')
            busy = gpu['vram_used_mib'] / 1024
            if gpu['vram_mib'] - gpu['vram_used_mib'] < REFERENCE['vram_peak_gb'] * 1024 + 300:
                say('warn', f'{busy:.1f} GB of it is in use now; close other GPU programs before a run.')
    ram = f.get('ram_gb', 0)
    if ram and ram < 11.5:
        say('no', f'{ram:.0f} GB RAM: runs were made with 15 GB; below 12 GB the text encoder and the video '
                  'model\'s streaming are untested and likely to fail.')
    elif ram:
        say('ok' if ram >= 14.5 else 'warn', f'{ram:.0f} GB RAM ({f.get("ram_free_gb", 0):.0f} GB free now). '
            'More RAM keeps more of the model file in memory between steps; 15 GB works.')
    if f.get('torch') is None:
        say('warn', 'The GPU stack (torch, gsplat, diffusers) is not installed in this Python: run install.sh '
                    'without --light.')
    else:
        if f.get('cuda_ok') is False:
            say('no', f'torch {f["torch"]} cannot use CUDA: {f.get("cuda_error", "no device")}.')
        elif f.get('cuda_ok'):
            say('ok', f'torch {f["torch"]} with CUDA {f["torch_cuda"]} works ({f.get("fp16_tflops")} TFLOPS fp16 '
                      f'in a small test, {f.get("vram_free_mib", 0) / 1024:.1f} GB free on the card).')
        if not f.get('gsplat'):
            say('no', 'gsplat is not installed: the Gaussian fit cannot run.')
        elif not f.get('kernels_built'):
            say('warn', 'gsplat\'s GPU kernels are not compiled yet: run `splatweave doctor --build-kernels` '
                        '(needs g++; about 10-20 minutes).' + ('' if f.get('cxx') else ' No g++ found.'))
        else:
            say('ok', f'gsplat {f["gsplat"]} with compiled kernels.')
    m = f.get('models') or {}
    if 'error' in m:
        say('no', f'Model manifest: {m["error"]}')
    elif m:
        if m['missing']:
            lvl = 'no' if m['free_gb'] < m['missing_gb'] + 2 else 'warn'
            say(lvl, f'Models: {len(m["missing"])} of the default set not here yet ({m["missing_gb"]:.1f} GB; '
                     f'{m["free_gb"]:.0f} GB free in {m["dir"]}). `splatweave models get --default`.')
        else:
            say('ok', f'Models: the default set is here ({m["default_gb"]:.1f} GB in {m["dir"]}).')
    if f.get('workspace_free_gb', 99) < 3:
        say('warn', f'{f["workspace_free_gb"]:.1f} GB free for projects; a project with all its views takes '
                    'about 1-2 GB.')
    return out


def report(f, brief=False):
    marks = {'ok': '  ok  ', 'warn': ' warn ', 'no': '  NO  '}
    lines = [f'Splatweave doctor: {f["os"]}, Python {f["python"]}']
    lines += [f'[{marks[lvl]}] {text}' for lvl, text in verdict(f)]
    if not brief:
        lines.append(f'Reference times, measured on {REFERENCE["machine"]}:')
        lines += [f'  {what}: {t}' for what, t in REFERENCE['times']]
        if f.get('presets'):
            lines.append('Quality presets of this version (minutes per clip, estimated on the same machine):')
            lines += [f'  {k}: {v["size"]}, {v["steps"]} steps, about {v["clip_minutes"]:g} min a clip'
                      for k, v in f['presets'].items() if v.get('clip_minutes')]
        lines.append('Other cards are not measured yet; the fp16 figure above is a rough guide to how they compare.')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------------------------------- kernels
def _cuda_runtime_dir():
    try:
        import nvidia.cuda_runtime as rt  # the CUDA runtime that came with torch
        return Path(list(rt.__path__)[0])
    except (ImportError, IndexError):
        return None


def build_kernels(accept_eula=False, jobs=None) -> int:
    """Compile gsplat's CUDA kernels once into <home>/kernels; remember where in <home>/kernels.json."""
    try:
        import torch
    except ImportError:
        print('The GPU stack is not installed in this Python (install.sh without --light).', file=sys.stderr)
        return 1
    major = (torch.version.cuda or '12').split('.')[0]
    found = find_nvcc(major)
    if found:
        cuda_home = Path(found[0])
        print(f'Using nvcc {found[1]} in {cuda_home}')
    else:
        from .download import fetch
        cuda_home = home() / 'cuda'
        print('gsplat\'s kernels need NVIDIA\'s CUDA compiler (nvcc). None matching CUDA '
              f'{major} is installed, so nvcc 12.4 will be fetched from the conda `nvidia` channel '
              f'(about 67 MB) into {cuda_home}.\nIt is under the NVIDIA CUDA Toolkit EULA: {NVCC_EULA}')
        if not accept_eula:
            if not sys.stdin.isatty():
                print('Not accepted: run again with --accept-nvidia-eula after reading it.', file=sys.stderr)
                return 1
            if input('Type yes to accept the NVIDIA CUDA Toolkit EULA: ').strip().lower() != 'yes':
                return 1
        cuda_home.mkdir(parents=True, exist_ok=True)
        for url, size, sha in NVCC_PARTS:
            archive = fetch(url, cuda_home / 'archives' / url.rsplit('/', 1)[1], size, sha)
            with tarfile.open(archive) as tar:
                tar.extractall(cuda_home, filter='data')  # (no absolute paths, no links out of the folder)
            archive.unlink()
        rt = _cuda_runtime_dir()
        if rt is None:
            print('The CUDA runtime package (nvidia-cuda-runtime-cu12) is missing from this environment.',
                  file=sys.stderr)
            return 1
        (cuda_home / 'include').mkdir(exist_ok=True)
        for child in (rt / 'include').iterdir():
            target = cuda_home / 'include' / child.name
            if not target.exists():
                target.symlink_to(child)
        lib = cuda_home / 'lib64'
        lib.mkdir(exist_ok=True)
        for child in (rt / 'lib').glob('libcudart*'):
            if not (lib / child.name).exists():
                (lib / child.name).symlink_to(child)
        if not (lib / 'libcudart.so').exists():
            (lib / 'libcudart.so').symlink_to(lib / 'libcudart.so.12')
    gpus = gpu_info() or []
    arch = os.environ.get('TORCH_CUDA_ARCH_LIST') or ';'.join(sorted({g['compute_cap'] for g in gpus})) or '8.6'
    out = home() / 'kernels'
    env = {**os.environ, 'CUDA_HOME': str(cuda_home), 'TORCH_EXTENSIONS_DIR': str(out), 'TORCH_CUDA_ARCH_LIST': arch,
           'MAX_JOBS': str(jobs or os.environ.get('MAX_JOBS') or 2),  # each compiler process can take 1-2 GB of RAM
           'PATH': f'{cuda_home / "bin"}{os.pathsep}{os.environ.get("PATH", "")}'}
    print(f'Compiling gsplat\'s kernels for compute capability {arch} with {env["MAX_JOBS"]} job(s); '
          '18 minutes with one job on the reference laptop, under load ...')
    t = time.time()
    r = subprocess.run([sys.executable, '-c', 'from gsplat.cuda._backend import _C; assert _C is not None'], env=env)
    if r.returncode:
        print('The build failed (see above). Most often: no g++, or a g++ newer than 13 (CUDA 12.4 supports up to 13).',
              file=sys.stderr)
        return 1
    (home() / 'kernels.json').write_text(json.dumps({'CUDA_HOME': str(cuda_home), 'TORCH_EXTENSIONS_DIR': str(out),
                                                     'arch': arch, 'built': time.strftime('%Y-%m-%d')}, indent=1))
    print(f'Done in {(time.time() - t) / 60:.1f} min.')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='splatweave doctor', description='What this machine can run.')
    ap.add_argument('--no-gpu-test', action='store_true', help='do not start CUDA')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--brief', action='store_true', help='the verdict only, without starting CUDA')
    ap.add_argument('--build-kernels', action='store_true')
    ap.add_argument('--accept-nvidia-eula', action='store_true')
    a = ap.parse_args(argv)
    if a.build_kernels:
        return build_kernels(a.accept_nvidia_eula)
    f = gather(gpu_test=not (a.no_gpu_test or a.brief))
    if a.json:
        print(json.dumps({**f, 'verdict': verdict(f)}, indent=1, default=str))
    else:
        print(report(f, a.brief))
    return 1 if any(lvl == 'no' for lvl, _ in verdict(f)) else 0


if __name__ == '__main__':
    sys.exit(main())
