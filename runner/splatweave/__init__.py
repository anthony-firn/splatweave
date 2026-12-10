"""Splatweave: a few words or one picture of any object in, 3D Gaussians out, with open models on your own NVIDIA GPU."""
from __future__ import annotations

import json
import os
from pathlib import Path

__version__ = '0.1.0'


def home() -> Path:
    """Where Splatweave keeps its settings, accepted licences, the CUDA compiler and gsplat's kernels (not projects)."""
    if os.environ.get('SPLATWEAVE_HOME'):
        return Path(os.environ['SPLATWEAVE_HOME']).expanduser()
    return Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local/share') / 'splatweave'


def _kernel_env():
    """gsplat finds the kernels compiled by `splatweave doctor --build-kernels` through these variables; they are set
    here (if not set already) so every way of starting Splatweave finds them before torch or gsplat is imported.
    The architecture list must match the build: with other compiler flags torch would compile everything again."""
    try:
        saved = json.loads((home() / 'kernels.json').read_text())
    except (OSError, ValueError):
        return
    for key in ('CUDA_HOME', 'TORCH_EXTENSIONS_DIR'):
        if isinstance(saved.get(key), str) and Path(saved[key]).is_dir():
            os.environ.setdefault(key, saved[key])
    if isinstance(saved.get('arch'), str):
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', saved['arch'])
    os.environ.setdefault('MAX_JOBS', '2')  # if a rebuild happens anyway, not one compiler per core (1-2 GB each)


_kernel_env()
