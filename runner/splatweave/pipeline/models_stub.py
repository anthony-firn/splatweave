"""Development stand-in for splatweave.models.ensure (SPLATWEAVE_USE_STUB=1): the model ids of MODELS.md mapped to
copies already on this machine, read only. The real `ensure` shows each licence, downloads and verifies checksums."""
from __future__ import annotations

import os
from pathlib import Path

LOCAL = Path(os.environ.get('SPLATWEAVE_STUB_MODELS', Path.home() / 'Dev/apex-native/models'))
FILES = {
    'wan2.1-vace-14b-q6_k': 'wan-vace-14b-gguf/Wan2.1_14B_VACE-Q6_K.gguf',
    'wan2.1-vace-base': 'wan-vace-1.3b',
    # (MODELS.md names lightx2v's own file; this machine has the same LoRA as repackaged by Kijai, same key layout)
    'lightx2v-wan2.1-t2v-14b-lora': 'wan-vace-14b-gguf/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors',
}


def ensure(model_id: str) -> Path:
    if model_id == 'u2net':
        path = Path(os.environ.get('U2NET_HOME', Path.home() / '.u2net')) / 'u2net.onnx'
    elif model_id in FILES:
        path = LOCAL / FILES[model_id]
    else:
        raise KeyError(f'unknown model id {model_id!r}')
    if not path.exists():
        raise FileNotFoundError(f'{model_id}: {path} is missing (stub: no downloads)')
    return path


def get_ensure():
    """splatweave.models.ensure (shows each licence, downloads, verifies); SPLATWEAVE_USE_STUB=1: the copies already on
    this machine (development only)."""
    if os.environ.get('SPLATWEAVE_USE_STUB') == '1':
        return ensure
    from splatweave.models import ensure as real
    return real
