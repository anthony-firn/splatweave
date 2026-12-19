"""Development only, never installed (the package leaves pipeline/tests out): splatweave.models.ensure replaced, in
this process only, by copies of the models already on the machine, read as they are. The real `ensure` shows each
licence, downloads and verifies checksums; the pipeline always uses it.

  python -m splatweave.pipeline.tests.models_stub MODELS TASK PROJECT [...]   one worker step (worker.py) on the copies

MODELS is the folder holding the files below."""
from __future__ import annotations

import os
import sys
from pathlib import Path

FILES = {
    'wan2.1-vace-14b-q6_k': 'wan-vace-14b-gguf/Wan2.1_14B_VACE-Q6_K.gguf',
    'wan2.1-vace-base': 'wan-vace-1.3b',
    # (MODELS.md names lightx2v's own file; the same LoRA as repackaged by Kijai has the same key layout)
    'lightx2v-wan2.1-t2v-14b-lora': 'wan-vace-14b-gguf/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors',
}


def stub(local):
    local = Path(local)

    def ensure(model_id: str, **_) -> Path:
        if model_id == 'u2net':
            path = Path(os.environ.get('U2NET_HOME', Path.home() / '.u2net')) / 'u2net.onnx'
        elif model_id in FILES:
            path = local / FILES[model_id]
        else:
            raise KeyError(f'unknown model id {model_id!r}')
        if not path.exists():
            raise FileNotFoundError(f'{model_id}: {path} is missing (stub: no downloads)')
        return path
    return ensure


def install(local):
    from splatweave import models
    models.ensure = stub(local)


if __name__ == '__main__':
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    install(sys.argv[1])
    from splatweave.pipeline import worker
    worker.main(sys.argv[2:])
