"""The prompt: the user's few words in a neutral studio template, encoded once by UMT5-XXL (Wan's text encoder).

The encoder (11 GB) is not loaded whole: its blocks are read from the downloaded files as they run (Accelerate's
offload hooks pointed at the safetensors themselves, no second copy on disk). The text is encoded at the 512 places
the video model was trained on: the words, then zeros (a prompt encoded at 128 places was cut short, and guidance
then multiplied the near-empty negative prompt: solarised pictures, 2026-12-04).
"""
from __future__ import annotations

import html
import json
from pathlib import Path

TEXT_LENGTH = 512
TEMPLATE = ('A sequence of tack-sharp studio product photographs of {what}, each taken from a tripod with a fast shutter at a '
            'different position around it: from the front, the sides, behind, above and from underneath. It floats, perfectly '
            'still; nothing moves in any photograph. Soft even lighting from all sides. Plain seamless light grey background all '
            'around, no floor, no ground, no shadow. Every frame is in perfect focus with crisp hard edges and fine detail, no '
            'motion blur, photorealistic.')
STILL = ('A tack-sharp studio product photograph of {what}. The whole of it is in the middle of the picture, nothing cut off '
         'at the edges, seen from the front and a little to one side, slightly from above. It floats, perfectly still. Soft '
         'even lighting from all sides. Plain seamless light grey background all around, no floor, no ground, no shadow. In '
         'perfect focus with crisp hard edges and fine detail, photorealistic.')  # (the first picture, for a project from text)
NEGATIVE = 'motion blur, blur'  # (the standard Wan negative prompt hurt in tests: glossy surfaces, tinted glass)


def prompt(describe, template=TEMPLATE):
    what = ' '.join(str(describe or 'one object').split()).rstrip('.') or 'one object'
    return template.format(what=what)


def texts(describe, still=False):
    """what is encoded: the clips' prompt, the negative and (a project from text) the first picture's prompt"""
    return {'prompt': prompt(describe), 'negative': NEGATIVE, **({'still': prompt(describe, STILL)} if still else {})}


def load_streamed(path, device='cuda'):
    import torch
    from accelerate import dispatch_model, init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import UMT5Config, UMT5EncoderModel
    path = Path(path)
    config = UMT5Config.from_pretrained(path, local_files_only=True)
    with init_empty_weights():
        model = UMT5EncoderModel(config).to(dtype=torch.bfloat16)
    model.tie_weights()
    index = path / 'model.safetensors.index.json'
    if index.exists():
        weights = json.loads(index.read_text())['weight_map']
    else:
        file = next(path.glob('*.safetensors'))
        with safe_open(file, framework='pt') as f:
            weights = {k: file.name for k in f.keys()}

    def stored(name):
        if name in weights:
            return name
        if name == 'encoder.embed_tokens.weight' and 'shared.weight' in weights:
            return 'shared.weight'
        raise KeyError(name)
    offload = {}
    for name, _ in model.named_parameters():
        key = stored(name)
        file = path / weights[key]
        if name.startswith(('shared.', 'encoder.final_layer_norm.', 'encoder.embed_tokens.')):
            with safe_open(file, framework='pt') as f:
                set_module_tensor_to_device(model, name, 'cpu', value=f.get_tensor(key).to(torch.bfloat16))
        else:
            offload[name] = {'safetensors_file': str(file.resolve()), 'weight_name': key, 'dtype': 'bfloat16'}
    model.tie_weights()
    mapping = {'encoder.block': 'disk', 'shared': 'cpu', 'encoder.embed_tokens': 'cpu', 'encoder.final_layer_norm': 'cpu'}
    return dispatch_model(model, device_map=mapping, main_device=device, offload_index=offload, force_hooks=True).eval()


def encode(base, out, describe, still=False):
    """embeddings.npz (prompt, negative and maybe still: 1 x 512 x 4096 each) and prompt.json in folder out"""
    import ftfy
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = texts(describe, still)
    tokenizer = AutoTokenizer.from_pretrained(Path(base) / 'tokenizer', local_files_only=True)
    encoder = load_streamed(Path(base) / 'text_encoder', 'cuda' if torch.cuda.is_available() else 'cpu')
    arrays, counts = {}, {}
    with torch.inference_mode():
        for k, text in wanted.items():
            text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
            tok = tokenizer(text, padding='max_length', max_length=TEXT_LENGTH, truncation=True, add_special_tokens=True, return_attention_mask=True, return_tensors='pt')
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            hidden = encoder(tok.input_ids.to(dev), attention_mask=tok.attention_mask.to(dev)).last_hidden_state
            arrays[k] = (hidden * tok.attention_mask.to(hidden.device)[..., None]).float().cpu().numpy()
            counts[k] = int(tok.attention_mask.sum())
    tmp = out / 'embeddings.tmp.npz'
    np.savez(tmp, **arrays)
    tmp.replace(out / 'embeddings.npz')
    (out / 'prompt.json').write_text(json.dumps({**wanted, 'tokens': counts, 'text_length': TEXT_LENGTH}, indent=1))
    return counts
