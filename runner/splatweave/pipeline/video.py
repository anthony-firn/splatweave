"""Wan 2.1 VACE 14B on a 6 GB card: the transformer is streamed from its file block by block.

Only what must stay is resident on the GPU (embedders, output head); every transformer block's weights are read from
disk (or the page cache) just before the block runs and dropped right after, with the next blocks read ahead on a
thread. A denoising step therefore reads the whole file once (14.5 GB for Q6_K) instead of needing it to fit anywhere.
Quantised GGUF weights are expanded on the GPU per block; a LoRA is merged into each block as it is loaded. Each VACE
block runs just before the main block that takes its hint, so only one hint exists at a time.

The latents and sampler state are saved after every step (resume.pt in the clip's folder): a stopped clip goes on
from its last finished step.

Text embeddings must be padded to the 512 places the model was trained on (the words, then zeros). Shorter text
leaves the two guidance passes with different numbers of empty places and guidance multiplies that difference:
solarised pictures (found 2026-12-04).
"""
from __future__ import annotations

import json
import os
import re
import struct
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KEEP_FP32 = ('time_embedder', 'scale_shift_table', 'norm1', 'norm2', 'norm3')
BLOCK = re.compile(r'^(vace_blocks|blocks)\.(\d+)\.')
Entry = namedtuple('Entry', 'name file offset nbytes kind shape')
ST_DTYPES = {'F32': 'float32', 'F16': 'float16', 'BF16': 'bfloat16', 'F64': 'float64'}


def safetensors_entries(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
    return {k: Entry(k, str(path), 8 + n + v['data_offsets'][0], v['data_offsets'][1] - v['data_offsets'][0], v['dtype'], tuple(v['shape']))
            for k, v in header.items() if k != '__metadata__'}


def gguf_entries(path):
    import gguf
    reader = gguf.GGUFReader(str(path))
    return {t.name: Entry(t.name, str(path), int(t.data_offset), int(t.n_bytes), f'gguf:{int(t.tensor_type)}', tuple(int(v) for v in reversed(t.shape.tolist())))
            for t in reader.tensors}


def to_diffusers_names(entries):
    """ComfyUI / original Wan key names -> Diffusers names (the converter only renames keys)"""
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
    renamed = convert_wan_transformer_to_diffusers({k: k for k in entries})
    return {new: entries[old]._replace(name=new) for new, old in renamed.items()}


def open_weights(path):
    path = Path(path)
    if path.is_dir():
        entries = {}
        for file in sorted(path.glob('*.safetensors')):
            entries.update(safetensors_entries(file))
        return entries
    return to_diffusers_names(gguf_entries(path) if path.suffix == '.gguf' else safetensors_entries(path))


def infer_config(entries):
    """the Diffusers config from tensor shapes alone (any Wan VACE size)"""
    dim = entries['patch_embedding.weight'].shape[0]
    layers = 1 + max(int(m.group(2)) for m in map(BLOCK.match, entries) if m and m.group(1) == 'blocks')
    vace = 1 + max(int(m.group(2)) for m in map(BLOCK.match, entries) if m and m.group(1) == 'vace_blocks')
    return {'patch_size': [1, 2, 2], 'num_attention_heads': dim // 128, 'attention_head_dim': 128,
            'in_channels': entries['patch_embedding.weight'].shape[1], 'out_channels': entries['proj_out.weight'].shape[0] // 4,
            'text_dim': entries['condition_embedder.text_embedder.linear_1.weight'].shape[1],
            'freq_dim': entries['condition_embedder.time_embedder.linear_1.weight'].shape[1],
            'ffn_dim': entries['blocks.0.ffn.net.0.proj.weight'].shape[0], 'num_layers': layers,
            'vace_layers': list(range(0, layers, layers // vace)), 'vace_in_channels': entries['vace_patch_embedding.weight'].shape[1]}


def read_raw(entry, fds, pool=None):
    """the tensor's bytes as stored (the read releases the GIL); with a pool, into a reused page-locked buffer"""
    import torch
    spare = pool.get(entry.nbytes) if pool is not None else None
    raw = spare.pop() if spare else torch.empty(entry.nbytes, dtype=torch.uint8, pin_memory=pool is not None)
    view, done = memoryview(raw.numpy()), 0
    fd = fds.get(entry.file)
    if fd is None:
        fd = fds[entry.file] = os.open(entry.file, os.O_RDONLY)
    while done < entry.nbytes:
        got = os.preadv(fd, [view[done:]], entry.offset + done)
        if got <= 0:
            raise IOError(f'short read in {entry.file}')
        done += got
    return raw


def decode(entry, raw, dtype=None):
    import torch
    if entry.kind in ST_DTYPES:
        value = raw.view(getattr(torch, ST_DTYPES[entry.kind]))
    else:
        import gguf
        from diffusers.quantizers.gguf.utils import GGML_QUANT_SIZES, dequantize_functions
        kind = gguf.GGMLQuantizationType(int(entry.kind[5:]))
        if kind == gguf.GGMLQuantizationType.F32:
            value = raw.view(torch.float32)
        elif kind == gguf.GGMLQuantizationType.F16:
            value = raw.view(torch.float16)
        else:
            block, size = GGML_QUANT_SIZES[kind]
            value = dequantize_functions[kind](raw.reshape(-1, size), block, size)
    value = value.reshape(entry.shape)
    return value if dtype is None else value.to(dtype)


def open_lora(path):
    """{diffusers parameter name: {'A', 'B', 'alpha', 'diff'}} from a Wan LoRA file"""
    parts = {}
    suffixes = {'.lora_A.weight': 'A', '.lora_down.weight': 'A', '.lora_B.weight': 'B', '.lora_up.weight': 'B',
                '.alpha': 'alpha', '.diff_b': 'diff_b', '.diff': 'diff'}
    for key, entry in safetensors_entries(path).items():
        base = re.sub(r'^(model\.)?(diffusion_model|transformer)\.', '', key)
        for suffix, role in suffixes.items():
            if base.endswith(suffix):
                target = base[:-len(suffix)] + ('.bias' if role == 'diff_b' else '.weight')
                parts.setdefault(target, {})['diff' if role == 'diff_b' else role] = entry
                break
        else:
            raise ValueError(f'LoRA key not understood: {key}')
    names = to_diffusers_names({k: Entry(k, '', 0, 0, '', ()) for k in parts})
    return {new: parts[old] for new, old in zip(names, parts)}


def merge_lora(weight, parts, strength, device, fds):
    out = weight.float()
    if 'A' in parts:
        down = decode(parts['A'], read_raw(parts['A'], fds).to(device)).float()
        up = decode(parts['B'], read_raw(parts['B'], fds).to(device)).float()
        scale = float(decode(parts['alpha'], read_raw(parts['alpha'], fds))) / down.shape[0] if 'alpha' in parts else 1.0
        out = out + (strength * scale) * (up.flatten(1) @ down.flatten(1)).reshape(out.shape)
    if 'diff' in parts:
        out = out + strength * decode(parts['diff'], read_raw(parts['diff'], fds).to(device)).float().reshape(out.shape)
    return out.to(weight.dtype)


class Streamer:
    """A WanVACETransformer3DModel whose blocks hold their weights only while they run."""

    def __init__(self, transformer, device='cuda', lora=None, lora_strength=1.0, prefetch=2, vace=True):
        import torch
        from accelerate import init_empty_weights
        from diffusers import WanVACETransformer3DModel
        self.torch, self.device, self.compute, self.vace = torch, torch.device(device), torch.bfloat16, vace  # (vace False: text only, its blocks never read)
        self.entries = open_weights(transformer)
        cfg = Path(transformer) / 'config.json'
        config = json.loads(cfg.read_text()) if cfg.exists() else infer_config(self.entries)
        self.config = {k: v for k, v in config.items() if not k.startswith('_')}
        with init_empty_weights():
            self.model = WanVACETransformer3DModel(**self.config).eval()
        self.model.rope.to(self.device)
        self.lora, self.lora_strength = (open_lora(lora) if lora else {}), lora_strength
        self.groups, self.resident, missing = {}, [], []
        for name, placeholder in self.model.named_parameters():
            if name not in self.entries:
                missing.append(name)
                continue
            parent, _, leaf = name.rpartition('.')
            spec = (self.model.get_submodule(parent), leaf, name, placeholder)
            m = BLOCK.match(name)
            (self.groups.setdefault(f'{m.group(1)}.{m.group(2)}', []) if m else self.resident).append(spec)
        if missing:
            raise ValueError(f'{len(missing)} parameters missing from the weights, e.g. {missing[:3]}')
        unused = [k for k in self.lora if k not in self.entries]
        if unused:
            raise ValueError(f'{len(unused)} LoRA targets not in the model, e.g. {unused[:3]}')
        self.order = []  # (each VACE block just before the main block that takes its hint)
        for i in range(len(self.model.blocks)):
            if vace and i in self.config['vace_layers']:
                self.order.append(f"vace_blocks.{self.config['vace_layers'].index(i)}")
            self.order.append(f'blocks.{i}')
        for key in self.order:
            block = self.model.get_submodule(key)
            block.register_forward_pre_hook(lambda module, args, key=key: self._load(key))
            block.register_forward_hook(lambda module, args, output, key=key: self._unload(key))
        self.fds, self.pool, self.pending, self.depth = {}, ThreadPoolExecutor(max_workers=1), {}, prefetch
        self.pool_buffers = {} if self.device.type == 'cuda' else None
        self.resident_loaded = False

    def _fetch(self, key):
        return [read_raw(self.entries[name], self.fds, self.pool_buffers) for _, _, name, _ in self.groups[key]]

    def _queue(self, position):
        for step in range(self.depth):
            key = self.order[(position + step) % len(self.order)]
            if key not in self.pending:
                self.pending[key] = self.pool.submit(self._fetch, key)

    def _place(self, spec, raw):
        module, leaf, name, _ = spec
        torch = self.torch
        dtype = torch.float32 if any(p in KEEP_FP32 for p in name.split('.')) else self.compute
        value = decode(self.entries[name], raw.to(self.device), dtype)
        if raw.is_pinned():  # (the copy above was blocking: the buffer can be used again)
            self.pool_buffers.setdefault(raw.numel(), []).append(raw)
        if name in self.lora:
            value = merge_lora(value, self.lora[name], self.lora_strength, self.device, self.fds)
        module._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)

    def _load(self, key):
        position = self.order.index(key)
        self._queue(position)
        raws = self.pending.pop(key).result()
        self._queue(position + 1)
        for spec, raw in zip(self.groups[key], raws):
            self._place(spec, raw)

    def _unload(self, key):
        if self.device.type == 'cuda':
            self.torch.cuda.synchronize()
        for module, leaf, _, placeholder in self.groups[key]:
            module._parameters[leaf] = placeholder

    def load_resident(self):
        if not self.resident_loaded:
            for spec in self.resident:
                self._place(spec, read_raw(self.entries[spec[2]], self.fds))
            self.resident_loaded = True

    def __call__(self, hidden_states, timestep, encoder_hidden_states, control_hidden_states, control_hidden_states_scale):
        """WanVACETransformer3DModel.forward, each VACE block run just before the main block that uses its hint"""
        torch, m = self.torch, self.model
        batch, _, frames, height, width = hidden_states.shape
        p_t, p_h, p_w = m.config.patch_size
        rotary = m.rope(hidden_states)
        hidden_states = m.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        control = m.vace_patch_embedding(control_hidden_states).flatten(2).transpose(1, 2)
        control = torch.cat([control, control.new_zeros(batch, hidden_states.size(1) - control.size(1), control.size(2))], dim=1)
        temb, timestep_proj, encoder_hidden_states, _ = m.condition_embedder(timestep, encoder_hidden_states, None)
        timestep_proj = timestep_proj.unflatten(1, (6, -1))
        vace_layers = list(m.config.vace_layers)
        first = hidden_states
        for i, block in enumerate(m.blocks):
            hint = None
            if self.vace and i in vace_layers:
                k = vace_layers.index(i)
                hint, control = m.vace_blocks[k](first, encoder_hidden_states, control, timestep_proj, rotary)
                first = None
            hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary)
            if hint is not None:
                hidden_states = hidden_states + hint * control_hidden_states_scale[k]
        shift, scale = (m.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        hidden_states = (m.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
        hidden_states = m.proj_out(hidden_states)
        hidden_states = hidden_states.reshape(batch, frames // p_t, height // p_h, width // p_w, p_t, p_h, p_w, -1)
        return hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)


SAMPLER_STATE = ('model_outputs', 'timestep_list', 'lower_order_nums', 'last_sample', '_step_index', 'this_order')


def generate(clip, transformer, base, embeddings, steps, guidance, scheduler='euler', flow_shift=5.0, lora=None, seed=0,
             conditioning=1.0, text_length=512, cfg_batch=False, progress=None, device='cuda', positive='prompt'):
    """The clip's frames from its manifest (clip/vace-manifest.json: frames with a control picture and a mask, white
    where the model makes the frame, black where the given picture is kept; reference pictures). Writes
    clip/generated/<id>.png; returns a report."""
    import numpy as np
    from PIL import Image
    clip = Path(clip)
    manifest = json.loads((clip / 'vace-manifest.json').read_text())
    width, height, count = manifest['width'], manifest['height'], len(manifest['frames'])
    out = clip / 'generated'
    controls = [Image.open(clip / f['control']).convert('RGB') for f in manifest['frames']]
    masks = [Image.open(clip / f['mask']).convert('L') for f in manifest['frames']]
    references = [Image.open(clip / p).convert('RGB') for p in manifest.get('references', [])] or None
    if os.environ.get('SPLATWEAVE_VIDEO') == 'dry':  # (pipeline checks without the model: the guide itself, shaded)
        return dry(clip, manifest, controls, masks, progress)
    import torch
    from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler, WanVACEPipeline
    data = np.load(Path(embeddings) / 'embeddings.npz', allow_pickle=False)
    device = torch.device(device)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    vae = AutoencoderKLWan.from_pretrained(base, subfolder='vae', torch_dtype=torch.float32, local_files_only=True)
    vae.enable_tiling()
    vae.enable_slicing()
    sched = UniPCMultistepScheduler.from_pretrained(base, subfolder='scheduler', local_files_only=True)
    sched = FlowMatchEulerDiscreteScheduler(shift=flow_shift) if scheduler == 'euler' else UniPCMultistepScheduler.from_config(sched.config, flow_shift=flow_shift)
    streamer = Streamer(transformer, device, lora=lora, vace=conditioning > 0)
    pipe = WanVACEPipeline(tokenizer=None, text_encoder=None, transformer=streamer.model, vae=vae, scheduler=sched)
    dtype, cfg = streamer.compute, guidance > 1
    batched = cfg and cfg_batch
    generator = torch.Generator(device='cpu').manual_seed(seed)
    began = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        vae.to(device)
        video, mask, refs = pipe.preprocess_conditions(controls, masks, references, 1, height, width, count, torch.float32, device)
        conditioning_latents = pipe.prepare_video_latents(video, mask, refs, generator, device)
        conditioning_latents = torch.cat([conditioning_latents, pipe.prepare_masks(mask, refs, generator)], dim=1).to(dtype)
        latents = pipe.prepare_latents(1, streamer.config['in_channels'], height, width, count + len(refs[0]) * pipe.vae_scale_factor_temporal,
                                       torch.float32, device, generator, None)
        vae.to('cpu')
        del video, mask
        pad = lambda e: e if e.shape[1] >= text_length else torch.cat([e, e.new_zeros(e.shape[0], text_length - e.shape[1], e.shape[2])], 1)  # noqa: E731
        prompt, negative = (pad(torch.from_numpy(data[k]).to(device, dtype)) for k in (positive, 'negative'))
        scale = torch.tensor([conditioning] * len(streamer.config['vace_layers'])).to(device, dtype)
        sched.set_timesteps(steps, device=device)
        checkpoint = clip / 'resume.pt'
        key = json.dumps([str(transformer), seed, steps, guidance, conditioning, str(lora), scheduler, flow_shift, batched, text_length, positive,
                          (clip / 'vace-manifest.json').stat().st_mtime_ns])
        rows = []
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            if saved['key'] == key:
                for k, v in saved['sampler'].items():
                    setattr(sched, k, v)
                latents, rows = saved['latents'], json.loads(saved['rows'])
        for index, t in enumerate(sched.timesteps):
            if index < len(rows):
                continue
            t0 = time.monotonic()
            streamer.load_resident()
            hidden, timestep = latents.to(dtype), t.expand(latents.shape[0])
            if batched:
                both = streamer(hidden.repeat(2, 1, 1, 1, 1), timestep.repeat(2), torch.cat([prompt, negative]), conditioning_latents.repeat(2, 1, 1, 1, 1), scale)
                noise, uncond = both[:1], both[1:]
            else:
                noise = streamer(hidden, timestep, prompt, conditioning_latents, scale)
                uncond = streamer(hidden, timestep, negative, conditioning_latents, scale) if cfg else None
            if cfg:
                noise = uncond + guidance * (noise - uncond)
            latents = sched.step(noise, t, latents, return_dict=False)[0]
            if device.type == 'cuda':
                torch.cuda.synchronize()
            rows.append({'step': index + 1, 'seconds': round(time.monotonic() - t0, 2)})
            tmp = checkpoint.with_suffix('.tmp')
            torch.save({'key': key, 'latents': latents, 'sampler': {k: getattr(sched, k) for k in SAMPLER_STATE if hasattr(sched, k)}, 'rows': json.dumps(rows)}, tmp)
            tmp.replace(checkpoint)
            if progress:
                progress(index + 1, steps, float(np.mean([r['seconds'] for r in rows])))
        vae.to(device)
        z = latents[:, :, len(refs[0]):].to(vae.dtype)
        mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
        std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
        frames = pipe.video_processor.postprocess_video(vae.decode(z / std + mean, return_dict=False)[0], output_type='pil')[0]
        peak = torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0
        vae.to('cpu')
    out.mkdir(exist_ok=True)
    for spec, frame in zip(manifest['frames'], frames, strict=True):
        frame.save(out / f"{spec['id']}.png")
    checkpoint.unlink(missing_ok=True)
    report = {'steps': steps, 'guidance': guidance, 'scheduler': scheduler, 'lora': bool(lora), 'seed': seed, 'width': width, 'height': height,
              'seconds_per_step': round(float(np.mean([r['seconds'] for r in rows])), 1), 'minutes': round((time.monotonic() - began) / 60, 1),
              'peak_gpu_gb': round(peak / 1e9, 2)}
    (out / 'generation.json').write_text(json.dumps(report, indent=1))
    return report


def dry(clip, manifest, controls, masks, progress=None):
    """Frames without the model (for checking the pipeline): a given frame as it is, a frame to make as the guide
    shape lit from its depth picture, in one flat colour, on the plain backdrop."""
    import numpy as np
    from PIL import Image
    from .cutout import BACKDROP
    out = clip / 'generated'
    out.mkdir(exist_ok=True)
    for i, (spec, c, m) in enumerate(zip(manifest['frames'], controls, masks)):
        if np.asarray(m).mean() < 128:
            c.save(out / f"{spec['id']}.png")
            continue
        g = np.asarray(c, np.float32)[..., 0] / 255
        gy, gx = np.gradient(g)
        light = np.clip(.75 + 6 * (gx - gy), .35, 1.1)[..., None]
        im = np.where((g > 0)[..., None], np.array([180., 90., 60.]) * light, np.array(BACKDROP, np.float32))
        Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(out / f"{spec['id']}.png")
        if progress:
            progress(i + 1, len(controls), 0.)
    return {'dry': True, 'minutes': 0.}
