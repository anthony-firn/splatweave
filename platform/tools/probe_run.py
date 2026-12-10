#!/usr/bin/env python3
"""Phase 0: run the WebGPU capability probe and kernel spike (platform/probe/) in headless Chrome, check every kernel
against numpy, and project one denoising step of Wan 2.1 VACE 14B from the measured kernel speeds.

  probe_run.py --backend swiftshader --mode check          CPU WebGPU: kernels against numpy at small sizes
  probe_run.py --backend gpu --discover --mode full        the GPU: find the flags that reach the NVIDIA adapter, then
                                                            everything (run through the GPU queue: gq flock ... )
Options: --cap GB (allocation probe ceiling, default 5), --opfs MB (default 512), --chrome PATH, --out FILE.

Machine rules: waits for MemAvailable >= 4 GB before starting Chrome (gives up after 10 minutes, exit 75); one headless
Chrome with a temporary profile, closed at the end; the server binds 127.0.0.1 only. The caller holds the browser
lock (and for --backend gpu the GPU queue).
"""
import argparse
import base64
import functools
import http.server
import json
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent / 'probe'
RESULTS = HERE.parent / 'results'
NVIDIA_ICD = '/usr/share/vulkan/icd.d/nvidia_icd.json'
LVP_ICD = '/usr/share/vulkan/icd.d/lvp_icd.json'
MESA_EGL = '/usr/share/glvnd/egl_vendor.d/50_mesa.json'

GPU_FLAGS = [
    # first exactly as the 2026-12-07 22:35 diagnosis that reached the NVIDIA adapter on Chrome for Testing 156
    ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--disable-vulkan-surface',
     '--ignore-gpu-blocklist', '--use-webgpu-power-preference=default-high-performance', '--enable-logging=stderr', '--v=0'],
    ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--disable-vulkan-surface',
     '--ignore-gpu-blocklist', '--use-webgpu-power-preference=default-high-performance'],
    ['--enable-unsafe-webgpu', '--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan', '--use-angle=vulkan',
     '--use-vulkan=native', '--disable-vulkan-surface', '--ignore-gpu-blocklist',
     '--use-webgpu-power-preference=default-high-performance'],
    ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--use-webgpu-power-preference=default-high-performance'],
]
# Keep the test browser from calling home (updates, sync, safe-browsing lists): only the local test server is needed.
QUIET = ['--no-first-run', '--no-default-browser-check', '--disable-component-update', '--disable-sync', '--no-pings',
         '--disable-domain-reliability', '--disable-client-side-phishing-detection', '--safebrowsing-disable-auto-update',
         '--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1']  # (no name resolves: nothing leaves the machine)
SWIFTSHADER_FLAGS = ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader',
                     '--use-angle=swiftshader']
# Mesa's lavapipe (llvmpipe Vulkan, on the CPU) through Dawn's Vulkan backend: unlike SwiftShader it offers shader-f16
# and cooperative matrices, so the f16 and subgroup-matrix kernels can be checked without the card.
LAVAPIPE_FLAGS = GPU_FLAGS[1]

# ----------------------------------------------------------------------------------------------------- fixtures

FIX = {'matmul': {'M': 256, 'N': 256, 'K': 512}, 'q6k': {'M': 256, 'N': 256, 'K': 512}, 'attention': {'S': 256, 'H': 2},
       # cross-attention shapes off every tile size (masking), in the model's [token][head][d] layout
       'attention_x': {'Sq': 200, 'Sk': 136, 'H': 2},
       # the block's row-wise and element-wise steps: rows x 5120 (norms, residual), rope tokens x heads x 128, gelu n
       'ew': {'rows': 37, 'C': 5120, 'rope_n': 20, 'rope_H': 3, 'gelu_n': 10000}}
DH = 128


def q6k_dequant(blocks):
    """ggml dequantize_row_q6_K: blocks (nb, 210) uint8 -> (nb, 256) float64"""
    ql, qh = blocks[:, :128].astype(np.int32), blocks[:, 128:192].astype(np.int32)
    sc = blocks[:, 192:208].view(np.int8).astype(np.float64)
    d = blocks[:, 208:210].copy().view(np.float16).astype(np.float64)[:, 0]
    y = np.zeros((len(blocks), 256))
    for h in range(2):
        for l in range(32):
            is_ = l // 16
            a, b, q = ql[:, 64 * h + l], ql[:, 64 * h + l + 32], qh[:, 32 * h + l]
            vals = [(a & 15) | ((q >> 0) & 3) << 4, (b & 15) | ((q >> 2) & 3) << 4, (a >> 4) | ((q >> 4) & 3) << 4, (b >> 4) | ((q >> 6) & 3) << 4]
            for j, v in enumerate(vals):
                y[:, 128 * h + 32 * j + l] = d * sc[:, 8 * h + is_ + 2 * j] * (v - 32)
    return y


def make_fixtures(folder):
    rng = np.random.default_rng(20261207)
    ref = {}
    m = FIX['matmul']
    A = rng.uniform(-.5, .5, (m['M'], m['K'])).astype(np.float32)
    B = rng.uniform(-.5, .5, (m['N'], m['K'])).astype(np.float32)
    (folder / 'mm_a.bin').write_bytes(A.tobytes()); (folder / 'mm_b.bin').write_bytes(B.tobytes())
    ref['matmul_f32'] = A.astype(np.float64) @ B.astype(np.float64).T
    ref['matmul_f16'] = A.astype(np.float16).astype(np.float64) @ B.astype(np.float16).astype(np.float64).T
    q = FIX['q6k']
    nb = q['N'] * q['K'] // 256
    blocks = rng.integers(0, 256, (nb, 210), dtype=np.uint8)
    blocks[:, 192:208] = rng.integers(-128, 128, (nb, 16)).astype(np.int8).view(np.uint8)
    blocks[:, 208:210] = rng.uniform(.0005, .004, (nb, 1)).astype(np.float16).view(np.uint8)
    Aq = rng.uniform(-.5, .5, (q['M'], q['K'])).astype(np.float32)
    (folder / 'q6k_a.bin').write_bytes(Aq.tobytes()); (folder / 'q6k_w.bin').write_bytes(blocks.tobytes())
    W = q6k_dequant(blocks).reshape(q['N'], q['K'])
    ref['q6k'] = Aq.astype(np.float64) @ W.T
    ref['q6k_f16'] = Aq.astype(np.float16).astype(np.float64) @ W.astype(np.float16).astype(np.float64).T  # (on subgroup matrices)
    a = FIX['attention']
    Qa = (rng.standard_normal((a['H'], a['S'], DH)) * 2).astype(np.float32)
    Ka = rng.standard_normal((a['H'], a['S'], DH)).astype(np.float32)
    Va = rng.standard_normal((a['H'], a['S'], DH)).astype(np.float32)
    for n_, x in (('at_q.bin', Qa), ('at_k.bin', Ka), ('at_v.bin', Va)):
        (folder / n_).write_bytes(x.tobytes())
    ref['attention'] = attention_ref(Qa, Ka, Va)
    ref['attention_f16'] = attention_ref(*(x.astype(np.float16) for x in (Qa, Ka, Va)))
    x = FIX['attention_x']
    Qx = (rng.standard_normal((x['Sq'], x['H'], DH)) * 2).astype(np.float32)
    Kx = rng.standard_normal((x['Sk'], x['H'], DH)).astype(np.float32)
    Vx = rng.standard_normal((x['Sk'], x['H'], DH)).astype(np.float32)
    for n_, v in (('ax_q.bin', Qx), ('ax_k.bin', Kx), ('ax_v.bin', Vx)):
        (folder / n_).write_bytes(v.tobytes())
    hsd = lambda v: v.transpose(1, 0, 2)  # noqa: E731
    ref['attention_x'] = hsd(attention_ref(hsd(Qx), hsd(Kx), hsd(Vx)))
    ref['attention_x_f16'] = hsd(attention_ref(*(hsd(v).astype(np.float16) for v in (Qx, Kx, Vx))))
    e = FIX['ew']
    X = (rng.standard_normal((e['rows'], e['C'])) * 3 + 1).astype(np.float32)
    A, B, W, G = (rng.uniform(.5, 1.5, e['C']).astype(np.float32) for _ in range(4))
    Y = rng.standard_normal((e['rows'], e['C'])).astype(np.float32)
    R = rng.standard_normal((e['rope_n'], e['rope_H'], DH)).astype(np.float32)
    ang = rng.uniform(-math.pi, math.pi, (e['rope_n'], DH // 2))
    CS = np.stack([np.cos(ang), np.sin(ang)], -1).astype(np.float32)          # [token][pair][cos, sin]
    Gx = (rng.standard_normal(e['gelu_n']) * 3).astype(np.float32)
    for n_, v in (('ew_x.bin', X), ('ew_a.bin', A), ('ew_b.bin', B), ('ew_w.bin', W), ('ew_g.bin', G), ('ew_y.bin', Y),
                  ('ew_r.bin', R), ('ew_cs.bin', CS), ('ew_gx.bin', Gx)):
        (folder / n_).write_bytes(v.tobytes())
    x = X.astype(np.float64)
    ref['layernorm'] = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-6) * A + B
    ref['rmsnorm'] = x / np.sqrt((x * x).mean(1, keepdims=True) + 1e-6) * W
    r, c, s_ = R.astype(np.float64), CS[..., 0].astype(np.float64)[:, None, :], CS[..., 1].astype(np.float64)[:, None, :]
    rot = np.empty_like(r)
    rot[..., 0::2] = r[..., 0::2] * c - r[..., 1::2] * s_
    rot[..., 1::2] = r[..., 0::2] * s_ + r[..., 1::2] * c
    ref['rope'] = rot
    g = Gx.astype(np.float64)
    ref['gelu'] = 0.5 * g * (1 + np.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g ** 3)))
    ref['residual'] = x + Y.astype(np.float64) * G
    (folder / 'manifest.json').write_text(json.dumps(FIX))
    return ref


def attention_ref(Q, K, V):
    """softmax(Q K^T / sqrt(D)) V per head, in float64; [head][token][d]"""
    s = np.einsum('hqd,hkd->hqk', Q.astype(np.float64), K.astype(np.float64)) / math.sqrt(DH)
    p = np.exp(s - s.max(-1, keepdims=True))
    return np.einsum('hqk,hkd->hqd', p / p.sum(-1, keepdims=True), V.astype(np.float64))


def attention_two_pass_f16(Q, K, V, BK=64):
    """A model of the subgroup-matrix kernel's arithmetic: f16 Q, K, V; S in f32; pass 1 the row maxima over key
    tiles; pass 2 P = exp2(S scale - max) rounded to f16, l the sum of the rounded P, O += P V in f32; O / l."""
    Q, K, V = (x.astype(np.float16).astype(np.float32) for x in (Q, K, V))
    scale = np.float32(math.log2(math.e) / math.sqrt(DH))
    H, Sq, Sk = Q.shape[0], Q.shape[1], K.shape[1]
    out = np.zeros((H, Sq, DH), np.float32)
    for h in range(H):
        m = np.full(Sq, -3e38, np.float32)
        for k0 in range(0, Sk, BK):
            m = np.maximum(m, (Q[h] @ K[h, k0:k0 + BK].T).max(1))
        o, l = np.zeros((Sq, DH), np.float32), np.zeros(Sq, np.float32)
        for k0 in range(0, Sk, BK):
            p = np.exp2((Q[h] @ K[h, k0:k0 + BK].T) * scale - (m * scale)[:, None]).astype(np.float16).astype(np.float32)
            l += p.sum(1)
            o += p @ V[h, k0:k0 + BK]
        out[h] = o / l[:, None]
    return out


def compare(got_b64, want):
    got = np.frombuffer(base64.b64decode(got_b64), np.float32).astype(np.float64).reshape(want.shape)
    err = float(np.abs(got - want).max())
    scale = float(np.abs(want).max())
    return {'max_abs_err': err, 'max_abs_ref': scale, 'rel_err': err / scale, 'pass': err / scale <= 1e-3}

# ----------------------------------------------------------------------------------------------------- serving


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, fixtures=None, **k):
        self.fixtures = fixtures
        super().__init__(*a, directory=str(PROBE), **k)

    def translate_path(self, path):
        p = path.split('?', 1)[0]
        if p.startswith('/fixtures/'):
            return str(Path(self.fixtures) / Path(p[len('/fixtures/'):]).name)
        return super().translate_path(path)

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def log_message(self, *a):
        pass


def serve(fixtures):
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, fixtures=fixtures))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv

# ----------------------------------------------------------------------------------------------------- browser


def mem_available_gb():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable'):
            return int(line.split()[1]) / 1048576
    return 0.


def wait_memory(need=4., limit_s=600):
    t0 = time.time()
    while mem_available_gb() < need:
        if time.time() - t0 > limit_s:
            print(f'MemAvailable {mem_available_gb():.1f} GB < {need} GB for {limit_s} s: not starting', flush=True)
            sys.exit(75)
        time.sleep(10)


def run_page(url, flags, env, chrome, timeout_s, gpu_page=False):
    from playwright.sync_api import sync_playwright
    wait_memory()
    # A persistent context on a fresh temporary profile: a plain new_page() context is off the record, where OPFS
    # lives in memory and the quota is small, which would flatter the storage numbers.
    with sync_playwright() as p, tempfile.TemporaryDirectory(prefix='sw-probe-profile-') as profile:
        browser = p.chromium.launch_persistent_context(profile, executable_path=chrome, headless=True, args=flags + QUIET, env=env)
        try:
            page = browser.pages[0] if browser.pages else browser.new_page()
            console = []
            page.on('console', lambda m: console.append(f'{m.type}: {m.text}'[:300]))
            page.goto(url)
            t0 = time.time()
            while True:
                st = page.evaluate('window.__probe ? window.__probe.state : "loading"')
                if st in ('done', 'error') or time.time() - t0 > timeout_s:
                    break
                time.sleep(1)
            res = page.evaluate('window.__probe ? {state: window.__probe.state, log: window.__probe.log, result: window.__probe.result} : null')
            if res is not None:
                res['console'] = console
                if gpu_page:
                    g = browser.new_page()
                    try:
                        g.goto('chrome://gpu')
                        time.sleep(4)
                        keep = ('WebGPU', 'Vulkan', 'Dawn', 'GPU0', 'Problem', 'blocklist', 'NVIDIA', 'rror', 'dapter')
                        res['gpu_page'] = [l[:300] for l in g.evaluate(GPU_TEXT).split('\n') if any(k in l for k in keep) and not l.startswith(('GL_', 'EGL_', '/'))][:60]
                    except Exception as e:  # noqa: BLE001
                        res['gpu_page'] = [str(e).splitlines()[0]]
        finally:
            browser.close()
    if res is None or res['state'] != 'done':
        raise SystemExit(f'probe did not finish: {json.dumps(res)[:2000] if res else "no page state"}')
    return res


def nvidia_state():
    """the NVIDIA card's state (a plain nvidia-smi query; nothing runs on the card)"""
    import subprocess
    q = 'memory.used,memory.total,temperature.gpu,clocks.sm,clocks.max.sm,power.draw'
    try:
        v = subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout.strip().split(', ')
        return dict(zip(q.split(','), [float(x) if x.replace('.', '', 1).isdigit() else x for x in v]))
    except Exception as e:  # noqa: BLE001
        return {'error': str(e)}


class Thermal:
    """Samples the card's temperature, SM clock, power and utilisation every second while the probe runs (nvidia-smi
    queries only), so every timing carries the thermal state it was taken in."""
    Q = 'utilization.gpu,temperature.gpu,clocks.sm,power.draw,clocks_throttle_reasons.active'

    def __init__(self):
        import subprocess
        self.rows, self.stop = [], threading.Event()

        def run():
            while not self.stop.is_set():
                try:
                    v = subprocess.run(['nvidia-smi', f'--query-gpu={self.Q}', '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                       timeout=10).stdout.strip().split(', ')
                    self.rows.append({'t': time.time(), 'util': float(v[0]), 'temp_c': float(v[1]), 'sm_mhz': float(v[2]), 'power_w': float(v[3]), 'throttle': v[4]})
                except Exception:  # noqa: BLE001
                    pass
                self.stop.wait(1)
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(15)

    def over(self, span):
        """the state during [t0, t1] (epoch ms), from the samples inside it (or the nearest one)"""
        if not span or not self.rows:
            return None
        t0, t1 = span[0] / 1000, span[1] / 1000
        inside = [r for r in self.rows if t0 - .5 <= r['t'] <= t1 + .5] or [min(self.rows, key=lambda r: abs(r['t'] - (t0 + t1) / 2))]
        med = lambda k: sorted(r[k] for r in inside)[len(inside) // 2]  # noqa: E731
        return {'temp_c': med('temp_c'), 'sm_mhz': med('sm_mhz'), 'power_w': med('power_w'), 'util': med('util'), 'samples': len(inside),
                'throttle': sorted({r['throttle'] for r in inside})}


def env_for(backend):
    env = dict(os.environ)
    if backend == 'gpu':
        env.update(VK_ICD_FILENAMES=NVIDIA_ICD, VK_DRIVER_FILES=NVIDIA_ICD)  # only the NVIDIA card is visible to Vulkan
    else:
        env.update(VK_ICD_FILENAMES=LVP_ICD, VK_DRIVER_FILES=LVP_ICD, __EGL_VENDOR_LIBRARY_FILENAMES=MESA_EGL)  # keep off the NVIDIA card
    return env

# ----------------------------------------------------------------------------------------------------- projection

# Wan 2.1 VACE 14B (Q6_K, 48 blocks: 40 + 8 VACE, width 5120, feed-forward 13824, 40 heads of 128, text 512 tokens).
# Per block, as the research tool stream_video.py's plan counts it (multiply-accumulates), with 512 text tokens.
WAN = {'dim': 5120, 'ffn': 13824, 'blocks': 48, 'text': 512, 'file_bytes': 14_522_587_040}
# c5's measured steps at 1280x720, 4 steps, guidance 1 (each clip's vace.log; medians per token count).
# tokens = (latent frames + reference pictures) x 45 x 80. The 21,600-token row leaves out grow-000..012 (2026-12-05)
# and grow-048, which ran at 146-237 s a step (cause not checked): not like for like.
C5 = [
    {'tokens': 14400, 'what': '9 frames + 1 reference, or 5 + 2', 's_step': 76.96, 'compute_s': 65.55, 'upload_s': 10.54, 'peak_gb': 3.22, 'clips': 12},
    {'tokens': 18000, 'what': '9 frames + 2 references, or 13 + 1', 's_step': 100.52, 'compute_s': 89.20, 'upload_s': 10.82, 'peak_gb': 3.71, 'clips': 35},
    {'tokens': 21600, 'what': '17 frames + 1 reference, or 13 + 2', 's_step': 124.72, 'compute_s': 113.30, 'upload_s': 11.09, 'peak_gb': 4.20, 'clips': 5},
]


# The card during a c5 clip (nvidia-smi every 2 s, 108 samples at > 90% use, 2026-12-07 23:34, results/c5-thermal-*.csv):
# power-capped (throttle reason 0x4) at about 35 W.
C5_CARD = {'temp_c': [76, 79], 'sm_mhz_median': 1312, 'sm_mhz_range': [982, 1717], 'power_w_median': 34.83}


def macs(n):
    d, f, t = WAN['dim'], WAN['ffn'], WAN['text']
    linear = n * (4 * d * d + 2 * d * f) + (2 * n + 2 * t) * d * d
    attention = 2 * n * n * d + 2 * n * t * d
    return linear, attention


def block_step(blk):
    """one denoising step from one measured block (48 blocks: 40 DiT + 8 VACE, all at the same shape), against c5's
    step at the same token count; upload overlaps compute (37.2 s for the 14.52 GB file at the measured 0.39 GB/s)"""
    c5 = next((c for c in C5 if c['tokens'] == blk['tokens']), None)
    groups = {g: round(ms * WAN['blocks'] / 1000, 1) for g, ms in blk['by_group'].items()}
    step = blk['block_ms'] * WAN['blocks'] / 1000
    out = {'tokens': blk['tokens'], 'step_compute_s': round(step, 1), 'by_group_s': groups,
           'stage_sum_vs_block': round(sum(blk['by_group'].values()) / blk['block_ms'], 3)}
    if c5:
        out.update(c5_compute_s=c5['compute_s'], c5_step_s=c5['s_step'], factor_compute=round(step / c5['compute_s'], 2),
                   clip_min_4_steps=round(4 * step / 60, 1))
    return out


def best_attention(b, checks):
    """the fastest attention timing among kernels whose every check passed, preferring timings at a clip's shape"""
    key = lambda x: (x['kernel'], json.dumps(x.get('cfg', ''), sort_keys=True))  # noqa: E731
    ok = {}
    for c in checks:
        if c['kernel'] != 'flash_v0':
            ok[key(c)] = ok.get(key(c), True) and bool(c.get('pass'))
    timed = [x for x in b.get('attention_kernels', []) if x.get('tflops') and ok.get(key(x))]
    clip = [x for x in timed if x.get('layout') == 'shd']
    pool = clip or timed or ([dict(b['attention'], kernel='flash_v0')] if b.get('attention') else [])
    return max(pool, key=lambda x: x['tflops'], default=None)


def project(r, checks=()):
    b = r.get('bench') or {}
    q6 = max((x['tflops'] for x in b.get('q6k', []) if x.get('tflops') and not x.get('sgm')), default=None)  # (f32 path)
    ba = best_attention(b, checks)
    at = ba and ba['tflops']
    bw = (b.get('copy') or {}).get('gbps')
    up = (r.get('upload') or {}).get('gbps')
    rd = (r.get('opfs') or {}).get('read_gbps')
    if not (q6 and at and bw and up):
        return None
    rows = []
    for c in C5:
        n = c['tokens']
        lin, att = macs(n)
        lin_s, att_s = WAN['blocks'] * 2 * lin / (q6 * 1e12), WAN['blocks'] * 2 * att / (at * 1e12)
        # element-wise work (norms, rope, modulation, gelu, residuals): about 24 passes over n x dim f32 per block (est.)
        elem_s = WAN['blocks'] * 24 * n * WAN['dim'] * 4 / (bw * 1e9)
        upload_s = WAN['file_bytes'] / (up * 1e9)
        compute = lin_s + att_s + elem_s
        rows.append({'tokens': n, 'c5': c, 'linear_s': round(lin_s, 1), 'attention_s': round(att_s, 1), 'elementwise_s_est': round(elem_s, 1),
                     'compute_s': round(compute, 1), 'upload_s': round(upload_s, 1),
                     'opfs_read_s_warm': round(WAN['file_bytes'] / (rd * 1e9), 1) if rd else None,
                     'step_s_overlapped': round(max(compute, upload_s), 1), 'step_s_serial': round(compute + upload_s, 1),
                     'factor_compute': round(compute / c['compute_s'], 2), 'factor_step_overlapped': round(max(compute, upload_s) / c['s_step'], 2),
                     'clip_min_4_steps_overlapped': round(4 * max(compute, upload_s) / 60, 1)})
    best = max((x for x in b.get('q6k', []) if x.get('tflops') and not x.get('sgm')), key=lambda x: x['tflops'])
    return {'rates': {'q6k_tflops': q6, 'attention_tflops': at, 'copy_gbps': bw, 'upload_gbps': up, 'opfs_read_gbps_warm': rd},
            'attention_kernel': {k: ba.get(k) for k in ('kernel', 'cfg', 'Sq', 'H', 'layout')}, 'steps': rows,
            'card': {'q6k_best': best.get('card'), 'attention': ba.get('card'), 'c5_clip': C5_CARD},
            'note': 'linear, attention and upload from measured kernel rates; element-wise time estimated from the measured copy bandwidth; '
                    'c5 numbers measured (vace.log). First-cut kernels: tuned ones can only be faster.'}

# ----------------------------------------------------------------------------------------------------- diagnosis

GPU_TEXT = '''() => { const out = []; const walk = (n) => { if (n.shadowRoot) walk(n.shadowRoot);
  for (const c of n.childNodes) { if (c.nodeType === 3) { const t = c.textContent.trim(); if (t) out.push(t); } else walk(c); } };
  walk(document.body); return out.join('\\n'); }'''


def diagnose(chrome, base):
    """Why headless Chrome does not reach the NVIDIA adapter: vulkaninfo, chrome://gpu and the page's console for each
    flag set, with Vulkan limited to the NVIDIA driver and not."""
    import subprocess
    from playwright.sync_api import sync_playwright
    out = {'vulkaninfo': {}, 'runs': []}
    for name, env in (('nvidia-only', env_for('gpu')), ('all-drivers', dict(os.environ))):
        try:
            v = subprocess.run(['vulkaninfo', '--summary'], capture_output=True, text=True, timeout=60, env=env)
            out['vulkaninfo'][name] = [l.strip() for l in (v.stdout + v.stderr).splitlines() if any(k in l for k in ('deviceName', 'driverName', 'apiVersion', 'ERROR', 'rror'))][:12]
        except Exception as e:  # noqa: BLE001
            out['vulkaninfo'][name] = [str(e)]
        print('vulkaninfo', name, out['vulkaninfo'][name], flush=True)
    sets = [GPU_FLAGS[0], GPU_FLAGS[0] + ['--enable-gpu', '--use-gl=angle'], GPU_FLAGS[1]]
    pw = Path.home() / '.cache/ms-playwright'  # other headless builds already on the machine (read only)
    others = [x for x in (pw / 'chromium-1248/chrome-linux64/chrome', pw / 'chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell') if x.is_file()]
    plan = [(e, en, fs, chrome) for en, e in (('nvidia-only', env_for('gpu')), ('all-drivers', dict(os.environ))) for fs in sets]
    plan += [(env_for('gpu'), 'nvidia-only', GPU_FLAGS[0], str(x)) for x in others]
    for env, envname, fs, chrome in plan:
        if True:
            wait_memory()
            row = {'env': envname, 'flags': fs, 'chrome': chrome}
            with sync_playwright() as p, tempfile.TemporaryDirectory(prefix='sw-probe-profile-') as profile:
                ctx = p.chromium.launch_persistent_context(profile, executable_path=chrome, headless=True, args=fs + QUIET + ['--enable-logging=stderr', '--v=0'], env=env)
                try:
                    page = ctx.pages[0] if ctx.pages else ctx.new_page()
                    console = []
                    page.on('console', lambda m: console.append(f'{m.type}: {m.text}'[:300]))
                    page.goto(f'{base}?mode=info')
                    t0 = time.time()
                    while page.evaluate('window.__probe ? window.__probe.state : "loading"') == 'running' and time.time() - t0 < 30:
                        time.sleep(.5)
                    row['info'] = (page.evaluate('window.__probe && window.__probe.result') or {}).get('info')
                    row['console'] = console
                    g = ctx.new_page()
                    try:
                        g.goto('chrome://gpu')
                        time.sleep(4)
                        text = g.evaluate(GPU_TEXT)
                    except Exception as e:  # noqa: BLE001  (headless-shell has no chrome:// pages)
                        text = f'chrome://gpu: {e}'.splitlines()[0]
                    keep = ('WebGPU', 'Vulkan', 'Dawn', 'GPU0', 'GPU1', 'GL_RENDERER', 'Problem', 'Disabled', 'disabled', 'blocklist', 'NVIDIA',
                            'Error', 'error', 'adapter', 'Adapter', 'Ozone', 'Display type', 'Software')
                    row['gpu_page'] = [l for l in text.split('\n') if any(k in l for k in keep)][:80]
                finally:
                    ctx.close()
            out['runs'].append(row)
            print(json.dumps({k: row[k] for k in ('env', 'info')}), Path(chrome).name, ' '.join(fs), flush=True)
            for l in row['gpu_page'][:40]:
                print('   ', l[:200], flush=True)
            for l in row['console'][:5]:
                print('   console', l, flush=True)
    return out

# ----------------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backend', choices=['swiftshader', 'lavapipe', 'gpu'], default='swiftshader')
    ap.add_argument('--flag', action='append', default=[], help='an extra Chrome flag (repeatable), e.g. --flag=--enable-dawn-features=X')
    ap.add_argument('--mode', choices=['info', 'check', 'full', 'attention', 'block', 'opfs'], default='check')
    ap.add_argument('--discover', action='store_true', help='gpu: try the flag sets in info mode first, keep the first that reaches NVIDIA')
    ap.add_argument('--cap', type=float, default=5.)
    ap.add_argument('--opfs', type=int, default=512)
    ap.add_argument('--small', action='store_true', help='full mode at small sizes (a dry run of every step, e.g. on SwiftShader)')
    ap.add_argument('--warm', type=float, default=None, help='seconds of sustained matmul before the timings (gpu default 60)')
    ap.add_argument('--chrome', default='/usr/bin/google-chrome')
    ap.add_argument('--out', default='')
    ap.add_argument('--diag', action='store_true', help='gpu: report why headless Chrome does or does not reach the NVIDIA adapter')
    a = ap.parse_args()
    if a.diag:
        with tempfile.TemporaryDirectory(prefix='sw-probe-fix-') as fx:
            make_fixtures(Path(fx))
            srv = serve(fx)
            try:
                d = diagnose(a.chrome, f'http://127.0.0.1:{srv.server_address[1]}/index.html')
            finally:
                srv.shutdown()
        RESULTS.mkdir(exist_ok=True)
        out = RESULTS / f"gpu-diag-{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.write_text(json.dumps(d, indent=1))
        print('wrote', out, flush=True)
        return
    env = env_for(a.backend)
    report = {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'backend': a.backend, 'mode': a.mode, 'chrome': a.chrome}
    if a.backend == 'gpu':
        report['nvidia_before'] = st = nvidia_state()
        if 'memory.total' in st:  # the allocation probe stays half a GB under what is free on the card now
            free_gb = (st['memory.total'] - st['memory.used']) / 1024
            a.cap = round(max(0.25, min(a.cap, free_gb - .5)), 2)
        report['cap_gb'] = a.cap
        print('card before:', st, 'cap', a.cap, flush=True)
        import subprocess
        try:
            v = subprocess.run(['vulkaninfo', '--summary'], capture_output=True, text=True, timeout=60, env=env)
            report['vulkaninfo'] = [l.strip() for l in v.stdout.splitlines() if 'deviceName' in l or 'driverInfo' in l][:4]
        except Exception as e:  # noqa: BLE001
            report['vulkaninfo'] = [str(e)]
        print('vulkaninfo:', report['vulkaninfo'], flush=True)
    with tempfile.TemporaryDirectory(prefix='sw-probe-fix-') as fx:
        ref = make_fixtures(Path(fx))
        srv = serve(fx)
        base = f'http://127.0.0.1:{srv.server_address[1]}/index.html'
        try:
            flag_sets = [fs + a.flag for fs in (GPU_FLAGS if a.backend == 'gpu' else [LAVAPIPE_FLAGS] if a.backend == 'lavapipe' else [SWIFTSHADER_FLAGS])]
            flags = flag_sets[0]
            if a.discover:
                report['discovery'] = []
                flags = None
                for fs in flag_sets:
                    try:
                        page_res = run_page(f'{base}?mode=info', fs, env, a.chrome, 60, gpu_page=True)
                        res = page_res['result']
                        inf = res.get('info') or {}
                        report['discovery'].append({'flags': fs, 'webgpu': res.get('webgpu'), 'info': inf, 'asked': res.get('asked'),
                                                    'console': page_res.get('console'), 'gpu_page': page_res.get('gpu_page')})
                        print('flags', ' '.join(fs), '->', json.dumps(inf), 'asked', res.get('asked'), flush=True)
                        if not inf:
                            for l in (page_res.get('console') or [])[:6] + (page_res.get('gpu_page') or [])[:30]:
                                print('   ', l[:200], flush=True)
                        if 'nvidia' in (inf.get('vendor') or '').lower() or 'nvidia' in (inf.get('description') or '').lower():
                            flags = fs
                            break
                    except SystemExit as e:
                        report['discovery'].append({'flags': fs, 'error': str(e)[:500]})
                        print('flags', ' '.join(fs), '-> failed:', str(e)[:300], flush=True)
                if flags is None:
                    report['error'] = 'no flag set reached the NVIDIA adapter in headless Chrome'
                    print(report['error'], flush=True)
            if flags is not None:
                report['flags'] = flags
                warm = a.warm if a.warm is not None else (60 if a.backend == 'gpu' and a.mode in ('full', 'attention', 'block') else 0)
                url = f'{base}?mode={a.mode}&cap={a.cap}&opfs={a.opfs}&warm={warm}' + ('&small=1' if a.small else '')
                thermal = Thermal() if a.backend == 'gpu' else None
                res = run_page(url, flags, env, a.chrome, 1200 if a.mode in ('full', 'attention', 'block') else 600)
                r = res['result']
                report['log'] = res['log']
                if 'error' in r:
                    report['error'] = r['error']
                    print('page error:', r['error'], flush=True)
                checks = r.pop('checks', None)
                report['probe'] = r
                if checks:
                    out = []
                    for x in checks['matmul']:
                        out.append({'kernel': f"matmul_{x['type']}", 'cfg': x['cfg'], **compare(x['out'], ref[f"matmul_{x['type']}"])})
                    for x in checks['q6k']:
                        name = 'q6k_sgm' if x.get('sgm') else 'q6k_matmul'
                        if 'error' in x:
                            out.append({'kernel': name, 'cfg': x['cfg'], 'error': x['error'], 'pass': False})
                        else:
                            out.append({'kernel': name, 'cfg': x['cfg'], **compare(x['out'], ref['q6k_f16' if x.get('sgm') else 'q6k'])})
                    for x in checks['attention']:
                        c = {'kernel': x['kernel'], 'cfg': x.get('cfg', ''), 'fixture': x['fixture'], 'f16': x.get('f16', False)}
                        if 'out' in x:
                            c.update(compare(x['out'], ref[x['fixture'] + ('_f16' if x.get('f16') else '')]))
                        elif 'error' in x:
                            c.update(error=x['error'], **{'pass': False})
                        else:
                            c['skipped'] = x.get('skipped')
                        out.append(c)
                    for name, x in (checks.get('ew') or {}).items():
                        out.append({'kernel': name, **compare(x, ref[name])})
                    report['checks'] = out
                    for c in out:
                        res = (f"rel err {c['rel_err']:.2e} {'PASS' if c['pass'] else 'FAIL'}" if 'rel_err' in c else
                               f"ERROR {c['error'][:300]}" if 'error' in c else f"skipped: {c['skipped']}")
                        print(f"check {c['kernel']:12} {c.get('fixture', ''):12} {json.dumps(c.get('cfg', ''))[:60]:60} {res}", flush=True)
                if thermal:
                    thermal.close()
                    report['thermal'] = thermal.rows
                    b = r.get('bench') or {}
                    for x in [*b.get('matmul', []), *b.get('q6k', []), *b.get('warm', []), b.get('attention'), *b.get('attention_kernels', []), b.get('copy'), r.get('upload')]:
                        if x and x.get('at'):
                            x['card'] = thermal.over(x['at'])
                    for x in [*b.get('warm', []), *b.get('matmul', []), *b.get('q6k', []), b.get('attention'), *b.get('attention_kernels', []), b.get('copy'), r.get('upload')]:
                        if x and x.get('card'):
                            c = x['card']
                            print(f"{json.dumps({k: v for k, v in x.items() if k in ('kernel', 'type', 'cfg', 'tflops', 'gbps', 'S', 'Sq')})[:110]:110} at {c['temp_c']:.0f} C, "
                                  f"SM {c['sm_mhz']:.0f} MHz, {c['power_w']:.0f} W, util {c['util']:.0f}%", flush=True)
                blk = r.get('block')
                if blk:
                    if thermal:
                        for x in blk['stages']:
                            x['card'] = thermal.over(x['at'])
                        blk['card'] = thermal.over(blk['block_at'])
                    for x in blk['stages']:
                        c = x.get('card') or {}
                        print(f"  {x['group']:9} {x['name']:26} {x['ms']:9.1f} ms" + (f"  {x['tflops']:.3f} TFLOPS" if 'tflops' in x else '') +
                              (f"  ({c['temp_c']:.0f} C, {c['sm_mhz']:.0f} MHz, {c['power_w']:.0f} W)" if c else ''), flush=True)
                    report['block_step'] = block_step(blk)
                    print('step from the block:', json.dumps(report['block_step']), flush=True)
                report['projection'] = project(r, report.get('checks', []))
                if a.small:
                    report['dry_run'] = 'small sizes: the projection only exercises the code, its numbers mean nothing'
        finally:
            srv.shutdown()
            if a.backend == 'gpu':
                report['nvidia_after'] = nvidia_state()
    RESULTS.mkdir(exist_ok=True)
    out = Path(a.out) if a.out else RESULTS / f"probe-{a.backend}-{a.mode}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1))
    print('wrote', out, flush=True)
    ok = 'error' not in report and all(c.get('pass', True) for c in report.get('checks', []))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
