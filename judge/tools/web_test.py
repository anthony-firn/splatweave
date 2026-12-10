#!/usr/bin/env python3
"""Phase 5 test (logic half): the judge's networks run by web/nn.js in headless Chrome on SwiftShader WebGPU (the
CPU), against the goldens of nets/goldens.py.

  tools/web_test.py [MODEL ...]      folders under WORK/nets (default: every folder there), e.g. dinov2-112x112

  tools/web_test.py --backend gpu --repeat 5 MODEL ...
                                     the NVIDIA card, through the GPU queue (tmp/gq ...): Chrome for Testing 156 with the
                                     platform lane's flags and Vulkan on the NVIDIA driver only (stable 151 headless shows
                                     no NVIDIA adapter here); first and warm times, the card sampled every second

Pass marks (plan, phase 5): mask IoU >= .995 (u2net), feature cosine >= .999 (dinov2), depth r >= .999, LPIPS within
1e-3, op graphs within 1e-4: against the goldens, and on the GPU also against SwiftShader's outputs of the same graph
(saved under WORK/web-out/). Machine rules: one headless Chrome with a temporary profile; the server binds 127.0.0.1
only. SwiftShader (Mesa's CPU Vulkan, the card untouched) waits for 4 GB available and the browser lock. The GPU run
never holds the GPU while waiting: it exits 75 (gives way) at the start when c5 wants the GPU (gpu.want), when under
4 GB is available or the browser lock is held, and between networks when gpu.want appears."""
import argparse
import base64
import contextlib
import functools
import http.server
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from swjudge import features as FE  # noqa: E402
from swjudge import machine as M  # noqa: E402

WEB = HERE / 'web'
# as platform/tools/probe_run.py (phase 0): SwiftShader WebGPU, a browser that does not call home
FLAGS = ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader', '--use-angle=swiftshader',
         '--no-first-run', '--no-default-browser-check', '--disable-component-update', '--disable-sync', '--no-pings',
         '--disable-domain-reliability', '--disable-client-side-phishing-detection', '--safebrowsing-disable-auto-update']
ENV = {'VK_ICD_FILENAMES': '/usr/share/vulkan/icd.d/lvp_icd.json', 'VK_DRIVER_FILES': '/usr/share/vulkan/icd.d/lvp_icd.json',
       '__EGL_VENDOR_LIBRARY_FILENAMES': '/usr/share/glvnd/egl_vendor.d/50_mesa.json'}
QUIET = FLAGS[4:]
NV_ICD = '/usr/share/vulkan/icd.d/nvidia_icd.json'
CFT = Path.home() / '.cache/ms-playwright/chromium-1248/chrome-linux64/chrome'  # Chrome for Testing 156
# the platform lane's recipe (platform/NOTES.md): its flags, Vulkan limited to the NVIDIA driver, vulkaninfo just before
# Chrome starts, the adapter asked for up to 4 times 3 s apart (web/test.js), nothing timed on another adapter
NV_FLAGS = ['--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1', '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--disable-vulkan-surface',
            '--ignore-gpu-blocklist', '--use-webgpu-power-preference=default-high-performance', '--enable-logging=stderr', '--v=0'] + QUIET
# (2026-12-08: the platform and camera lanes reached the card with these, vulkaninfo run first; without the logging
# flags and vulkaninfo, CfT 156 showed no adapter at 07:09 and 07:40. Which of the two matters is the platform lane's question.)
NV_ENV = {'VK_ICD_FILENAMES': NV_ICD, 'VK_DRIVER_FILES': NV_ICD}
GIVE_WAY = 75
TMP = Path(os.environ.get('SW_TMP', '/tmp/splatweave'))


def c5_wants_gpu():
    """gq's rule: a trial window, or c5's gpu.want younger than two hours"""
    w = TMP / 'gpu.want'
    return (TMP / 'gguide.window').exists() or (w.exists() and time.time() - w.stat().st_mtime < 7200)


def give_way():
    if c5_wants_gpu():
        print('c5 wants the GPU: giving way (exit 75)', flush=True)
        sys.exit(75)


class Card:
    """the card's state every second (nvidia-smi queries only), kept with the timings"""
    Q = 'temperature.gpu,clocks.sm,clocks.mem,clocks.max.sm,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active'
    K = ['temp_c', 'sm_mhz', 'mem_mhz', 'max_sm_mhz', 'power_w', 'util', 'mem_mb', 'throttle']

    def __init__(self):
        self.rows, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    @classmethod
    def sample(cls):
        import subprocess
        v = subprocess.run(['nvidia-smi', f'--query-gpu={cls.Q}', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout.strip().split(', ')
        num = lambda x: float(x) if x.replace('.', '', 1).isdigit() else x  # noqa: E731
        return {'t': time.time(), **dict(zip(cls.K, map(num, v)))}

    def run(self):
        while not self.stop.is_set():
            try:
                self.rows.append(self.sample())
            except Exception:  # noqa: BLE001
                pass
            self.stop.wait(1)

    def window(self, t0, t1, base_mb):
        r = [x for x in self.rows if t0 <= x['t'] <= t1 + 1.5 and isinstance(x.get('mem_mb'), float)]
        if not r:
            return {}
        return {'card_peak_mb': round(max(x['mem_mb'] for x in r) - base_mb), 'temp_c': [min(x['temp_c'] for x in r), max(x['temp_c'] for x in r)],
                'sm_mhz_median': float(np.median([x['sm_mhz'] for x in r])), 'max_sm_mhz': r[0]['max_sm_mhz'],
                'power_w_max': max(x['power_w'] for x in r), 'throttle': sorted({str(x['throttle']) for x in r})}

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(5)


def gpu_page_summary(browser):
    """chrome://gpu's WebGPU and Vulkan lines, for a failed try"""
    pg = browser.new_page()
    try:
        pg.goto('chrome://gpu')
        time.sleep(2)
        t = pg.evaluate("(() => { const v = document.querySelector('info-view'); return (v && v.shadowRoot ? v.shadowRoot.innerText : document.body.innerText) || ''; })()")
    except Exception as e:  # noqa: BLE001
        t = f'chrome://gpu unreadable: {e}'
    finally:
        pg.close()
    keep = [ln for ln in t.splitlines() if any(k in ln.lower() for k in ('webgpu', 'vulkan', 'gpu0', 'gpu1', 'nvidia', 'dawn', 'disabled', 'angle'))]
    return keep[:40]


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, nets=None, **k):
        self.nets = nets
        super().__init__(*a, directory=str(WEB), **k)

    def translate_path(self, path):
        p = path.split('?', 1)[0]
        if p.startswith('/nets/'):
            parts = p[len('/nets/'):].split('/')
            if len(parts) == 2 and (self.nets / parts[0]).is_dir() and '..' not in parts:
                return str(self.nets / parts[0] / Path(parts[1]).name)
            return str(self.nets / 'missing')
        return super().translate_path(path)

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def log_message(self, *a):
        pass


def outputs(out):
    return {n: np.frombuffer(base64.b64decode(v), np.float32) for n, v in out.items()}


def metric(model, got_out, folder, ref=None):
    """got_out: {name: float32 array}; against the goldens, or ref ({name: array}, e.g. SwiftShader's) -> (numbers, pass)"""
    g = json.loads((folder / 'graph.json').read_text())
    res = {}
    for n in g['outputs']:
        got = got_out[n].astype(np.float64)
        want = ref[n].astype(np.float64) if ref is not None else np.fromfile(folder / f'golden-{n}.bin', '<f8')
        res[n] = (got, want)
    o0 = g['outputs'][0]
    got, want = res[o0]
    m = {'max_abs': float(np.abs(got - want).max()), 'max_ref': float(np.abs(want).max())}
    if model.startswith('u2net'):
        n01 = lambda a: (a - a.min()) / max(a.max() - a.min(), 1e-12)  # noqa: E731 (rembg's normalisation, then > .5)
        a, b = n01(got) > .5, n01(want) > .5
        m['mask_iou'] = float((a & b).sum() / max((a | b).sum(), 1))
        ok = m['mask_iou'] >= .995
    elif model.startswith('dinov2'):
        m['feature_cos'] = float(got @ want / (np.linalg.norm(got) * np.linalg.norm(want)))
        tg, tw = (x.reshape(-1, 384) for x in res[g['outputs'][1]])
        m['token_cos_min'] = float(((tg * tw).sum(1) / (np.linalg.norm(tg, axis=1) * np.linalg.norm(tw, axis=1))).min())
        ok = m['feature_cos'] >= .999
    elif model.startswith('depth'):
        m['r'] = float(np.corrcoef(got, want)[0, 1])
        ok = m['r'] >= .999
    elif model.startswith('lpips'):
        m['lpips'], m['golden'] = float(got[0]), float(want[0])
        ok = abs(got[0] - want[0]) <= 1e-3
    else:  # every output within 1e-4 of its scale
        errs = {n: float(np.abs(gv - wv).max() / max(np.abs(wv).max(), 1.)) for n, (gv, wv) in res.items()}
        m['worst_rel'] = max(errs.values())
        m['worst'] = max(errs, key=errs.get)
        ok = m['worst_rel'] <= 1e-4
    return m, bool(ok)


def gpu_start(log):
    """the GPU run's entry: give way unless c5 leaves the GPU, 4 GB are available and the browser lock is free -> lock file"""
    import fcntl
    give_way()
    if M.mem_gb() < 4:
        log(f'under 4 GB available ({M.mem_gb():.1f}): giving way (exit 75)')
        sys.exit(GIVE_WAY)
    f = open(M.BROWSER_LOCK, 'a')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log('browser lock held: giving way (exit 75)')
        sys.exit(GIVE_WAY)
    import subprocess
    v = subprocess.run(['vulkaninfo', '--summary'], capture_output=True, text=True, timeout=60, env={**os.environ, **NV_ENV}).stdout
    log('vulkaninfo: ' + '; '.join(ln.strip() for ln in v.splitlines() if 'deviceName' in ln or 'driverInfo' in ln))
    return f


def run_model(browser, base, model, repeat, timeout):
    page = browser.new_page()
    t0 = time.time()
    page.goto(f'{base}?model={model}&repeat={repeat}')
    while time.time() - t0 < timeout:
        if page.evaluate('window.__t ? window.__t.state : "loading"') in ('done', 'error'):
            break
        time.sleep(.5)
    r = page.evaluate('window.__t ? {state: window.__t.state, log: window.__t.log, result: window.__t.result} : null')
    page.close()
    return r, t0, time.time()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('models', nargs='*')
    ap.add_argument('--backend', choices=['swiftshader', 'gpu'], default='swiftshader')
    ap.add_argument('--chrome', help='default: /usr/bin/google-chrome (swiftshader), Chrome for Testing 156 (gpu)')
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--timeout', type=int, default=1800)
    a = ap.parse_args()
    gpu = a.backend == 'gpu'
    chrome = a.chrome or str(CFT if gpu else '/usr/bin/google-chrome')
    nets = FE.work() / 'nets'
    saved = FE.work() / 'web-out'
    models = a.models or sorted(p.name for p in nets.iterdir() if (p / 'graph.json').exists())
    log = lambda m: print(m, flush=True)  # noqa: E731
    lock = gpu_start(log) if gpu else None
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, nets=nets))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}/test.html'
    results, report = [], {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'backend': a.backend, 'chrome': chrome}
    from playwright.sync_api import sync_playwright
    import os
    guard = contextlib.nullcontext() if gpu else M.heavy(M.BROWSER_LOCK, log=log)
    card = Card() if gpu else contextlib.nullcontext()
    with guard, card, sync_playwright() as pw, tempfile.TemporaryDirectory(prefix='sw-judge-profile-') as profile:
        if gpu:
            report['card_before'] = Card.sample()
            log(f"card before: {report['card_before']}")
        browser = pw.chromium.launch_persistent_context(profile, executable_path=chrome, headless=True, args=NV_FLAGS if gpu else FLAGS,
                                                        env={**os.environ, **(NV_ENV if gpu else ENV)})
        try:
            pg = browser.new_page()
            pg.goto(f'{base}?info=1')
            t0 = time.time()
            while time.time() - t0 < 60 and pg.evaluate('window.__t ? window.__t.state : "loading"') not in ('done', 'error'):
                time.sleep(.5)
            info = pg.evaluate('window.__t && window.__t.result') or {}
            pg.close()
            report['adapter'] = info.get('adapter')
            log(f"adapter: {json.dumps(info)}")
            if gpu and 'nvidia' not in json.dumps(info.get('adapter') or {}).lower():
                report['error'] = 'the adapter is not the NVIDIA card'
                report['chrome_gpu'] = gpu_page_summary(browser)
                models = []
            for model in models:
                if gpu:
                    give_way()
                r, t0, t1 = run_model(browser, base, model, a.repeat, a.timeout)
                row = {'model': model, 'wall_s': round(t1 - t0, 1)}
                if not r or r['state'] != 'done':
                    row.update(state=r['state'] if r else 'timeout', error=(r or {}).get('result', {}).get('error') if r else None, log=(r or {}).get('log'), **{'pass': False})
                else:
                    got = outputs(r['result']['out'])
                    m, ok = metric(model, got, nets / model)
                    meta = json.loads((nets / model / 'meta.json').read_text())
                    ms = r['result']['ms']
                    row.update(m, ms=[round(x, 1) for x in ms], first_ms=round(ms[0], 1), warm_ms=round(float(np.median(ms[1:])), 1) if len(ms) > 1 else None,
                               activation_mb=r['result'].get('activation_mb'), ops=meta['ops'], gmacs=round(meta['macs'] / 1e9, 2),
                               gpu_errors=[x for x in r['log'] if x.startswith('gpu error')])
                    row['adapter'] = r['result'].get('adapter')
                    ok = ok and not row['gpu_errors']
                    if gpu and 'nvidia' not in json.dumps(row['adapter'] or {}).lower():
                        row['error'], ok = 'not timed on the NVIDIA card', False
                    out_dir = saved / a.backend / model
                    out_dir.mkdir(parents=True, exist_ok=True)
                    for n, v in got.items():
                        v.tofile(out_dir / f'{n}.f32')
                    sw = saved / 'swiftshader' / model
                    if gpu and sw.is_dir():
                        ref = {n: np.fromfile(sw / f'{n}.f32', '<f4') for n in got}
                        pm, pok = metric(model, got, nets / model, ref)
                        row['vs_swiftshader'] = {**pm, 'pass': pok}
                        ok = ok and pok
                    if gpu:
                        row.update(card.window(t0, t1, report['card_before']['mem_mb']))
                    row['pass'] = bool(ok)
                log(json.dumps(row))
                results.append(row)
        finally:
            browser.close()
    srv.shutdown()
    if lock:
        lock.close()
    if gpu:
        report['card_after'] = Card.sample()
        report['card_samples'] = card.rows
        log(f"card after: {report['card_after']}")
    report['results'] = results
    (FE.work() / f"web-test{'-gpu' if gpu else ''}.json").write_text(json.dumps(report, indent=1))
    good = bool(results) and all(r['pass'] for r in results)
    log(f"{'PASS' if good else 'FAIL'} ({sum(r['pass'] for r in results)}/{len(results)})")
    sys.exit(0 if good else 1)


if __name__ == '__main__':
    main()
