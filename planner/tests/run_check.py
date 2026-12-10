#!/usr/bin/env python3
"""Phase 9 in headless Chrome: the run's loop (web/run/) on the platform's OPFS project store, the stub video model
drawing on WebGPU through SwiftShader (the CPU), to the coverage stop, the page reloaded mid-run several times.

    run_check.py WASM [--lattice 300] [--reloads 25,70,130] [--fail '[[5,3]]'] [--out FILE] [--chrome PATH]

WASM: the planner built for wasm32 (cargo build --release --target wasm32-unknown-unknown --lib). Serves the
splatweave folder on 127.0.0.1 (WASM at /planner/run.wasm). Machine rules: waits for MemAvailable >= 4 GB; one
headless Chrome on a fresh temporary profile, closed and removed at the end; Vulkan and EGL limited to the CPU drivers
and WebGPU on SwiftShader (nothing on the NVIDIA card). The caller holds the browser lock.

Passes when: the run stops on coverage; every reload reopens the project with its committed events (a torn line cut);
the adapter is SwiftShader; the GPU's pictures agree with the CPU's (outline overlap); no page or console error.
"""
import argparse
import functools
import http.server
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # splatweave/
QUIET = ['--no-first-run', '--no-default-browser-check', '--disable-component-update', '--disable-sync', '--no-pings',
         '--disable-domain-reliability', '--disable-client-side-phishing-detection', '--safebrowsing-disable-auto-update']
SWIFTSHADER = ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader', '--use-angle=swiftshader']
LVP_ICD = '/usr/share/vulkan/icd.d/lvp_icd.json'
MESA_EGL = '/usr/share/glvnd/egl_vendor.d/50_mesa.json'
TYPES = {'.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.json': 'application/json'}


def mem_gb():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable'):
            return int(line.split()[1]) / 1048576
    return 0.


def wait_memory(need=4., limit_s=900):
    t0 = time.time()
    while mem_gb() < need:
        if time.time() - t0 > limit_s:
            sys.exit(f'MemAvailable {mem_gb():.1f} GB < {need} GB for {limit_s} s: not starting')
        time.sleep(10)


class Handler(http.server.SimpleHTTPRequestHandler):
    wasm = None

    def log_message(self, *a):
        pass

    def guess_type(self, path):
        return TYPES.get(Path(path).suffix, super().guess_type(path))

    def do_GET(self):
        if self.path.split('?')[0] == '/planner/run.wasm':
            b = Path(self.wasm).read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'application/wasm')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        super().do_GET()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wasm')
    ap.add_argument('--lattice', type=int, default=300)
    ap.add_argument('--reloads', default='25,70,130')
    ap.add_argument('--fail', default='[[5,3]]')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--timeout', type=int, default=1500)
    ap.add_argument('--chrome', default='/usr/bin/google-chrome')
    ap.add_argument('--out')
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright
    wait_memory()
    Handler.wasm = str(Path(a.wasm).resolve())
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=str(ROOT)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    project = f'stub-run-{a.seed}-{int(time.time())}'
    url = f'http://127.0.0.1:{port}/planner/web/run/?project={project}&lattice={a.lattice}&seed={a.seed}&fail={a.fail}'
    env = dict(os.environ, VK_ICD_FILENAMES=LVP_ICD, VK_DRIVER_FILES=LVP_ICD, __EGL_VENDOR_LIBRARY_FILENAMES=MESA_EGL)
    reloads = [int(x) for x in a.reloads.split(',') if x]
    errors, opens, logs, t0 = [], [], [], time.time()
    report = {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'url': url.replace(str(port), 'PORT'), 'reloads_at': reloads}
    with sync_playwright() as p, tempfile.TemporaryDirectory(prefix='sw-run-profile-') as profile:
        browser = p.chromium.launch_persistent_context(profile, executable_path=a.chrome, headless=True, args=SWIFTSHADER + QUIET, env=env)
        try:
            page = browser.pages[0] if browser.pages else browser.new_page()
            page.on('console', lambda m: errors.append(f'console {m.type}: {m.text}') if m.type == 'error' else None)
            page.on('pageerror', lambda e: errors.append(f'page error: {e}'))
            page.goto(url)
            res, done_reloads = None, []
            while time.time() - t0 < a.timeout:
                r = page.evaluate('window.__run && {state: __run.state, events: __run.events, opens: __run.opens, log: __run.log, result: __run.result}')
                if r and r['state'] in ('done', 'error'):
                    opens += r['opens']
                    logs += r['log']
                    res = r
                    break
                if r and reloads and r['events'] >= reloads[0]:
                    opens += r['opens']
                    logs += r['log']
                    done_reloads.append(r['events'])
                    reloads.pop(0)
                    page.reload()
                    continue
                time.sleep(0.5)
        finally:
            browser.close()
    srv.shutdown()
    report.update(seconds=round(time.time() - t0, 1), reloaded_at=done_reloads, opens=opens, result=res and res['result'], log=logs, errors=errors)
    out = res and res['result'] or {}
    agree = out.get('agree') or []
    report['agree'] = {'pictures': len(agree), 'min': min(agree, default=None), 'mean': sum(agree) / len(agree) if agree else None}
    adapter = opens[0]['adapter'] if opens else {}
    checks = {
        'finished': bool(res) and res['state'] == 'done',
        'coverage stop': str(out.get('stopped', '')).startswith('coverage'),
        'reloads reopened the run': len(done_reloads) >= 3 and all(o['events'] > 0 for o in opens[1:]) and len(opens) == len(done_reloads) + 1,
        'paused and resumed': any(isinstance(x, dict) and x.get('kind') == 'paused' for x in logs) or a.fail == '[]',
        'SwiftShader': 'swiftshader' in json.dumps(adapter).lower(),
        'GPU and CPU pictures agree': bool(agree) and min(agree) >= 0.95,
        'no errors': not errors,
    }
    report['checks'] = checks
    text = json.dumps(report, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(json.dumps({k: report[k] for k in ('seconds', 'reloaded_at', 'agree', 'checks')}, indent=1))
    print('opens:', [(o['events'], o['replayed'], o['torn']) for o in opens], 'adapter:', adapter)
    print('stop:', out.get('stopped'), 'coverage', out.get('coverage'), 'clips', out.get('clips'), 'events', out.get('events'))
    if errors or logs:
        print('log/errors:', logs, errors[:5])
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == '__main__':
    main()
