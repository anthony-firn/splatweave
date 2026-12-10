#!/usr/bin/env python3
"""Headless Chrome checks of the viewer, under the website's real Content-Security-Policy.

    python3 test_browser.py --site SITE [--shots DIR] [--large N] [--media]

SITE is a checkout of the website with the viewer copied in: its public/play/splatweave/viewer/ must match web/.
1. Geometry: the picture of one Gaussian has the center and spread that the projection (EWA, as in gsplat) computed
   here predicts, for a centered and an off-center, tilted camera.
2. Shading: direction-dependent color at a Gaussian's center against gsplat's degree 1-3 formulas, written out here.
3. Limits: the page's own worker, told the device's textures are tiny, refuses a file that does not fit and drops
   only the direction-dependent color when that alone does not fit.
4. Pages: the viewer at desktop and phone sizes, first with the most specific _headers block, then with every
   matching block at once (in case the CDN merges them). Every sample; a PLY with degree-3 color through the file
   picker; a .splat dropped on the page; a file that is not Gaussians; turning, zooming, the up axis and the color
   switch; and a .ply downloaded from the in-browser trainer after 300 steps of training. Then the landing and project
   pages. No console errors or failed requests, and no "car" in any of them.
5. --large N: a PLY of about N Gaussians with degree-3 color, opened through the file picker: time to read it, time
   to sort it, time to the first picture (on the CPU here, so slower than on any graphics card) and the browser's
   peak memory.
--media writes the landing page's screenshot of the viewer to SITE/public/assets/media/splatweave-viewer.webp and
records its SHA-256 and source in SITE/tools/splatweave_media.json (check_site.py refuses unlisted media).
Chrome draws with SwiftShader on the CPU; the GPU is never used. Test files go to a temporary folder.
"""
import argparse
import base64
import filecmp
import functools
import hashlib
import http.server
import io
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
CHROME_ARGS = ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-gpu-sandbox']
TRUNCATED = 0.9494  # variance of a 2D Gaussian cut at 3 standard deviations (Mahalanobis), relative to the uncut one
BACKGROUND = np.array([222, 224, 230])  # the viewer's background, 0.87 0.88 0.90
WEB = ['index.html', 'viewer.js', 'render.js', 'formats.js', 'procedural.js', 'worker.js', 'viewer.css']
failures = []


def check(ok, message):
    print(('ok    ' if ok else 'FAIL  ') + message)
    if not ok:
        failures.append(message)


def header_blocks(text):
    blocks, pattern = [], None
    for line in text.splitlines():
        if not line.strip():
            pattern = None
        elif not line.startswith((' ', '\t')):
            pattern = line.strip(); blocks.append((pattern, []))
        elif pattern:
            name, value = line.strip().split(':', 1)
            blocks[-1][1].append((name.strip(), value.strip()))
    return blocks


def headers_for(blocks, path, merged):
    found = [(p, h) for p, h in blocks if re.fullmatch(re.escape(p).replace(r'\*', '.*'), path)]
    found.sort(key=lambda b: len(b[0]))
    if merged:
        return [kv for _, h in found for kv in h]
    out = {}
    for _, h in found:
        out.update(dict(h))
    return list(out.items())


@contextmanager
def server(site, merged):
    """A local server on a free port for the harness (/harness/), the viewer's code (/web/) and the site; every
    response carries the site's _headers (the harness and code as if they were under /play/splatweave/)."""
    blocks = header_blocks((site / 'public/_headers').read_text())
    roots = {'/harness/': HERE / 'tests', '/web/': HERE / 'web'}

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def translate_path(self, path):
            clean = path.split('?', 1)[0]
            for prefix, folder in roots.items():
                if clean.startswith(prefix):
                    return str(folder / clean[len(prefix):])
            return super().translate_path(path)

        def end_headers(self):
            path = self.path.split('?', 1)[0]
            scoped = '/play/splatweave/x' if path.startswith(('/harness/', '/web/')) else path
            for name, value in headers_for(blocks, scoped, merged):
                self.send_header(name, value)
            super().end_headers()

    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=str(site / 'public')))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{httpd.server_port}'
    finally:
        httpd.shutdown(); httpd.server_close(); thread.join()


def wait_until(page, expression, timeout=30000):
    """Poll an expression from outside the page. (Playwright's wait_for_function evaluates its predicate with eval
    inside the page, which the page's Content Security Policy rightly refuses.)"""
    deadline = time.monotonic() + timeout / 1000
    while not page.evaluate(expression):
        if time.monotonic() > deadline:
            raise TimeoutError(f'waited {timeout / 1000:.0f} s for {expression}')
        page.wait_for_timeout(100)


def watch(page, problems=None):
    problems = [] if problems is None else problems
    page.on('console', lambda m: problems.append(f'console {m.type}: {m.text}') if m.type in ('error', 'warning') else None)
    page.on('pageerror', lambda e: problems.append(f'page error: {e}'))
    page.on('requestfailed', lambda r: problems.append(f'request failed: {r.url} {r.failure}'))
    page.on('response', lambda r: problems.append(f'HTTP {r.status}: {r.url}') if r.status >= 400 else None)
    return problems


# ---- 1, 2. geometry and shading ----

def expected(mean, cov, cam):
    d = np.array(mean) - cam['eye']
    x, y, z = d @ cam['right'], d @ cam['down'], d @ cam['forward']
    tx, ty = x / z, y / z
    J = np.stack([(cam['right'] - cam['forward'] * tx) * cam['fx'] / z, (cam['down'] - cam['forward'] * ty) * cam['fy'] / z])
    S0 = J @ np.array(cov) @ J.T
    S = S0 + 0.3 * np.eye(2)
    return np.array([cam['fx'] * tx + cam['cx'], cam['fy'] * ty + cam['cy']]), S, np.sqrt(np.linalg.det(S0))


def rotation(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    return (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))


def geometry(page):
    R = rotation(0.4, -0.7, 1.1)
    cov = (R * np.array([0.06, 0.025, 0.008]) ** 2) @ R.T
    tilt = rotation(0.15, -0.25, 0.08)
    cases = {
        'centered camera': dict(eye=np.array([0., 0., 5.]), right=np.array([1., 0., 0.]), down=np.array([0., -1., 0.]),
                                forward=np.array([0., 0., -1.]), fx=300., fy=300., cx=160., cy=90., mean=[0.3, -0.2, 0.5]),
        'tilted, off-center lens': dict(eye=None, right=tilt[:, 0], down=tilt[:, 1], forward=None, fx=280., fy=262., cx=151.3, cy=96.7, mean=[0.1, 0.5, 0.2]),
    }
    for name, c in cases.items():
        if c['forward'] is None:  # a right-handed basis (right x down = forward), looking at the mean from 4.6 away
            c['forward'] = np.cross(c['right'], c['down'])
            c['eye'] = np.array(c['mean']) - 4.6 * c['forward'] + 0.2 * c['right']
        cam = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items() if k != 'mean'}
        got = page.evaluate('a => window.harness.geometry(a)', dict(mean=c['mean'], cov=cov.tolist(), camera=cam, width=320, height=180, opacity=0.9))
        mu, S, area = expected(c['mean'], cov, {k: np.asarray(v) if isinstance(v, list) else v for k, v in cam.items()})
        err_mean = float(np.abs(np.array(got['mean']) - mu).max())
        err_cov = float(np.linalg.norm(np.array(got['cov']) - TRUNCATED * S) / np.linalg.norm(TRUNCATED * S))
        mass = 0.9 * 2 * np.pi * area * (1 - np.exp(-4.5))  # opacity scaled by the blur's widening, as gsplat's antialiased mode
        err_mass = abs(got['mass'] - mass) / mass
        check(err_mean < 0.05 and err_cov < 0.02 and err_mass < 0.02,
              f'geometry, {name}: center off by {err_mean:.3f} px, spread by {err_cov:.2%}, total by {err_mass:.2%} '
              f'(expected center {mu.round(2).tolist()}, spread {np.sqrt(np.linalg.eigvalsh(S)).round(2).tolist()} px)')


def sh_basis(d):
    """gsplat's degree 1-3 bases (cuda/_torch_impl.py, _eval_sh_bases_fast) at unit direction d, written out here
    independently of the shader."""
    x, y, z = d
    z2, c1, s1 = z * z, x * x - y * y, 2 * x * y
    c2, s2 = x * c1 - y * s1, x * s1 + y * c1
    t = -2.285228997322329 * z2 + 0.4570457994644658
    return np.array([-0.48860251190292 * y, 0.48860251190292 * z, -0.48860251190292 * x,
                     0.5462742152960395 * s1, -1.092548430592079 * z * y, 0.9461746957575601 * z2 - 0.3153915652525201,
                     -1.092548430592079 * z * x, 0.5462742152960395 * c1,
                     -0.5900435899266435 * s2, 1.445305721320277 * z * s1, t * y, z * (1.865881662950577 * z2 - 1.119528997770346),
                     t * x, 1.445305721320277 * z * c1, -0.5900435899266435 * c2])


def shading(page):
    rng = np.random.default_rng(3)
    for k in range(4):
        coef = rng.normal(0, 0.15, (15, 3))
        base = rng.uniform(0.3, 0.7, 3)
        R = rotation(*rng.uniform(-0.6, 0.6, 3))
        mean = rng.uniform(-0.5, 0.5, 3)
        eye = mean - 4.0 * R[:, 2]
        cam = dict(eye=eye.tolist(), right=R[:, 0].tolist(), down=R[:, 1].tolist(), forward=R[:, 2].tolist(), fx=300., fy=300., cx=160.5, cy=90.5)
        got = np.array(page.evaluate('a => window.harness.shading(a)', dict(mean=mean.tolist(), base=base.tolist(), coefficients=coef.reshape(-1).tolist(), camera=cam, width=320, height=180)))
        want = np.clip(base + sh_basis(R[:, 2]) @ coef, 0, None) * 0.999 * 255  # (direction from the eye to the mean: the camera's forward)
        err = float(np.abs(got - np.clip(want, 0, 255)).max())
        check(err <= 2, f'shading {k + 1}: direction-dependent color at the center {got.tolist()} against gsplat\'s formula {np.round(want).tolist()} (off by {err:.1f}/255)')


# ---- 3. limits ----

LIMITS_JS = """async ({ name, b64, maxTexture }) => {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const worker = new Worker('/web/worker.js', { type: 'module' });
  const reply = await new Promise((resolve) => { worker.onmessage = (e) => resolve(e.data); worker.postMessage({ type: 'open', file: new File([bytes], name), maxTexture }); });
  worker.terminate();
  return { type: reply.type, message: reply.message, count: reply.count, degree: reply.degree, sh: Boolean(reply.sh), colorDropped: reply.colorDropped };
}"""


def limits(page, files):
    b64 = base64.b64encode((files / 'mug-sh3.ply').read_bytes()).decode()
    count = int(re.search(rb'element vertex (\d+)', (files / 'mug-sh3.ply').read_bytes()[:400]).group(1))
    r = page.evaluate(LIMITS_JS, dict(name='mug-sh3.ply', b64=b64, maxTexture=64))  # room for 32,768 Gaussians
    check(r['type'] == 'error' and 'this device can draw 32,768' in (r['message'] or ''), f'limits: a {count:,}-Gaussian file on a device with 64-texel textures is refused before it is read: "{r["message"]}"')
    r = page.evaluate(LIMITS_JS, dict(name='mug-sh3.ply', b64=b64, maxTexture=200))  # 102,400 Gaussians, 51,200 with color
    check(r['type'] == 'loaded' and r['count'] == count and not r['sh'] and r['colorDropped'],
          f'limits: with 200-texel textures the same file loads with base color only ({r.get("count")} Gaussians, color dropped: {r.get("colorDropped")})')


# ---- 4. pages ----

def drawn_share(png):
    x = np.asarray(Image.open(io.BytesIO(png)).convert('RGB'), np.int32)
    return float((np.abs(x - BACKGROUND).max(-1) > 30).mean())


def state(page):
    return page.evaluate('({ ...document.documentElement.dataset })')


def wait_loaded(page, timeout=120000):
    wait_until(page, "['drawn', 'error'].includes(document.documentElement.dataset.swState)", timeout=timeout)
    page.wait_for_timeout(250)
    return state(page)


def wait_sorted(page, before, timeout=60000):
    wait_until(page, f'Number(document.documentElement.dataset.swSorts || 0) > {before}', timeout=timeout)
    page.wait_for_timeout(250)


def sorts(page):
    return int(page.evaluate('Number(document.documentElement.dataset.swSorts || 0)'))


DROP_JS = """({ name, b64 }) => {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)), data = new DataTransfer();
  data.items.add(new File([bytes], name));
  document.getElementById('stage').dispatchEvent(new DragEvent('drop', { dataTransfer: data, bubbles: true, cancelable: true }));
}"""


def no_car(page, label):
    text = page.inner_text('body')
    found = re.findall(r'\bcars?\b', text, flags=re.I)
    check(not found, f'{label}: the word "car" appears {len(found)} times')


def stage_shot(page, path=None):
    return page.locator('#stage').screenshot(timeout=180000, **({'path': str(path)} if path else {}))  # (frames are slow on the CPU)


def pages(base, shots, label, size, deep, files, trained=None):
    with sync_playwright() as p:
        browser = p.chromium.launch(args=CHROME_ARGS)
        ctx = browser.new_context(**size)
        page = ctx.new_page()
        problems = watch(page)
        page.goto(f'{base}/play/splatweave/viewer/', wait_until='load')
        s = wait_loaded(page, timeout=240000)
        status = page.text_content('#status')
        check(s.get('swState') == 'drawn', f'{label}: the viewer draws its first sample ({status})')
        share = drawn_share(stage_shot(page))
        check(share > 0.03, f'{label}: the sample covers {share:.1%} of the stage')
        page.screenshot(path=str(shots / f'{label}-viewer.png'), full_page=True)
        no_car(page, f'{label} viewer')
        if deep:
            for b in page.locator('#samples button').all():
                name = b.inner_text().strip()
                b.click(); s = wait_loaded(page)
                share = drawn_share(stage_shot(page, shots / f'{label}-sample-{name.lower()}.png'))
                check(s.get('swState') == 'drawn' and share > 0.03, f'{label}: sample {name}, {int(s.get("swCount", 0)):,} Gaussians read in {s.get("swReadMs")} ms, sorted in {s.get("swSortMs")} ms, {share:.1%} of the stage')
            # a PLY with degree-3 color, through the file picker
            page.set_input_files('#file', str(files / 'mug-sh3.ply'))
            s = wait_loaded(page)
            check(s.get('swState') == 'drawn' and s.get('swDegree') == '3', f'{label}: PLY through the file picker: {page.text_content("#status")}')
            on = np.asarray(Image.open(io.BytesIO(stage_shot(page))).convert('RGB'), np.int32)
            page.uncheck('#color'); page.wait_for_timeout(600)
            off = np.asarray(Image.open(io.BytesIO(stage_shot(page))).convert('RGB'), np.int32)
            page.check('#color'); page.wait_for_timeout(300)
            diff = float(np.abs(on - off).mean())
            check(diff > 0.2, f'{label}: switching off the direction-dependent color changes the picture (mean {diff:.2f}/255 per channel)')
            # turn, zoom, up axis, reset
            before = stage_shot(page); box = page.locator('#stage').bounding_box(); n = sorts(page)
            page.mouse.move(box['x'] + box['width'] * 0.5, box['y'] + box['height'] / 2); page.mouse.down()
            page.mouse.move(box['x'] + box['width'] * 0.7, box['y'] + box['height'] * 0.4, steps=5); page.mouse.up()
            wait_sorted(page, n)
            turned = stage_shot(page, shots / f'{label}-turned.png')
            check(turned != before, f'{label}: a drag turns the object and re-sorts it ({sorts(page) - n} sorts, last {state(page).get("swSortMs")} ms)')
            n = sorts(page); page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2); page.mouse.wheel(0, -400); wait_sorted(page, n)
            check(stage_shot(page) != turned, f'{label}: the wheel zooms')
            n = sorts(page); page.click('#up button:nth-child(3)'); wait_sorted(page, n)
            stage_shot(page, shots / f'{label}-up-z.png')
            check(page.get_attribute('#up button:nth-child(3)', 'aria-pressed') == 'true', f'{label}: the up axis switches to +Z')
            page.click('#up button:nth-child(1)')
            n = sorts(page); page.click('#reset'); wait_sorted(page, n)
            # a .splat dropped on the page
            page.evaluate(DROP_JS, dict(name='robot.splat', b64=base64.b64encode((files / 'robot.splat').read_bytes()).decode()))
            s = wait_loaded(page)
            share = drawn_share(stage_shot(page, shots / f'{label}-dropped-splat.png'))
            check(s.get('swState') == 'drawn' and s.get('swDegree') == '0' and share > 0.03 and page.is_disabled('#color'),
                  f'{label}: .splat dropped on the page: {page.text_content("#status")} ({share:.1%} of the stage; color switch off)')
            # the trainer's own export
            if trained:
                page.set_input_files('#file', str(trained[0]))
                s = wait_loaded(page)
                share = drawn_share(stage_shot(page, shots / f'{label}-trainer-export.png'))
                check(s.get('swState') == 'drawn' and int(s.get('swCount', 0)) == trained[1] and s.get('swDegree') == '1' and share > 0.01,
                      f'{label}: the trainer\'s .ply opens: {page.text_content("#status")} ({share:.1%} of the stage)')
            # a file that is not Gaussians
            page.set_input_files('#file', str(files / 'notes.ply'))
            s = wait_loaded(page)
            check(s.get('swState') == 'error' and 'Only binary little-endian' in page.text_content('#status'), f'{label}: a text PLY is refused: {page.text_content("#status")}')
            page.locator('#samples button').first.click(); s = wait_loaded(page)
            check(s.get('swState') == 'drawn', f'{label}: a sample opens again after the refusal')
        # (a fresh tab: on the CPU, the viewer tab can still be drawing the last frame for a while)
        page.close()
        page = ctx.new_page()
        watch(page, problems)
        for path, name in (('/play/splatweave/', 'landing'), ('/projects/splatweave/', 'project')):
            page.goto(base + path, wait_until='load')
            page.wait_for_timeout(400)
            for img in page.locator('img').all():
                img.scroll_into_view_if_needed()
            page.wait_for_timeout(300)
            broken = page.evaluate("[...document.images].filter((i) => !(i.complete && i.naturalWidth)).map((i) => i.src)")
            page.screenshot(path=str(shots / f'{label}-{name}.png'), full_page=True)
            check(page.locator('h1').count() == 1 and not broken, f'{label}: {path} loads with one h1 and every picture' + (f' (broken: {broken})' if broken else ''))
            no_car(page, f'{label} {path}')
        check(not problems, f'{label}: no console errors, failed requests or CSP reports' + ('' if not problems else ': ' + '; '.join(problems[:6])))
        browser.close()


# ---- the trainer's own export ----

def trainer_export(base, folder):
    """Train the in-browser trainer (trainer/) for a few hundred steps and download its .ply, as a visitor would."""
    with sync_playwright() as p:
        browser = p.chromium.launch(args=CHROME_ARGS)
        page = browser.new_page(viewport={'width': 1366, 'height': 900}, accept_downloads=True)
        problems = watch(page)
        page.goto(f'{base}/play/splatweave/trainer/', wait_until='load')
        wait_until(page, "!document.getElementById('go').disabled", timeout=600000)
        page.click('#go')
        wait_until(page, "Number(document.getElementById('n-step').textContent.replace(/,/g, '')) >= 300", timeout=900000)
        wait_until(page, "!document.getElementById('export').disabled", timeout=60000)
        with page.expect_download(timeout=300000) as download:
            page.click('#export')
        path = folder / download.value.suggested_filename
        download.value.save_as(path)
        browser.close()
    data = path.read_bytes()
    head = data[:data.index(b'end_header\n')].decode()
    props = [line.split()[-1] for line in head.splitlines() if line.startswith('property')]
    count = int(re.search(r'element vertex (\d+)', head).group(1))
    check(props[:9] == ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2'] and props[-8:] == ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'] and not problems,
          f'trainer: exported {path.name} after 300 steps, {count:,} Gaussians, {len(data):,} bytes, {len(props) - 17} f_rest values'
          + ('' if not problems else ' Problems: ' + '; '.join(problems[:4])))
    return path, count


# ---- 5. a large file ----

class Memory:
    """Peak proportional set size (shared pages split between processes) of every browser process this script started."""
    def __init__(self):
        self.peak = 0; self.running = True
        self.thread = threading.Thread(target=self.run, daemon=True); self.thread.start()

    def now(self):
        total = 0
        for proc in psutil.Process().children(recursive=True):
            try:
                if 'chrom' in proc.name() or 'headless' in proc.name():
                    total += proc.memory_full_info().pss
            except psutil.Error:
                pass
        return total

    def run(self):
        while self.running:
            self.peak = max(self.peak, self.now()); time.sleep(0.2)

    def stop(self):
        self.running = False; self.thread.join()


def frames(page):
    return int(page.evaluate('Number(document.documentElement.dataset.swFrames || 0)'))


def drain(page, after=None, timeout=900000):
    """Wait until the page has drawn a picture after frame number AFTER (if given) and the canvas has finished it (a
    one-pixel read stalls until then)."""
    if after is not None:
        wait_until(page, f'Number(document.documentElement.dataset.swFrames || 0) > {after}', timeout=timeout)
    page.evaluate("(() => { const g = document.getElementById('canvas').getContext('webgl2'); g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, new Uint8Array(4)); return 1; })()")


def large(base, path, shots):
    size = path.stat().st_size
    with sync_playwright() as p:
        browser = p.chromium.launch(args=CHROME_ARGS)
        page = browser.new_page(viewport={'width': 1366, 'height': 900})
        problems = watch(page)
        page.goto(f'{base}/play/splatweave/viewer/', wait_until='load')
        wait_loaded(page, timeout=240000)
        max_texture = page.evaluate("document.createElement('canvas').getContext('webgl2').getParameter(0x0D33)")
        memory = Memory(); page.wait_for_timeout(1500)
        idle = memory.peak; memory.peak = 0
        started = time.monotonic(); before = frames(page)
        page.set_input_files('#file', str(path))
        s = wait_loaded(page, timeout=900000)
        drain(page, before)  # (until the first picture of the file is drawn)
        first = time.monotonic() - started
        page.wait_for_timeout(1500)
        peak = memory.peak
        box = page.locator('#stage').bounding_box(); n = sorts(page)
        page.mouse.move(box['x'] + box['width'] * 0.5, box['y'] + box['height'] / 2); page.mouse.down()
        page.mouse.move(box['x'] + box['width'] * 0.6, box['y'] + box['height'] / 2, steps=2); page.mouse.up()
        wait_sorted(page, n, timeout=900000)
        resort = state(page).get('swSortMs')
        settled = memory.now(); memory.stop()
        problems[:] = [x for x in problems if 'GPU stall due to ReadPixels' not in x]  # (drain() reads a pixel back on purpose)
        count = int(s.get('swCount', 0))
        check(s.get('swState') == 'drawn' and not problems,
              f'large file: {count:,} Gaussians with degree-{s.get("swDegree")} color, {size:,} bytes. Read in the worker in {s.get("swReadMs")} ms; '
              f'sorted in {s.get("swSortMs")} ms, re-sorted after a turn in {resort} ms. On the CPU (SwiftShader), not a graphics card: first picture '
              f'{first:.1f} s after opening. '
              f'Browser memory {idle / 1e6:.0f} MB with the first example open, {peak / 1e6:.0f} MB at the peak, {settled / 1e6:.0f} MB once drawn. '
              f'Texture limit here {max_texture}: up to {512 * max_texture:,} Gaussians, {256 * max_texture:,} with that color.'
              + ('' if not problems else ' Problems: ' + '; '.join(problems[:4])))
        try:
            stage_shot(page, shots / 'large.png')
        except Exception as error:  # (a CPU frame of a million Gaussians can outlast Playwright's screenshot wait)
            print(f'note  no screenshot of the large file: {str(error).splitlines()[0]}')
        browser.close()


# ---- media ----

def media(base, site):
    out = site / 'public/assets/media/splatweave-viewer.webp'
    with sync_playwright() as p:
        browser = p.chromium.launch(args=CHROME_ARGS)
        page = browser.new_page(viewport={'width': 1280, 'height': 1400}, color_scheme='light')
        page.goto(f'{base}/play/splatweave/viewer/', wait_until='load')
        wait_loaded(page, timeout=240000)
        top = page.locator('.sw-open').bounding_box(); stage = page.locator('#stage').bounding_box()
        png = page.screenshot(clip=dict(x=stage['x'] - 12, y=top['y'] - 12, width=stage['width'] + 24, height=stage['y'] + stage['height'] - top['y'] + 24))
        browser.close()
    Image.open(io.BytesIO(png)).convert('RGB').save(out, quality=86, method=6)
    manifest = site / 'tools/splatweave_media.json'
    listed = json.loads(manifest.read_text()) if manifest.exists() else {}
    rel = out.relative_to(site / 'public').as_posix()
    width, height = Image.open(out).size
    listed[rel] = dict(sha256=hashlib.sha256(out.read_bytes()).hexdigest(), size=[width, height],
                       source='Screenshot of the Splatweave viewer drawing its robot example, which is built by code (viewer/web/procedural.js); made by viewer/test_browser.py --media')
    manifest.write_text(json.dumps(listed, indent=2) + '\n')
    print(f'media: {rel} {width} x {height}, {out.stat().st_size:,} bytes; listed in {manifest.name}')


def make_files(folder, large_count):
    node = lambda *a: subprocess.run(['node', str(HERE / 'tools/sample_ply.mjs'), *a, '--out', str(folder)], check=True, capture_output=True, text=True).stdout.strip()
    node('mug', '--degree', '3'); node('robot')
    data = (folder / 'robot.ply').read_bytes()  # the robot again, as .splat
    end = data.index(b'end_header\n') + 11
    names = [line.split()[-1].decode() for line in data[:end].splitlines() if line.startswith(b'property')]
    a = np.frombuffer(data[end:], '<f4').reshape(-1, len(names)); col = {k: a[:, i] for i, k in enumerate(names)}
    rec = np.zeros(len(a), dtype=[('p', '<f4', 3), ('s', '<f4', 3), ('c', 'u1', 4), ('q', 'u1', 4)])
    rec['p'] = np.stack([col['x'], col['y'], col['z']], 1); rec['s'] = np.exp(np.stack([col[f'scale_{k}'] for k in range(3)], 1))
    rgb = 0.5 + 0.28209479177387814 * np.stack([col[f'f_dc_{k}'] for k in range(3)], 1)
    rec['c'] = np.clip(np.concatenate([rgb, 1 / (1 + np.exp(-col['opacity'][:, None]))], 1) * 255, 0, 255).round()
    rec['q'] = np.clip(np.stack([col[f'rot_{k}'] for k in range(4)], 1) * 128 + 128, 0, 255).round()
    (folder / 'robot.splat').write_bytes(rec.tobytes())
    (folder / 'notes.ply').write_text('ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n')
    if large_count:
        density = int(round(9000 * large_count / 179764))  # the vehicle sample has 179,764 Gaussians at 9,000 per square unit
        print(node('vehicle', '--degree', '3', '--density', str(density)))
        return next(folder.glob('vehicle-sh3-*.ply'))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--site', required=True, type=Path)
    ap.add_argument('--shots', type=Path, default=HERE / 'tests/screenshots')
    ap.add_argument('--large', type=int, default=0, help='Gaussians in the large-file test (0: skip it)')
    ap.add_argument('--media', action='store_true')
    ap.add_argument('--skip-pages', action='store_true')
    ap.add_argument('--skip-trainer', action='store_true', help='do not train the in-browser trainer to get its .ply')
    a = ap.parse_args()
    a.shots.mkdir(parents=True, exist_ok=True)
    copy = a.site / 'public/play/splatweave/viewer'
    stale = [f for f in WEB if not (copy / f).is_file() or not filecmp.cmp(HERE / 'web' / f, copy / f, shallow=False)]
    extra = sorted(p.name for p in copy.iterdir() if p.name not in WEB)
    check(not stale and not extra, f'the site\'s viewer matches web/' + (f' (differs: {stale})' if stale else '') + (f' (extra: {extra})' if extra else ''))
    with tempfile.TemporaryDirectory() as t:
        files = Path(t)
        big = make_files(files, a.large)
        with server(a.site, merged=False) as base:
            with sync_playwright() as p:
                browser = p.chromium.launch(args=CHROME_ARGS)
                page = browser.new_page()
                problems = watch(page)
                page.goto(f'{base}/harness/harness.html')
                wait_until(page, "document.documentElement.dataset.ready === 'yes'", timeout=30000)
                renderer = page.evaluate("(() => { const g = document.createElement('canvas').getContext('webgl2'); const d = g.getExtension('WEBGL_debug_renderer_info'); return d ? g.getParameter(d.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER); })()")
                print('drawing with:', renderer)
                check('swiftshader' in renderer.lower(), 'Chrome draws on the CPU (SwiftShader), not the GPU')
                geometry(page)
                shading(page)
                limits(page, files)
                problems = [x for x in problems if 'GPU stall due to ReadPixels' not in x]  # the harness reads pixels back on purpose
                check(not problems, 'harness: no console errors' + ('' if not problems else ': ' + '; '.join(problems[:4])))
                browser.close()
            if a.media:
                media(base, a.site)
            if not a.skip_pages:
                trained = None if a.skip_trainer else trainer_export(base, files)
                pages(base, a.shots, 'desktop', dict(viewport={'width': 1366, 'height': 900}), True, files, trained)
                pages(base, a.shots, 'phone', dict(viewport={'width': 390, 'height': 844}, device_scale_factor=3, is_mobile=True, has_touch=True), False, files)
            if big:
                large(base, big, a.shots)
        if not a.skip_pages:
            with server(a.site, merged=True) as base:
                pages(base, a.shots, 'merged-csp', dict(viewport={'width': 1366, 'height': 900}), False, files)
    print(f'\n{len(failures)} failed' if failures else '\nall passed')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
