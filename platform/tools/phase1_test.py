#!/usr/bin/env python3
"""Phase 1 test: the project store and the model manager (platform/web/) in headless Chrome, with fixtures only.

  run     a stand-in run loop killed at 50 random points (renderer crashes, every tenth a SIGKILL of the whole browser,
          and once a half-written event left in the log) must end in the same state, events and files as a run
          never interrupted; a second tab on a running project is refused (Web Locks)
  get     downloads killed at random points resume with Range requests and end byte-identical: a plain file, and a
          bf16 safetensors file quantized to Q8_0 on arrival (compared with numpy's Q8_0 of the same file)
  tamper  one byte changed in transit is rejected and leaves nothing behind, also when the change comes in a resumed
          range
  rules   the licence screen comes first; a non-permissive licence, a licence not accepted, a disallowed host and a
          download larger than the quota are refused before a byte is fetched

  phase1_test.py [--seed N] [--kills 50] [--only run,get,tamper,rules] [--out FILE]

Needs web/core.wasm (core/build.sh). Machine rules: waits for MemAvailable >= 4 GB; one headless Chrome on a
temporary profile, closed and removed at the end; the server binds 127.0.0.1; nothing touches the NVIDIA card
(--disable-gpu, and Vulkan and EGL limited to the CPU drivers). The caller holds the browser lock.
"""
import argparse
import hashlib
import http.server
import json
import os
import random
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_run import QUIET, env_for, wait_memory  # noqa: E402

PLATFORM = Path(__file__).resolve().parent.parent
RESULTS = PLATFORM / 'results'
RATE = 4 << 20  # bytes a second the fixture server sends, so kills land mid-download
TYPES = {'.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.json': 'application/json'}

# ----------------------------------------------------------------------------------------------------- fixtures


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def q8_0(x):
    """numpy's ggml quantize_row_q8_0_ref: blocks of 32 -> f16 d (amax / 127), then round(x / d) halves away from 0"""
    x = np.asarray(x, np.float32).reshape(-1, 32)
    d = (np.abs(x).max(1) / np.float32(127)).astype(np.float32)
    idv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, np.float32(1)), np.float32(0)).astype(np.float32)
    v = (x * idv[:, None]).astype(np.float32).astype(np.float64)
    q = (np.sign(v) * np.floor(np.abs(v) + .5)).astype(np.int8)
    out = np.zeros((len(x), 34), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def safetensors(tensors):
    """[(name, dtype, shape, raw bytes)] -> file bytes, data in the given order, header keys in another"""
    header, off = {'__metadata__': {'format': 'pt'}}, 0
    for name, dt, shape, raw in tensors:
        header[name] = {'dtype': dt, 'shape': list(shape), 'data_offsets': [off, off + len(raw)]}
        off += len(raw)
    keys = ['__metadata__'] + sorted(k for k in header if k != '__metadata__')[::-1]
    js = json.dumps({k: header[k] for k in keys}, separators=(',', ':'))
    js += ' ' * ((8 - (8 + len(js)) % 8) % 8)
    return len(js).to_bytes(8, 'little') + js.encode() + b''.join(t[3] for t in tensors)


def q8_file(tensors, source_sha):
    """what the manager must make of safetensors(tensors): the same layout rules as web/models.js q8Layout"""
    out, data, off = {}, [], 0
    for name, dt, shape, raw in tensors:  # (already in data order)
        numel = int(np.prod(shape))
        if dt in ('BF16', 'F16') and len(shape) >= 2 and numel % 32 == 0:
            w = np.frombuffer(raw, np.uint16)
            x = (w.astype(np.uint32) << 16).view(np.float32) if dt == 'BF16' else w.view(np.float16).astype(np.float32)
            b = q8_0(x)
            out[name] = {'dtype': 'Q8_0', 'shape': list(shape), 'data_offsets': [off, off + len(b)]}
        else:
            b = raw
            out[name] = {'dtype': dt, 'shape': list(shape), 'data_offsets': [off, off + len(b)]}
        data.append(b)
        off += len(b)
    js = json.dumps({'__metadata__': {'format': 'splatweave-q8_0/1', 'source_sha256': source_sha}, **out}, separators=(',', ':'))
    js += ' ' * ((8 - (8 + len(js)) % 8) % 8)
    return len(js).to_bytes(8, 'little') + js.encode() + b''.join(data)


def make_fixtures(folder, seed):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, 24 << 20, dtype=np.uint8).tobytes()
    f32 = lambda *s: (rng.standard_normal(s) * .02).astype(np.float32)  # noqa: E731
    tensors = [
        ('blocks.0.attn.qkv.weight', 'BF16', (1536, 2048), bf16(f32(1536, 2048)).tobytes()),
        ('blocks.0.norm.weight', 'F32', (2048,), (1 + f32(2048)).tobytes()),
        ('blocks.0.ffn.up.weight', 'BF16', (4096, 1536), bf16(f32(4096, 1536)).tobytes()),
        ('blocks.0.ffn.up.bias', 'BF16', (4096,), bf16(f32(4096)).tobytes()),
        ('blocks.0.odd', 'BF16', (3, 7), bf16(f32(3, 7)).tobytes()),
        ('blocks.0.mod.weight', 'F16', (64, 96), f32(64, 96).astype(np.float16).tobytes()),
        ('blocks.0.ffn.down.weight', 'BF16', (1536, 2048), bf16(f32(1536, 2048)).tobytes()),
    ]
    tensors[0] = (tensors[0][0], 'BF16', (1536, 2048), bf16(np.concatenate([np.zeros(32, np.float32), f32(1536 * 2048 - 32)])).tobytes())  # a zero block
    st = safetensors(tensors)
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    files = {'raw.bin': raw, 'model.safetensors': st}
    for n, b in files.items():
        (folder / n).write_bytes(b)
    expect = {'fixture-raw': sha(raw), 'fixture-q8': sha(q8_file(tensors, sha(st)))}
    return files, expect


def manifest(origin, files):
    sha = {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
    lic = {'spdx': 'apache-2.0', 'name': 'Apache License 2.0', 'url': 'https://www.apache.org/licenses/LICENSE-2.0',
           'note': 'Test fixture: random bytes made by the test.'}

    def m(id_, path, url, licence=lic, **f):
        return {'id': id_, 'name': f'Fixture {id_}', 'for': 'phase 1 test', 'source': {'kind': 'url'}, 'licence': licence, 'gated': False,
                'files': [{'path': path, 'url': url, 'size': len(files.get(path, b'')) or f.pop('size'), 'sha256': sha.get(path) or f.pop('sha256'), **f}]}
    return {'allowed': [origin], 'models': [
        m('fixture-raw', 'raw.bin', f'{origin}/fx/raw.bin'),
        m('fixture-q8', 'model.safetensors', f'{origin}/fx/model.safetensors', quantize='q8_0'),
        m('fixture-tamper', 'raw.bin', f'{origin}/tamper/raw.bin'),
        m('fixture-tamper-resume', 'raw.bin', f'{origin}/tamper-resume/raw.bin'),
        m('fixture-unaccepted', 'raw.bin', f'{origin}/fx/raw.bin?unaccepted'),
        m('fixture-nc', 'raw.bin', f'{origin}/fx/raw.bin?nc', licence={'spdx': 'cc-by-nc-4.0', 'name': 'CC BY-NC 4.0', 'url': 'https://creativecommons.org/licenses/by-nc/4.0/'}),
        m('fixture-host', 'raw.bin', 'https://example.com/raw.bin'),
        m('fixture-huge', 'huge.bin', f'{origin}/fx/huge.bin', size=10 ** 14, sha256='0' * 64),
    ]}

# ----------------------------------------------------------------------------------------------------- server


class Server:
    def __init__(self, files):
        self.files, self.requests, self.manifest = files, [], None
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                path, _, query = self.path.partition('?')
                try:
                    if path.startswith(('/web/', '/test/')):
                        p = (PLATFORM / path.lstrip('/')).resolve()
                        if not p.is_relative_to(PLATFORM) or not p.is_file():
                            return self.send_error(404)
                        return self.reply(p.read_bytes(), TYPES.get(p.suffix, 'application/octet-stream'))
                    if path == '/fx/manifest.json':
                        return self.reply(json.dumps(outer.manifest).encode(), 'application/json')
                    kind, _, name = path.lstrip('/').partition('/')
                    if kind in ('fx', 'tamper', 'tamper-resume') and name in outer.files:
                        return self.ranged(kind, name, query)
                    outer.requests.append({'path': self.path, 'status': 404})
                    self.send_error(404)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def reply(self, body, ctype, status=200, extra=()):
                self.send_response(status)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                for k, v in extra:
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def ranged(self, kind, name, query):
                data = outer.files[name]
                start, r = 0, self.headers.get('Range')
                if r:
                    start = int(r.split('=')[1].split('-')[0])
                body = bytearray(data[start:])
                flip = None
                if kind == 'tamper':
                    flip = len(data) // 2
                elif kind == 'tamper-resume' and start > 0:
                    flip = max(start, len(data) * 3 // 4)
                if flip is not None and flip >= start:
                    body[flip - start] ^= 0x40
                rec = {'path': self.path, 'start': start, 'sent': 0}
                outer.requests.append(rec)
                self.send_response(206 if r else 200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Accept-Ranges', 'bytes')
                if r:
                    self.send_header('Content-Range', f'bytes {start}-{len(data) - 1}/{len(data)}')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                piece, t0 = 1 << 16, time.time()
                for o in range(0, len(body), piece):
                    self.wfile.write(body[o:o + piece])
                    rec['sent'] += len(body[o:o + piece])
                    ahead = rec['sent'] / RATE - (time.time() - t0)
                    if ahead > 0:
                        time.sleep(ahead)

        self.srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
        self.srv.daemon_threads = True
        self.origin = f'http://127.0.0.1:{self.srv.server_address[1]}'
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def fetched(self, frag):
        return [r for r in self.requests if frag in r['path']]

# ----------------------------------------------------------------------------------------------------- browser


class Browser:
    """One headless Chrome on a profile that outlives crashes and kills (OPFS lives in it)."""

    def __init__(self, pw, profile, chrome):
        self.pw, self.profile, self.chrome, self.ctx = pw, profile, chrome, None
        self.launch()

    def launch(self):
        wait_memory()
        self.ctx = self.pw.chromium.launch_persistent_context(
            self.profile, executable_path=self.chrome, headless=True, env=env_for('swiftshader'),
            args=['--disable-gpu', *QUIET])

    def pids(self, main_only=False, kind=None):
        out = []
        for d in Path('/proc').iterdir():
            if not d.name.isdigit():
                continue
            try:  # (Chrome rewrites its argv into one string, so match within the whole command line)
                cmd = (d / 'cmdline').read_bytes().replace(b'\0', b' ')
            except OSError:
                continue
            if f'--user-data-dir={self.profile}'.encode() not in cmd or (kind and kind not in cmd):
                continue
            if not (main_only and b'--type=' in cmd):
                out.append(int(d.name))
        return out

    def open(self, url):
        page = self.ctx.new_page()
        page.goto(url)
        return page

    def crash(self, page):
        """SIGKILL the tab's renderer (its workers live in it); the harness has one page open at a time"""
        pids = self.pids(kind=b'--type=renderer')
        if not pids:
            raise RuntimeError('no renderer process found to kill')
        for pid in pids:
            os.kill(pid, signal.SIGKILL)
        try:
            page.wait_for_event('crash', timeout=10000)
        except Exception:  # noqa: BLE001
            pass
        try:
            page.close()
        except Exception:  # noqa: BLE001
            pass

    def kill(self):
        """SIGKILL the whole browser, as a power cut of the browser alone, then start it again on the same profile"""
        for pid in self.pids(main_only=True):
            os.kill(pid, signal.SIGKILL)
        t0 = time.time()
        while self.pids() and time.time() - t0 < 15:
            time.sleep(.2)
        for pid in self.pids():
            os.kill(pid, signal.SIGKILL)
        try:
            self.ctx.close()
        except Exception:  # noqa: BLE001
            pass
        self.launch()

    def close(self):
        try:
            self.ctx.close()
        finally:
            for pid in self.pids():
                os.kill(pid, signal.SIGKILL)


def state(page):
    return page.evaluate('window.__t ? {state: __t.state, committed: __t.committed, opened: __t.opened || null, waiting: __t.waiting || null,'
                         ' progress: __t.progress || null, errors: __t.errors} : {state: "loading", committed: -1, opened: null, waiting: null,'
                         ' progress: null, errors: []}')


def wait(page, cond, timeout=60, click=True, until_timeout=False):
    """poll the page until cond(state); press Accept on the licence screen, as the visitor would (once per screen)"""
    t0, clicked = time.time(), getattr(page, '_sw_clicked', set())
    page._sw_clicked = clicked
    while time.time() - t0 < timeout:
        s = state(page)
        if click and s['waiting'] and s['waiting'] not in clicked:
            clicked.add(s['waiting'])
            page.click(f"#accept-{s['waiting']}", timeout=5000)
        if cond(s):
            return s
        time.sleep(.05)
    if until_timeout:
        return state(page)
    raise TimeoutError(f'waited {timeout} s: {json.dumps(state(page))[:500]}')


def pause(page, seconds):
    return wait(page, lambda s: False, seconds, until_timeout=True)


def result(page):
    return page.evaluate('__t.result')

# ----------------------------------------------------------------------------------------------------- tests


def test_run(B, base, seed, kills, rng, log):
    steps = 300
    url = lambda name: f'{base}?test=run&project={name}&seed={seed}&steps={steps}'  # noqa: E731
    t0 = time.time()
    p = B.open(url(f'clean-{seed}'))
    wait(p, lambda s: s['state'] in ('done', 'error'), 300)
    clean, clean_s = result(p), time.time() - t0
    p.close()
    assert clean and clean['state']['done'] == steps, 'the clean run did not finish'
    log(f'clean run: {steps} steps (1 MB checkpoint, atomic write, commit) in {clean["run_ms"] / 1000:.1f} s, '
        f'{clean["run_ms"] / steps:.0f} ms a step; {clean_s:.1f} s with start-up and the read-back')

    # Web Locks: a second tab on a running project is refused; closing the first frees it
    p1 = B.open(f'{base}?test=run&project=locked-{seed}&seed={seed}&steps=100000')
    wait(p1, lambda s: s['state'] == 'running')
    p2 = B.open(f'{base}?test=run&project=locked-{seed}&seed={seed}&steps=100000')
    s2 = wait(p2, lambda s: s['state'] in ('running', 'error', 'done'))
    lock_ok = s2['state'] == 'error' and s2['errors'] and s2['errors'][0].startswith('Busy')
    p2.close()
    p1.close()
    p3 = B.open(f'{base}?test=run&project=locked-{seed}&seed={seed}&steps=100000')
    s3 = wait(p3, lambda s: s['state'] in ('running', 'error'))
    lock_ok = lock_ok and s3['state'] == 'running'
    p3.close()
    lock = {'second_tab': s2['state'], 'second_tab_errors': s2['errors'], 'after_close': s3['state'], 'after_close_errors': s3['errors']}
    log(f'second tab refused while the first runs, free once it closes: {lock_ok} {lock}')

    # kills: delays from the moment the project is open, spread over what is left of the run at the rate measured so
    # far (so the 50 land before the end); every fifth lands earlier, while the page loads, replays the log or opens
    name, seen, rows = f'killed-{seed}', -1, []
    rate, last = steps / (clean['run_ms'] / 1000), None  # steps a second
    for k in range(kills):
        how = 'browser SIGKILL' if k % 10 == 9 else 'renderer crash'
        p = B.open(url(name))
        early = k % 5 == 4
        if early:
            time.sleep(rng.uniform(0, .3))
            last = None
        else:
            s = wait(p, lambda s: s['state'] in ('running', 'done', 'error'))
            if s['state'] != 'running':
                rows.append({'kill': k, 'skipped': s['state']})
                p.close()
                break
            at = s['opened']['done']
            if last and last[1] > .2 and at > last[0]:
                rate = .5 * rate + .5 * (at - last[0]) / last[1]
            d = rng.uniform(0, 2 * .8 * (steps - at) / rate / (kills - k))
            time.sleep(d)
            last = (at, d)
        s = state(p)
        opened = s['opened']
        if opened and opened['done'] < seen + 1:
            raise AssertionError(f'kill {k}: opened at step {opened["done"]} but step {seen} had been committed')
        rows.append({'kill': k, 'how': how, 'early': early, 'opened_at': opened and opened['done'], 'replayed': opened and opened['replayed'],
                     'torn_cut': opened and opened['torn'], 'committed_before_kill': s['committed']})
        seen = max(seen, s['committed'])
        if how == 'renderer crash':
            B.crash(p)
        else:
            B.kill()
        if k == kills // 2:  # once: half an event at the end of the log
            p = B.open(f'{base}?test=tear&project={name}')
            wait(p, lambda s: s['state'] in ('done', 'error'))
            rows[-1]['tore_bytes'] = (result(p) or {}).get('bytes')
            p.close()
    p = B.open(url(name))
    s = wait(p, lambda s: s['state'] in ('done', 'error'), 600)
    killed = result(p)
    opened = s['opened']
    p.close()
    if opened['done'] < seen + 1:
        raise AssertionError(f'final open at step {opened["done"]} but step {seen} had been committed')
    tore = next((r['tore_bytes'] for r in rows if 'tore_bytes' in r), None)
    cut_ok = tore is not None and tore in [r.get('torn_cut') for r in rows] + [opened['torn']]
    same = {'state': killed['state'] == clean['state'], 'events': killed['events'] == clean['events'], 'files': killed['files'] == clean['files']}
    n = sum(1 for r in rows if 'how' in r)
    log(f'{n} kills ({sum(r.get("how") == "browser SIGKILL" for r in rows)} whole-browser), '
        f'{sum(1 for r in rows if r.get("early"))} early; resumed at steps {[r["opened_at"] for r in rows if "how" in r][:12]}...; '
        f'torn bytes cut on opening: {[r["torn_cut"] for r in rows if r.get("torn_cut")] + ([opened["torn"]] if opened["torn"] else [])} '
        f'(half an event of {tore} bytes was left once)')
    log(f'killed run against the clean run: state {same["state"]}, {len(killed["events"])} events {same["events"]}, '
        f'{len(killed["files"])} files {same["files"]}')
    return {'steps': steps, 'clean_run_s': round(clean['run_ms'] / 1000, 1), 'kills': rows, 'lock_ok': lock_ok, 'lock': lock, 'same': same,
            'torn_cut_ok': cut_ok, 'pass': lock_ok and cut_ok and n == kills and all(same.values())}


def get_page(B, base, ids, accept='click'):
    return B.open(f'{base}?test=get&ids={",".join(ids)}&accept={accept}')


def test_get(B, base, srv, expect, rng, log):
    ids, rows, kills = ['fixture-raw', 'fixture-q8'], [], 0
    for k in range(10):
        p = get_page(B, base, ids)
        wait(p, lambda s: s['state'] in ('running', 'done', 'error'))
        s = pause(p, rng.uniform(.4, 2.4))
        if s['state'] != 'running':
            p.close()
            break
        rows.append({'kill': k, 'how': 'browser SIGKILL' if k in (3, 7) else 'renderer crash', 'progress': s['progress']})
        B.kill() if k in (3, 7) else B.crash(p)
        kills += 1
    p = get_page(B, base, ids)
    wait(p, lambda s: s['state'] in ('done', 'error'), 120)
    r = result(p)
    persisted = p.evaluate('__t.persisted')
    p.close()
    out = {'kills': rows, 'persisted': persisted, 'files': {}}
    ok = kills >= 5
    for id_ in ids:
        f = (r.get(id_) or {}).get('files', [{}])[0]
        frag = '/fx/raw.bin' if id_ == 'fixture-raw' else '/fx/model.safetensors'
        reqs = [q for q in srv.fetched(frag) if q['path'] == frag]
        size = len(srv.files['raw.bin' if id_ == 'fixture-raw' else 'model.safetensors'])
        row = {'expected': expect[id_], 'streamed_sha256': f.get('sha256'), 'readback_sha256': f.get('readback_sha256'), 'size': f.get('size'),
               'requests': len(reqs), 'ranged': sum(q['start'] > 0 for q in reqs), 'served_bytes': sum(q['sent'] for q in reqs), 'file_bytes': size,
               'error': (r.get(id_) or {}).get('message')}
        row['pass'] = row['streamed_sha256'] == row['readback_sha256'] == expect[id_]
        ok = ok and row['pass']
        out['files'][id_] = row
        log(f'{id_}: {row["requests"]} requests, {row["ranged"]} resumed with Range, {row["served_bytes"]} bytes served for a '
            f'{size}-byte file; read back {row["readback_sha256"][:16] if row["readback_sha256"] else None} vs expected {expect[id_][:16]}: '
            f'{"PASS" if row["pass"] else "FAIL " + str(row["error"])}')
    log(f'{kills} kills during the downloads; persist() granted: {persisted}')
    out['pass'] = ok
    return out


def test_tamper(B, base, srv, rng, log):
    out = {}
    p = get_page(B, base, ['fixture-tamper'])
    wait(p, lambda s: s['state'] in ('done', 'error'), 60)
    out['tamper'] = result(p)['fixture-tamper']
    p.close()
    p = get_page(B, base, ['fixture-tamper-resume'])
    wait(p, lambda s: s['state'] == 'running')
    pause(p, 2.2)  # past the first checkpoint (one a second, or every 8 MB), so the next request is a Range one
    B.crash(p)
    p = get_page(B, base, ['fixture-tamper-resume'])
    wait(p, lambda s: s['state'] in ('done', 'error'), 60)
    out['tamper_resume'] = result(p)['fixture-tamper-resume']
    p.close()
    out['tamper_resume_ranged'] = sum(q.get('start', 0) > 0 for q in srv.fetched('/tamper-resume/'))
    p = B.open(f'{base}?test=status&ids=fixture-tamper,fixture-tamper-resume')
    wait(p, lambda s: s['state'] in ('done', 'error'))
    st = result(p)
    p.close()
    left = [f for f in st['fixture-tamper']['files'] if f.startswith(('fixture-tamper/', 'fixture-tamper-resume/'))]
    out['left'] = left
    out['states'] = {k: [x['state'] for x in v['status']] for k, v in st.items()}
    ok = (out['tamper'].get('name') == 'IntegrityError' and out['tamper_resume'].get('name') == 'IntegrityError'
          and out['tamper_resume_ranged'] > 0 and not left and all(s == ['missing'] for s in out['states'].values()))
    log(f'tampered byte: {out["tamper"].get("name")}: {out["tamper"].get("message")}')
    log(f'tampered after a resume ({out["tamper_resume_ranged"]} ranged requests): {out["tamper_resume"].get("name")}; '
        f'files left: {left}; states: {out["states"]}')
    out['pass'] = ok
    return out


def test_rules(B, base, srv, log):
    ids = ['fixture-nc', 'fixture-unaccepted', 'fixture-host', 'fixture-huge']
    before = len(srv.requests)
    p = B.open(f'{base}?test=get&ids=fixture-nc,fixture-host,fixture-huge&accept=click')
    wait(p, lambda s: s['state'] in ('done', 'error'), 60)
    r = result(p)
    screen = p.evaluate('document.body.innerText')
    p.close()
    p = B.open(f'{base}?test=get&ids=fixture-unaccepted&accept=none')
    wait(p, lambda s: s['state'] in ('done', 'error'), 60)
    r.update(result(p))
    p.close()
    fetched = [q['path'] for q in srv.requests[before:] if '?nc' in q['path'] or '?unaccepted' in q['path'] or 'huge' in q['path']]
    want = {'fixture-nc': 'LicenceError', 'fixture-unaccepted': 'LicenceError', 'fixture-host': 'ModelError', 'fixture-huge': 'QuotaError'}
    rows = {i: {'got': (r.get(i) or {}).get('name'), 'message': (r.get(i) or {}).get('message')} for i in ids}
    ok = all(rows[i]['got'] == want[i] for i in ids) and not fetched and 'Apache License 2.0' in screen
    for i in ids:
        log(f'{i}: {rows[i]["got"]} (want {want[i]}): {rows[i]["message"]}')
    log(f'requests for refused models: {fetched}; licence screen shown: {"Apache License 2.0" in screen}')
    return {'rows': rows, 'fetched': fetched, 'pass': ok}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=20261207)
    ap.add_argument('--kills', type=int, default=50)
    ap.add_argument('--only', default='run,get,tamper,rules')
    ap.add_argument('--chrome', default='/usr/bin/google-chrome')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if not (PLATFORM / 'web' / 'core.wasm').is_file():
        sys.exit('web/core.wasm is missing: run core/build.sh')
    from playwright.sync_api import sync_playwright
    rng = random.Random(a.seed)
    lines = []

    def log(m):
        lines.append(m)
        print(m, flush=True)
    report = {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'seed': a.seed}
    with tempfile.TemporaryDirectory(prefix='sw-p1-') as tmp:
        files, expect = make_fixtures(Path(tmp), a.seed)
        srv = Server(files)
        srv.manifest = manifest(srv.origin, files)
        base = f'{srv.origin}/test/phase1.html'
        profile = str(Path(tmp) / 'profile')
        with sync_playwright() as pw:
            B = Browser(pw, profile, a.chrome)
            try:
                only = a.only.split(',')
                if 'rules' in only:
                    report['rules'] = test_rules(B, base, srv, log)
                if 'get' in only:
                    report['get'] = test_get(B, base, srv, expect, rng, log)
                if 'tamper' in only:
                    report['tamper'] = test_tamper(B, base, srv, rng, log)
                if 'run' in only:
                    report['run'] = test_run(B, base, a.seed, a.kills, rng, log)
            finally:
                B.close()
        srv.srv.shutdown()
    report['log'] = lines
    report['pass'] = all(report[k]['pass'] for k in ('run', 'get', 'tamper', 'rules') if k in report)
    RESULTS.mkdir(exist_ok=True)
    out = Path(a.out) if a.out else RESULTS / f'phase1-{time.strftime("%Y%m%d-%H%M%S")}.json'
    out.write_text(json.dumps(report, indent=1))
    print('PASS' if report['pass'] else 'FAIL', {k: report[k]['pass'] for k in ('run', 'get', 'tamper', 'rules') if k in report}, '->', out)
    sys.exit(0 if report['pass'] else 1)


if __name__ == '__main__':
    main()
