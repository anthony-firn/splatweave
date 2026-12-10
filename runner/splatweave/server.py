"""`splatweave ui`: a small web page on this computer to make projects, start runs, follow them and view results.

Security (each point has a test in tests/test_server.py that tries to break it):
- Listens on 127.0.0.1 only (another address is refused), on a random free port unless one is given.
- A new random token every start. The address printed in the terminal carries it once; the page then keeps it in an
  HttpOnly, SameSite=Strict cookie. Every request without it gets 401.
- The Host header must name this server (127.0.0.1:PORT or localhost:PORT): a web page on another site cannot reach
  it through a DNS name pointed at 127.0.0.1 (DNS rebinding).
- A request carrying an Origin or Sec-Fetch-Site from elsewhere is refused. Requests that change anything (POST)
  must also carry the page's CSRF header, which other sites cannot set or read.
- No code, command or path from a page is ever run or opened: a run is always `python -m splatweave.cli run
  <project>` with a project found by name in the workspace, and a quality from a fixed list.
- Project names and file paths are checked part by part and resolved; anything outside the project (.., absolute,
  links pointing out, hidden files) is refused. Only pictures, JSON, logs and results are served.
- Writes go only into the workspace: new projects, and pictures being uploaded (checked to be PNG, JPEG or WebP,
  then decoded and written again by the pipeline).
- Strict Content-Security-Policy (own scripts only, no inline code), nosniff, no-referrer, no caching, no CDN.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI = Path(__file__).with_name('ui')
STATIC = {'index.html': 'text/html; charset=utf-8', 'app.js': 'text/javascript; charset=utf-8',
          'viewer.js': 'text/javascript; charset=utf-8', 'style.css': 'text/css; charset=utf-8'}
SERVED = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp',
          '.json': 'application/json', '.jsonl': 'text/plain; charset=utf-8', '.log': 'text/plain; charset=utf-8',
          '.txt': 'text/plain; charset=utf-8', '.ply': 'application/octet-stream',
          '.splat': 'application/octet-stream'}
PICTURES = {'.png', '.jpg', '.jpeg', '.webp'}
QUALITIES = ('fast', 'full')
NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9 _.-]{0,62}[A-Za-z0-9_-]$|^[A-Za-z0-9]$')
PART = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9 _.,+=@-]{0,127}$')  # one path part: no leading dot, no slash
MAX_UPLOAD = 40 << 20
MAX_JSON = 64 << 10
MAX_STREAMS = 32
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; "
       "worker-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
LOOPBACK = {'127.0.0.1', 'localhost'}


def magic_type(head: bytes):
    if head.startswith(b'\x89PNG\r\n\x1a\n'):
        return '.png'
    if head.startswith(b'\xff\xd8\xff'):
        return '.jpg'
    if head[:4] == b'RIFF' and head[8:12] == b'WEBP':
        return '.webp'
    return None


class Workspace:
    """The folder of projects. Every path the server touches comes from here."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def project(self, name: str) -> Path | None:
        if not isinstance(name, str) or not NAME.fullmatch(name):
            return None
        p = (self.root / name).resolve()
        return p if p.parent == self.root else None

    def file(self, project: Path, rel: str) -> Path | None:
        parts = rel.split('/')
        if not rel or len(parts) > 12 or not all(PART.fullmatch(x) for x in parts):
            return None
        p = project.joinpath(*parts)
        try:
            real = p.resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        if not real.is_relative_to(project) or not real.is_file() or real.suffix.lower() not in SERVED:
            return None
        return real

    def projects(self):
        out = []
        for p in sorted(self.root.iterdir()):
            if p.is_dir() and not p.is_symlink() and NAME.fullmatch(p.name) and (p / 'project.json').is_file():
                out.append(summary(p))
        return out


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _inside(root: Path, rel: str) -> bool:
    try:
        f = (root / rel).resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    return f.is_relative_to(root) and f.is_file()


def summary(p: Path) -> dict:
    meta = read_json(p / 'project.json', {}) or {}
    state = read_json(p / 'state.json', {}) or {}
    stages = state.get('stages', {}) if isinstance(state.get('stages'), dict) else {}
    done = sum(1 for s in stages.values() if isinstance(s, dict) and s.get('state') == 'done')
    running = [k for k, s in stages.items() if isinstance(s, dict) and s.get('state') == 'running']
    failed = [k for k, s in stages.items() if isinstance(s, dict) and s.get('state') == 'failed']
    settings = meta.get('settings', {}) if isinstance(meta.get('settings'), dict) else {}
    return {'name': p.name, 'describe': str(settings.get('describe', ''))[:300], 'quality': settings.get('quality'),
            'created': meta.get('created'), 'updated': state.get('updated'), 'stages_done': done,
            'stages': len(stages), 'running': running, 'failed': failed,
            'picture': meta['picture'] if isinstance(meta.get('picture'), str) and _inside(p, meta['picture']) else None,
            'result': (p / 'out' / 'gaussians.splat').is_file()}


def log_tail(path: Path, size=3000):
    try:
        with open(path, 'rb') as f:
            f.seek(max(0, f.seek(0, 2) - size))
            return f.read().decode('utf-8', 'replace')
    except OSError:
        return ''


def pictures(p: Path, limit=400):
    """Pictures in a project (relative paths), newest first; hidden folders skipped."""
    found = []
    for dirpath, dirnames, filenames in os.walk(p):
        dirnames[:] = [d for d in dirnames if not d.startswith('.')]
        for fn in filenames:
            if Path(fn).suffix.lower() in PICTURES and not fn.startswith('.'):
                full = Path(dirpath) / fn
                try:
                    found.append((full.stat().st_mtime, full.relative_to(p).as_posix()))
                except (OSError, ValueError):
                    pass
    found.sort(reverse=True)
    return [rel for _, rel in found[:limit]]


class Runs:
    """Runs started from the page: at most one per project, always the same fixed command."""

    def __init__(self, command=None):
        self.procs: dict[str, subprocess.Popen] = {}
        self.lock = threading.Lock()
        self.command = command or (lambda root, quality: [sys.executable, '-m', 'splatweave.cli', 'run', str(root)]
                                   + (['--quality', quality] if quality else []))

    def running(self, name):
        p = self.procs.get(name)
        return p is not None and p.poll() is None

    def start(self, name, root: Path, quality=None):
        with self.lock:
            if self.running(name):
                return None
            log = open(root / 'work' / 'ui-run.log', 'ab') if (root / 'work').is_dir() else subprocess.DEVNULL
            try:
                p = subprocess.Popen(self.command(root, quality), cwd=root, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True, shell=False)
            finally:
                if log is not subprocess.DEVNULL:
                    log.close()
            self.procs[name] = p
            return p.pid

    def stop(self, name):
        with self.lock:
            p = self.procs.get(name)
            if p is None or p.poll() is not None:
                return False
            os.killpg(p.pid, signal.SIGINT)  # the run and its GPU worker; the run saves where it stopped
            return True

    def last_exit(self, name):
        p = self.procs.get(name)
        return None if p is None else p.poll()


class App:
    def __init__(self, workspace, port=0, token=None, runs=None):
        self.workspace = Workspace(workspace)
        self.token = token or secrets.token_urlsafe(32)
        self.csrf = hmac.new(self.token.encode(), b'csrf', 'sha256').hexdigest()
        self.runs = runs or Runs()
        self.port = port
        self.streams = threading.BoundedSemaphore(MAX_STREAMS)
        self.stopping = threading.Event()
        self._doctor = (0., None)

    def allowed_hosts(self):
        return {f'127.0.0.1:{self.port}', f'localhost:{self.port}'}

    def allowed_origins(self):
        return {f'http://{h}' for h in self.allowed_hosts()}

    def doctor(self):
        t, value = self._doctor
        if value is None or time.time() - t > 30:
            from . import doctor
            f = doctor.gather(gpu_test=False, workspace=self.workspace.root)
            value = {'verdict': doctor.verdict(f), 'reference': doctor.REFERENCE, 'presets': f.get('presets')}
            self._doctor = (time.time(), value)
        return value


class Handler(BaseHTTPRequestHandler):
    server_version = 'splatweave'
    sys_version = ''
    protocol_version = 'HTTP/1.1'
    app: App

    def log_message(self, fmt, *args):  # quiet: no request log with tokens in it
        pass

    # ------------------------------------------------------------------------------------------ responses
    def _headers(self, status, ctype, length=None, extra=None):
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        if length is not None:
            self.send_header('Content-Length', str(length))
        self.send_header('Content-Security-Policy', CSP)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def send(self, status, body=b'', ctype='text/plain; charset=utf-8', extra=None):
        if isinstance(body, str):
            body = body.encode()
        self._headers(status, ctype, len(body), extra)
        if self.command != 'HEAD':
            self.wfile.write(body)

    def json(self, value, status=200):
        self.send(status, json.dumps(value), 'application/json')

    def deny(self, status, msg):
        self.close_connection = True
        self.send(status, msg + '\n')

    # ------------------------------------------------------------------------------------------ checks
    def _cookie_token(self):
        c = SimpleCookie()
        try:
            c.load(self.headers.get('Cookie', ''))
        except Exception:
            return ''
        m = c.get(f'splatweave_{self.app.port}')
        return m.value if m else ''

    def guard(self, write=False):
        """Host, Origin, token; for writes also the CSRF header. Returns True if the request may go on."""
        a = self.app
        if self.headers.get('Host', '') not in a.allowed_hosts():
            self.deny(403, 'wrong Host header')  # DNS rebinding: a page on another name pointed at 127.0.0.1
            return False
        origin = self.headers.get('Origin')
        if origin is not None and origin not in a.allowed_origins():
            self.deny(403, 'cross-origin request refused')
            return False
        site = self.headers.get('Sec-Fetch-Site')
        if site is not None and site not in ('same-origin', 'none'):
            self.deny(403, 'cross-site request refused')
            return False
        given = self._cookie_token() or self.headers.get('X-Splatweave-Token', '')
        if not hmac.compare_digest(given.encode(), a.token.encode()):
            self.deny(401, 'Open the address printed in the terminal (it carries this session\'s key).')
            return False
        if write:
            if origin is None and site is None:
                self.deny(403, 'origin missing')
                return False
            if not hmac.compare_digest(self.headers.get('X-Splatweave-CSRF', '').encode(), a.csrf.encode()):
                self.deny(403, 'CSRF header missing or wrong')
                return False
        return True

    def body(self, limit):
        try:
            n = int(self.headers.get('Content-Length', ''))
        except ValueError:
            self.deny(411, 'Content-Length needed')
            return None
        if n < 0 or n > limit:
            self.deny(413, 'too large')
            return None
        return self.rfile.read(n)

    # ------------------------------------------------------------------------------------------ routes
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(url.query)
        a = self.app
        if url.path == '/' and 'token' in query:  # the address from the terminal: swap the token for a cookie
            if self.headers.get('Host', '') not in a.allowed_hosts():
                return self.deny(403, 'wrong Host header')
            if not hmac.compare_digest(query['token'][0].encode(), a.token.encode()):
                return self.deny(401, 'wrong key')
            cookie = f'splatweave_{a.port}={a.token}; Path=/; HttpOnly; SameSite=Strict'
            return self.send(303, '', extra={'Location': '/', 'Set-Cookie': cookie})
        if not self.guard():
            return
        parts = [urllib.parse.unquote(x) for x in url.path.split('/')[1:]]
        if url.path == '/':
            return self.static('index.html')
        if parts[0] == 'ui' and len(parts) == 2:
            return self.static(parts[1])
        if parts[0] != 'api':
            return self.deny(404, 'not found')
        route = parts[1:]
        if route == ['session']:
            return self.json({'csrf': a.csrf, 'workspace': str(a.workspace.root), 'version': _version()})
        if route == ['projects']:
            return self.json({'projects': a.workspace.projects()})
        if route == ['models']:
            return self.json(models_summary())
        if route == ['doctor']:
            return self.json(a.doctor())
        if len(route) >= 2 and route[0] == 'projects':
            root = a.workspace.project(route[1])
            if root is None or not (root / 'project.json').is_file():
                return self.deny(404, 'no such project')
            if len(route) == 2:
                code = a.runs.last_exit(root.name)
                return self.json({**summary(root), 'state': read_json(root / 'state.json', {}),
                                  'pictures': pictures(root), 'running_here': a.runs.running(root.name),
                                  'run_failed': log_tail(root / 'work' / 'ui-run.log') if code not in (None, 0, -2, 130) else None,
                                  'outputs': [x.name for x in sorted((root / 'out').glob('*'))
                                              if x.suffix in ('.ply', '.splat')] if (root / 'out').is_dir() else []})
            if route[2:] == ['events']:
                return self.events(root, query)
            if len(route) >= 4 and route[2] == 'file':
                f = a.workspace.file(root, '/'.join(route[3:]))
                if f is None:
                    return self.deny(404, 'no such file')
                return self.serve_file(f)
        return self.deny(404, 'not found')

    def do_POST(self):
        if not self.guard(write=True):
            return
        url = urllib.parse.urlsplit(self.path)
        route = [urllib.parse.unquote(x) for x in url.path.split('/')[1:]]
        a = self.app
        if route == ['api', 'projects']:
            return self.create(urllib.parse.parse_qs(url.query))
        if len(route) == 4 and route[:2] == ['api', 'projects'] and route[3] in ('run', 'stop'):
            root = a.workspace.project(route[2])
            if root is None or not (root / 'project.json').is_file():
                return self.deny(404, 'no such project')
            raw = self.body(MAX_JSON)
            if raw is None:
                return
            try:
                args = json.loads(raw or b'{}')
            except ValueError:
                return self.deny(400, 'JSON body expected')
            if route[3] == 'stop':
                return self.json({'stopped': a.runs.stop(root.name)})
            quality = args.get('quality') if isinstance(args, dict) else None
            if quality not in (None, *QUALITIES):
                return self.deny(400, 'quality must be fast or full')
            pid = a.runs.start(root.name, root, quality)
            if pid is None:
                return self.deny(409, 'a run of this project is going already')
            return self.json({'started': True, 'pid': pid})
        return self.deny(404, 'not found')

    def do_PUT(self):
        self.deny(405, 'method not allowed')

    do_DELETE = do_PATCH = do_OPTIONS = do_PUT

    # ------------------------------------------------------------------------------------------ actions
    def static(self, name):
        if name not in STATIC:
            return self.deny(404, 'not found')
        self.send(200, (UI / name).read_bytes(), STATIC[name])

    def serve_file(self, f: Path):
        ctype = SERVED[f.suffix.lower()]
        size = f.stat().st_size
        extra = {} if f.suffix.lower() in PICTURES else {'Content-Disposition': 'attachment'}
        self._headers(200, ctype, size, extra)
        if self.command == 'HEAD':
            return
        with open(f, 'rb') as src:
            while block := src.read(1 << 20):
                self.wfile.write(block)

    def create(self, query):
        a = self.app
        name = (query.get('name') or [''])[0]
        root = a.workspace.project(name)
        if root is None:
            return self.deny(400, 'name: letters, digits, space, . _ - (up to 64), not starting with a dot')
        if root.exists():
            return self.deny(409, 'a project with this name exists')
        quality = (query.get('quality') or [None])[0]
        if quality not in (None, *QUALITIES):
            return self.deny(400, 'quality must be fast or full')
        describe = ' '.join((query.get('describe') or [''])[0].split())[:300] or None
        raw = self.body(MAX_UPLOAD)
        if raw is None:
            return
        ext = magic_type(raw[:16]) if raw else None
        if raw and ext is None:
            return self.deny(415, 'the picture must be PNG, JPEG or WebP')
        if not raw and not describe:
            return self.deny(400, 'give a picture, or say what the object is (its picture is then drawn first)')
        try:
            from .pipeline.project import Project
        except ImportError:
            return self.deny(503, 'the pipeline is not installed in this Python (install.sh without --light)')
        tmp = None
        if raw:
            uploads = a.workspace.root / '.uploads'
            uploads.mkdir(exist_ok=True)
            tmp = uploads / (secrets.token_hex(8) + ext)
            tmp.write_bytes(raw)
        try:
            Project(root).create(tmp, describe, quality=quality)
        except (Exception, SystemExit) as e:  # (the pipeline reports problems with SystemExit)
            return self.deny(400, f'could not make the project: {e}')
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
        return self.json(summary(root), 201)

    def events(self, root: Path, query):
        """events.jsonl as server-sent events: what is there, then each new line as it is written."""
        a = self.app
        if self.command == 'HEAD':
            return self.send(200, '', 'text/event-stream; charset=utf-8')
        if not a.streams.acquire(blocking=False):
            return self.deny(503, 'too many open event streams')
        try:
            try:
                offset = int(self.headers.get('Last-Event-ID') or (query.get('from') or ['0'])[0])
            except ValueError:
                offset = 0
            self.close_connection = True
            self._headers(200, 'text/event-stream; charset=utf-8', extra={'Connection': 'close'})
            path, last_beat, pending = root / 'events.jsonl', time.time(), b''
            while not a.stopping.is_set():
                chunk = b''
                try:
                    with open(path, 'rb') as f:
                        if f.seek(0, 2) < offset:
                            offset, pending = 0, b''  # the file was replaced
                        f.seek(offset)
                        chunk = f.read(1 << 20)
                except FileNotFoundError:
                    pass
                offset += len(chunk)
                data = pending + chunk
                cursor = offset - len(data)  # file position of data[0]
                *lines, pending = data.split(b'\n')
                out = []
                for line in lines:
                    cursor += len(line) + 1
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    out.append(f'id: {cursor}\ndata: {json.dumps(row)}\n\n')
                if not out and time.time() - last_beat > 15:
                    out.append(': still here\n\n')
                if out:
                    self.wfile.write(''.join(out).encode())
                    self.wfile.flush()
                    last_beat = time.time()
                a.stopping.wait(0.5)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            a.streams.release()


def _version():
    from . import __version__
    return __version__


def models_summary():
    try:
        from . import models
        ms = models.manifest()
    except Exception as e:
        return {'error': str(e), 'models': []}
    return {'dir': str(models.models_dir()), 'models': [
        {'id': m['id'], 'name': m.get('name'), 'for': m.get('for'), 'default': bool(m.get('default')),
         'gb': round(models.size(m) / 1e9, 2), 'licence': m['licence']['spdx'], 'licence_url': m['licence']['url'],
         'restricted': models.restricted(m), 'accepted': models.accepted(m), **models.status(m)}
        for m in ms.values()]}


def make_server(workspace, host='127.0.0.1', port=0, token=None, runs=None):
    if host not in LOOPBACK:
        raise SystemExit(f'refusing to listen on {host!r}: the UI is for this computer only (127.0.0.1)')
    host = '127.0.0.1' if host == 'localhost' else host
    app = App(workspace, token=token, runs=runs)
    handler = type('BoundHandler', (Handler,), {'app': app})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    app.port = httpd.server_address[1]
    return httpd, app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='splatweave ui', description='The local web page.')
    ap.add_argument('--workspace', default=os.environ.get('SPLATWEAVE_WORKSPACE', '.'),
                    help='the folder holding your projects (default: this folder)')
    ap.add_argument('--port', type=int, default=0, help='default: a free one')
    ap.add_argument('--host', default='127.0.0.1', help='127.0.0.1 only (localhost is accepted too)')
    a = ap.parse_args(argv)
    httpd, app = make_server(a.workspace, a.host, a.port)
    print(f'Splatweave UI for {app.workspace.root}\nOpen: http://127.0.0.1:{app.port}/?token={app.token}\n'
          'Ctrl+C stops it (runs started from the page go on).', flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stopping.set()
        httpd.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
