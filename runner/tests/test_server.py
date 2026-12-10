"""Attacks on the local UI server, one test each. Run: python -m unittest discover -s tests (standard library only)."""
from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['SPLATWEAVE_HOME'] = tempfile.mkdtemp(prefix='sw-home-')

from splatweave import server  # noqa: E402

PNG = (b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00'
       b'\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82')


class FakeRuns(server.Runs):
    """Records the commands it would run instead of running them."""

    def __init__(self):
        super().__init__(command=lambda root, quality: [sys.executable, '-c', 'import time; time.sleep(30)'])
        self.calls = []

    def start(self, name, root, quality=None):
        self.calls.append((name, Path(root), quality, self.command(root, quality)))
        return super().start(name, root, quality)


class ServerAttacks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='sw-test-'))
        cls.ws = cls.tmp / 'workspace'
        cls.outside = cls.tmp / 'outside'
        cls.outside.mkdir()
        (cls.outside / 'secret.png').write_bytes(PNG)
        (cls.outside / 'secret.txt').write_text('secret')
        cls.runs = FakeRuns()
        cls.httpd, cls.app = server.make_server(cls.ws, runs=cls.runs)
        cls.port = cls.app.port
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        # a project made by hand (the pipeline may not be installed where the tests run)
        p = cls.ws / 'demo'
        (p / 'input').mkdir(parents=True)
        (p / 'out').mkdir()
        (p / 'work').mkdir()
        (p / 'input' / 'picture.png').write_bytes(PNG)
        (p / 'project.json').write_text(json.dumps({'picture': 'input/picture.png', 'settings': {'describe': '<img src=x onerror=alert(1)>'}}))
        (p / 'state.json').write_text(json.dumps({'stages': {'cutout': {'state': 'done'}}}))
        (p / 'events.jsonl').write_text(json.dumps({'t': 1, 'stage': 'cutout', 'msg': 'ok', 'progress': 1, 'eta_s': None}) + '\n')
        (p / 'out' / 'gaussians.splat').write_bytes(b'\0' * 64)
        (p / '.hidden.png').write_bytes(PNG)
        (p / 'input' / 'link.png').symlink_to(cls.outside / 'secret.png')
        (p / 'script.py').write_text('print(1)')
        evil = cls.outside / 'evil'  # a project folder outside the workspace, reached through a link inside it
        (evil / 'input').mkdir(parents=True)
        (evil / 'project.json').write_text('{}')
        (evil / 'input' / 'picture.png').write_bytes(PNG)
        (cls.ws / 'linked').symlink_to(evil)
        cls.before = sorted(str(x) for x in cls.tmp.rglob('*') if not str(x).startswith(str(cls.ws)))
        cls.before_ws = {x.name for x in cls.ws.iterdir()}

    @classmethod
    def tearDownClass(cls):
        cls.app.stopping.set()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        for p in cls.runs.procs.values():
            p.kill()
            p.wait()

    # ------------------------------------------------------------------------------------------ helpers
    def req(self, method, path, body=None, headers=None, host=None, cookie=True, csrf=False, origin=False):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        h = {'Host': f'127.0.0.1:{self.port}' if host is None else host}
        if cookie:
            h['Cookie'] = f'splatweave_{self.port}={self.app.token}'
        if csrf:
            h['X-Splatweave-CSRF'] = self.app.csrf
        if origin:
            h['Origin'] = f'http://127.0.0.1:{self.port}'
        h.update(headers or {})
        c.request(method, path, body=body, headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data, r

    # ------------------------------------------------------------------------------------------ binding and keys
    def test_binds_loopback_only(self):
        self.assertEqual(self.httpd.server_address[0], '127.0.0.1')
        for host in ('0.0.0.0', '192.168.1.5', '::', ''):
            with self.assertRaises(SystemExit):
                server.make_server(self.ws, host=host)

    def test_not_reachable_on_other_interfaces(self):
        ips = {a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)} - {'127.0.0.1', '127.0.1.1'}
        for ip in ips:
            with self.assertRaises(OSError):
                socket.create_connection((ip, self.port), timeout=1).close()

    def test_no_token(self):
        for path in ('/', '/api/projects', '/ui/app.js', '/api/projects/demo/file/input/picture.png'):
            self.assertEqual(self.req('GET', path, cookie=False)[0], 401, path)

    def test_wrong_token(self):
        s, _, _ = self.req('GET', '/api/projects', cookie=False, headers={'Cookie': f'splatweave_{self.port}=guess'})
        self.assertEqual(s, 401)
        s, _, _ = self.req('GET', '/?token=guess', cookie=False)
        self.assertEqual(s, 401)

    def test_token_link_sets_strict_httponly_cookie(self):
        s, _, r = self.req('GET', f'/?token={self.app.token}', cookie=False)
        self.assertEqual(s, 303)
        cookie = r.getheader('Set-Cookie')
        self.assertIn('HttpOnly', cookie)
        self.assertIn('SameSite=Strict', cookie)
        self.assertEqual(r.getheader('Location'), '/')

    def test_tokens_differ_per_start(self):
        httpd, other = server.make_server(self.tmp / 'ws2')
        httpd.server_close()
        self.assertNotEqual(other.token, self.app.token)
        self.assertGreaterEqual(len(self.app.token), 40)

    # ------------------------------------------------------------------------------------------ rebinding, cross-site
    def test_dns_rebinding_host(self):
        for host in (f'evil.example:{self.port}', 'evil.example', f'127.0.0.1:{self.port + 1}', f'127.0.0.1.nip.io:{self.port}', ''):
            self.assertEqual(self.req('GET', '/api/projects', host=host)[0], 403, host)
        self.assertEqual(self.req('GET', f'/?token={self.app.token}', cookie=False, host=f'evil.example:{self.port}')[0], 403)

    def test_cross_origin_read(self):
        s, _, _ = self.req('GET', '/api/projects', headers={'Origin': 'https://evil.example'})
        self.assertEqual(s, 403)
        s, _, _ = self.req('GET', '/api/projects', headers={'Sec-Fetch-Site': 'cross-site'})
        self.assertEqual(s, 403)
        s, _, r = self.req('GET', '/api/projects')
        self.assertIsNone(r.getheader('Access-Control-Allow-Origin'))

    def test_cross_site_post(self):
        body = json.dumps({'quality': 'fast'})
        # a form or fetch from another site: wrong Origin, or no CSRF header (it cannot read or set it)
        self.assertEqual(self.req('POST', '/api/projects/demo/run', body, headers={'Origin': 'https://evil.example', 'X-Splatweave-CSRF': self.app.csrf})[0], 403)
        self.assertEqual(self.req('POST', '/api/projects/demo/run', body, origin=True)[0], 403)
        self.assertEqual(self.req('POST', '/api/projects/demo/run', body, origin=True, headers={'X-Splatweave-CSRF': 'x' * 64})[0], 403)
        self.assertEqual(self.req('POST', '/api/projects/demo/run', body, csrf=True)[0], 403)  # no Origin at all
        self.assertEqual(self.runs.calls, [])

    def test_other_methods(self):
        for m in ('PUT', 'DELETE', 'PATCH', 'OPTIONS'):
            self.assertEqual(self.req(m, '/api/projects/demo')[0], 405, m)

    # ------------------------------------------------------------------------------------------ paths
    def test_path_traversal(self):
        bad = ['/api/projects/demo/file/../../outside/secret.txt', '/api/projects/demo/file/%2e%2e/%2e%2e/outside/secret.png',
               '/api/projects/demo/file/..%2f..%2foutside%2fsecret.png', '/api/projects/demo/file//etc/passwd',
               '/api/projects/demo/file/%2Fetc%2Fpasswd', '/api/projects/..%2Foutside/file/secret.png',
               '/api/projects/%2E%2E/file/outside/secret.png', '/api/projects/demo/file/input/link.png',
               '/api/projects/demo/file/.hidden.png', '/api/projects/demo/file/script.py',
               '/api/projects/demo/file/input/picture.png%00.txt', '/api/projects/demo/file/input\\..\\..\\outside\\secret.png',
               '/ui/../server.py', '/ui/%2e%2e%2fserver.py', '/ui/server.py', '/api/projects/demo/file/',
               '/api/projects/linked', '/api/projects/linked/file/input/picture.png', '/api/projects/linked/events',
               '/api/projects/demo%0A', '/api/projects/demo/file/input/picture.png%0A']
        for path in bad:
            s, data, _ = self.req('GET', path)
            self.assertIn(s, (400, 403, 404), path)
            self.assertNotIn(b'secret', data, path)
            self.assertNotIn(b'print(1)', data, path)

    def test_project_names(self):
        for name in ('..', '.', '.hidden', '../outside', '/tmp/x', 'a/b', 'x;rm -rf ~', 'a\x00b', 'a' * 65, ' lead', 'trail.', '$(id)', 'new\n', 'x\ny'):
            q = '/api/projects?name=' + __import__('urllib.parse').parse.quote(name)
            s, _, _ = self.req('POST', q, PNG, headers={'Content-Type': 'image/png'}, csrf=True, origin=True)
            self.assertIn(s, (400, 404), name)
        self.assertEqual({x.name for x in self.ws.iterdir() if not x.name.startswith('.')}, self.before_ws)

    def test_serves_only_allowed_files(self):
        s, data, r = self.req('GET', '/api/projects/demo/file/input/picture.png')
        self.assertEqual((s, r.getheader('Content-Type')), (200, 'image/png'))
        s, _, r = self.req('GET', '/api/projects/demo/file/out/gaussians.splat')
        self.assertEqual((s, r.getheader('Content-Disposition')), (200, 'attachment'))
        s, _, r = self.req('GET', '/api/projects/demo/file/events.jsonl')
        self.assertEqual(r.getheader('Content-Type'), 'text/plain; charset=utf-8')  # never served as HTML

    # ------------------------------------------------------------------------------------------ execution, uploads
    def test_run_command_is_fixed(self):
        s, data, _ = self.req('POST', '/api/projects/demo/run', json.dumps({'quality': 'fast', 'args': ['--evil'], 'command': 'rm -rf /',
                                                                             'project': '/etc'}), csrf=True, origin=True)
        self.assertEqual(s, 200, data)
        name, root, quality, cmd = self.runs.calls[-1]
        self.assertEqual((name, root, quality), ('demo', (self.ws / 'demo').resolve(), 'fast'))
        real = server.Runs().command(root, quality)
        self.assertEqual(real, [sys.executable, '-m', 'splatweave.cli', 'run', str(root), '--quality', 'fast'])
        self.assertNotIn('--evil', ' '.join(real))
        self.assertEqual(self.req('POST', '/api/projects/demo/run', '{}', csrf=True, origin=True)[0], 409)  # one at a time
        self.assertEqual(self.req('POST', '/api/projects/demo/stop', '{}', csrf=True, origin=True)[0], 200)
        self.runs.procs['demo'].wait()
        for q in ('"; rm -rf ~', 'fast --until fit', 3):
            self.assertEqual(self.req('POST', '/api/projects/demo/run', json.dumps({'quality': q}), csrf=True, origin=True)[0], 400)

    def test_upload_checks(self):
        html = b'<html><script>alert(1)</script></html>'
        s, _, _ = self.req('POST', '/api/projects?name=up1', html, headers={'Content-Type': 'image/png'}, csrf=True, origin=True)
        self.assertEqual(s, 415)
        s, _, _ = self.req('POST', '/api/projects?name=up2', b'\x89PNG\r\n\x1a\n' + b'0' * 64, csrf=True, origin=True,
                           headers={'Content-Length': str(server.MAX_UPLOAD + 1)})
        self.assertEqual(s, 413)
        s, _, _ = self.req('POST', '/api/projects?name=demo', PNG, csrf=True, origin=True)
        self.assertEqual(s, 409)
        self.assertFalse((self.ws / 'up1').exists() or (self.ws / 'up2').exists())

    @unittest.skipUnless(__import__('importlib').util.find_spec('PIL'), 'needs Pillow (the pipeline)')
    def test_create_project(self):
        s, data, _ = self.req('POST', '/api/projects?name=from-picture&quality=fast', PNG, headers={'Content-Type': 'image/png'}, csrf=True, origin=True)
        self.assertEqual(s, 201, data)
        self.assertTrue((self.ws / 'from-picture' / 'input' / 'picture.png').is_file())
        s, data, _ = self.req('POST', '/api/projects?name=from-words&describe=a%20red%20teapot', b'', csrf=True, origin=True)
        self.assertEqual(s, 201, data)
        self.assertEqual(json.loads(data)['picture'], None)  # drawn later by the pipeline
        s, _, _ = self.req('POST', '/api/projects?name=from-nothing', b'', csrf=True, origin=True)
        self.assertEqual(s, 400)
        self.assertEqual(list((self.ws / '.uploads').iterdir()), [])  # the upload was removed after use
        for n in ('from-picture', 'from-words'):
            __import__('shutil').rmtree(self.ws / n)

    def test_writes_stay_in_workspace(self):
        self.test_project_names()
        self.test_upload_checks()
        after = sorted(str(x) for x in self.tmp.rglob('*') if not str(x).startswith(str(self.ws)) and 'ws2' not in str(x))
        self.assertEqual(after, self.before)

    # ------------------------------------------------------------------------------------------ headers, content
    def test_security_headers(self):
        s, data, r = self.req('GET', '/')
        self.assertEqual(s, 200)
        csp = r.getheader('Content-Security-Policy')
        self.assertIn("script-src 'self'", csp)
        self.assertNotIn('unsafe-inline', csp)
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertEqual(r.getheader('X-Content-Type-Options'), 'nosniff')
        self.assertEqual(r.getheader('Referrer-Policy'), 'no-referrer')
        self.assertNotIn(b'<script>', data)  # no inline scripts
        self.assertNotIn(b'http', data.replace(b'http-equiv', b''))  # nothing from elsewhere

    def test_ui_has_no_remote_or_inline_code(self):
        for f in server.STATIC:
            text = (server.UI / f).read_text()
            for bad in ('innerHTML', 'outerHTML', 'insertAdjacentHTML', 'eval(', 'new Function', 'document.write', '//cdn', 'https://'):
                self.assertNotIn(bad, text, f'{f}: {bad}')

    def test_events_stream(self):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        c.request('GET', '/api/projects/demo/events', headers={'Host': f'127.0.0.1:{self.port}', 'Cookie': f'splatweave_{self.port}={self.app.token}'})
        r = c.getresponse()
        self.assertEqual(r.getheader('Content-Type'), 'text/event-stream; charset=utf-8')
        first = r.fp.readline() + r.fp.readline()
        self.assertTrue(first.startswith(b'id: '), first)
        self.assertIn(b'"stage": "cutout"', first)
        with open(self.ws / 'demo' / 'events.jsonl', 'a') as f:
            f.write(json.dumps({'t': 2, 'stage': 'shape', 'msg': 'new line', 'progress': 0.5, 'eta_s': 3}) + '\n')
        r.fp.readline()
        deadline = time.time() + 5
        line = b''
        while time.time() < deadline and b'new line' not in line:
            line = r.fp.readline()
        self.assertIn(b'new line', line)
        c.close()

    def test_api_lists(self):
        s, data, _ = self.req('GET', '/api/projects')
        self.assertEqual(s, 200)
        self.assertEqual([x['name'] for x in json.loads(data)['projects']], ['demo'])  # not the linked one
        p = json.loads(data)['projects'][0]
        self.assertEqual((p['name'], p['result'], p['picture']), ('demo', True, 'input/picture.png'))
        s, data, _ = self.req('GET', '/api/projects/demo')
        d = json.loads(data)
        self.assertNotIn('.hidden.png', d['pictures'])
        self.assertEqual(d['outputs'], ['gaussians.splat'])
        s, data, _ = self.req('GET', '/api/models')
        self.assertEqual(s, 200)
        self.assertTrue(json.loads(data)['models'])


if __name__ == '__main__':
    unittest.main()
