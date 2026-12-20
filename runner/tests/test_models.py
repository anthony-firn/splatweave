"""Downloads and the licence rules. Run: python -m unittest discover -s tests (standard library only, no network)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['SPLATWEAVE_HOME'] = tempfile.mkdtemp(prefix='sw-home-')

from splatweave import download, models  # noqa: E402

BODY = bytes(range(256)) * 4096  # 1 MiB
SHA = hashlib.sha256(BODY).hexdigest()


class FakeResponse(io.BytesIO):
    def __init__(self, data, status):
        super().__init__(data)
        self.status = status


class FakeOpener:
    """Serves BODY; honours Range unless told not to; can cut the connection after `cut` bytes once."""

    def __init__(self, body=BODY, ranges=True, cut=None):
        self.body, self.ranges, self.cut, self.requests = body, ranges, cut, []

    def open(self, req, timeout=None):
        self.requests.append(dict(req.header_items()))
        start = 0
        rng = req.get_header('Range')
        if rng and self.ranges:
            start = int(rng.split('=')[1].rstrip('-'))
        data = self.body[start:]
        if self.cut:
            data, self.cut = data[:self.cut], None
        return FakeResponse(data, 206 if start else 200)


def entry(**over):
    m = {'id': 'demo', 'name': 'demo', 'for': 'tests', 'source': {'kind': 'huggingface', 'repo': 'org/repo', 'revision': 'a' * 40},
         'licence': {'spdx': 'apache-2.0', 'name': 'Apache', 'url': 'https://example.org/LICENSE'}, 'gated': False,
         'default': False, 'files': [{'path': 'w/model.bin', 'size': len(BODY), 'sha256': SHA}]}
    m.update(over)
    return m


class Downloads(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='sw-dl-'))

    def fetch(self, opener, **kw):
        with mock.patch.object(download, '_opener', lambda allowed: opener), mock.patch.object(download.time, 'sleep', lambda s: None):
            return download.fetch('https://huggingface.co/org/repo/resolve/' + 'a' * 40 + '/w', self.dir / 'f.bin', len(BODY), SHA, **kw)

    def test_only_https_on_allowed_hosts(self):
        for url in ('http://huggingface.co/x', 'https://evil.example/x', 'https://huggingface.co.evil.example/x',
                    'https://user:pw@huggingface.co/x', 'file:///etc/passwd', 'ftp://huggingface.co/x', 'https:///x'):
            with self.assertRaises(download.Refused, msg=url):
                download.fetch(url, self.dir / 'f', 1, SHA)
        self.assertTrue(download.host_allowed('https://cdn-lfs.hf.co/x'))
        self.assertTrue(download.host_allowed('https://huggingface.co/x'))

    def test_redirect_to_other_host_refused(self):
        h = download._Redirects(download.ALLOWED_HOSTS)
        req = urllib.request.Request('https://huggingface.co/a')
        with self.assertRaises(download.Refused):
            h.redirect_request(req, None, 302, 'Found', {}, 'https://evil.example/a')
        with self.assertRaises(download.Refused):
            h.redirect_request(req, None, 302, 'Found', {}, 'http://cdn-lfs.hf.co/a')  # downgrade to http
        self.assertIsNotNone(h.redirect_request(req, None, 302, 'Found', {}, 'https://cas-bridge.xethub.hf.co/a'))

    def test_no_credentials_or_identity_sent(self):
        op = FakeOpener()
        with mock.patch.dict(os.environ, {'HF_TOKEN': 'hf_secret', 'HUGGING_FACE_HUB_TOKEN': 'hf_secret'}):
            self.fetch(op)
        for h in op.requests:
            self.assertNotIn('Authorization', h)
            self.assertNotIn('hf_secret', json.dumps(h))
            self.assertEqual(set(h) - {'Range'}, {'User-agent', 'Accept-encoding'})

    def test_resume_after_cut(self):
        op = FakeOpener(cut=300_000)
        path = self.fetch(op)
        self.assertEqual(path.read_bytes(), BODY)
        self.assertEqual(op.requests[-1]['Range'], 'bytes=300000-')
        self.assertFalse((self.dir / 'f.bin.part').exists())

    def test_resume_from_part_file(self):
        (self.dir / 'f.bin.part').write_bytes(BODY[:500_000])
        op = FakeOpener()
        self.fetch(op)
        self.assertEqual(op.requests[0]['Range'], 'bytes=500000-')
        self.assertEqual((self.dir / 'f.bin').read_bytes(), BODY)

    def test_server_ignoring_range_restarts(self):
        (self.dir / 'f.bin.part').write_bytes(BODY[:500_000])
        self.fetch(FakeOpener(ranges=False))
        self.assertEqual((self.dir / 'f.bin').read_bytes(), BODY)

    def test_gives_up_when_nothing_arrives(self):
        class Empty(FakeOpener):
            def open(self, req, timeout=None):
                self.requests.append(dict(req.header_items()))
                return FakeResponse(b'', 200)
        op = Empty()
        with self.assertRaises(download.DownloadError):
            self.fetch(op, retries=3)
        self.assertEqual(len(op.requests), 4)

    def test_bad_checksum_deletes(self):
        bad = bytearray(BODY)
        bad[1000] ^= 1
        with self.assertRaises(download.ChecksumError):
            self.fetch(FakeOpener(body=bytes(bad)))
        self.assertFalse((self.dir / 'f.bin').exists() or (self.dir / 'f.bin.part').exists())

    def test_too_much_data_refused(self):
        with self.assertRaises(download.ChecksumError):
            self.fetch(FakeOpener(body=BODY + b'extra'))
        self.assertFalse((self.dir / 'f.bin').exists())


class Licences(unittest.TestCase):
    def setUp(self):
        os.environ['SPLATWEAVE_HOME'] = tempfile.mkdtemp(prefix='sw-home-')
        os.environ['SPLATWEAVE_MODELS'] = tempfile.mkdtemp(prefix='sw-models-')

    def use(self, *entries):
        path = Path(tempfile.mkdtemp()) / 'models.json'
        path.write_text(json.dumps({'models': list(entries)}))
        return mock.patch.object(models, 'MANIFEST', path)

    def test_shipped_manifest(self):
        ms = models.manifest()
        self.assertTrue(ms)
        for m in ms.values():
            if m.get('default'):
                self.assertIsNone(models.restricted(m), m['id'])
            self.assertNotRegex(json.dumps(m).lower(), r'\bcar\b')
        # TripoSG's NOTICE names non-commercial (RMBG) and Tencent community-licence code: never usable without opt-in
        self.assertIsNotNone(models.restricted(ms['triposg']))

    def test_manifest_validation(self):
        bad = [entry(files=[{'path': '../x', 'size': 1, 'sha256': SHA}]), entry(files=[{'path': '/etc/x', 'size': 1, 'sha256': SHA}]),
               entry(files=[{'path': 'a/./b', 'size': 1, 'sha256': SHA}]), entry(files=[{'path': 'x', 'size': 1, 'sha256': 'abc'}]),
               entry(source={'kind': 'huggingface', 'repo': 'org/repo', 'revision': 'main'}),
               entry(source={'kind': 'url'}, files=[{'path': 'x', 'size': 1, 'sha256': SHA, 'url': 'http://github.com/x'}]),
               entry(licence={'spdx': 'apache-2.0', 'url': 'javascript:alert(1)'}), entry(id='../up'), entry(id='ok\n'),
               entry(source={'kind': 'huggingface', 'repo': 'org/repo', 'revision': 'a' * 40 + '\n'}),
               entry(default=True, licence={'spdx': 'other', 'url': 'https://example.org/l'}),
               entry(default=True, gated=True),
               entry(files=[{'path': 'w.safetensors', 'size': 1, 'sha256': SHA, 'quantize': 'q4_k'}]),
               entry(files=[{'path': 'w.gguf', 'size': 1, 'sha256': SHA, 'quantize': 'q8_0'}])]
        for m in bad:
            with self.assertRaises(models.ModelError, msg=json.dumps(m)[:120]):
                models.validate(m)
        models.validate(entry(files=[{'path': 'w.safetensors', 'size': 1, 'sha256': SHA, 'quantize': 'q8_0'}]))

    def test_pin_with_and_without_quantize(self):
        def hub(path):
            if '/tree/' in path:
                return [{'path': 'enc/model.safetensors', 'lfs': {'size': 10, 'oid': SHA}}, {'path': 'enc/config.json', 'lfs': {'size': 3, 'oid': SHA}}]
            return {'sha': 'b' * 40, 'cardData': {'license': 'apache-2.0'}, 'gated': False}
        with mock.patch.object(models, '_hf_api', hub):
            plain = models.pin('org/repo', 'main', ['enc/model.safetensors', 'enc/config.json'])
            marked = models.pin('org/repo', 'main', ['enc/model.safetensors', 'enc/config.json'], 'q8_0')
            with self.assertRaises(models.ModelError):
                models.pin('org/repo', 'main', ['enc/model.safetensors'], 'q4_k')
        for m in (plain, marked):
            models.validate(m)
        self.assertNotIn('quantize', json.dumps(plain))
        self.assertEqual([f.get('quantize') for f in marked['files']], ['q8_0', None])

    def test_restricted_refused_without_opt_in(self):
        cases = [entry(id='nc', licence={'spdx': 'other', 'url': 'https://example.org/l', 'limits': ['non-commercial']}),
                 entry(id='terr', licence={'spdx': 'apache-2.0', 'url': 'https://example.org/l', 'limits': ['not in some territories']}),
                 entry(id='gated', gated=True)]
        with self.use(*cases), mock.patch.object(models, 'fetch') as fetch:
            for m in cases:
                with self.assertRaises(models.LicenceRefused):
                    models.ensure(m['id'], accept=True)
            fetch.assert_not_called()

    def test_licence_must_be_accepted(self):
        with self.use(entry()), mock.patch.object(models, 'fetch') as fetch, mock.patch.object(sys.stdin, 'isatty', lambda: False):
            with self.assertRaises(models.LicenceNotAccepted):
                models.ensure('demo')
            fetch.assert_not_called()

    def test_download_verify_and_reuse(self):
        def fake_fetch(url, dest, size, sha256, progress=None):
            self.assertTrue(url.startswith('https://huggingface.co/org/repo/resolve/' + 'a' * 40 + '/'))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(BODY)
            return dest
        with self.use(entry()), mock.patch.object(models, 'fetch', side_effect=fake_fetch) as fetch:
            p = models.ensure('demo', accept=True)
            self.assertEqual(p, Path(os.environ['SPLATWEAVE_MODELS']) / 'demo' / 'w' / 'model.bin')
            self.assertTrue(models.accepted(models.get('demo')))
            models.ensure('demo')  # accepted once, already here: no question, no download
            self.assertEqual(fetch.call_count, 1)
            p.write_bytes(b'x' * len(BODY))  # changed on disk: fetched again
            models.ensure('demo')
            self.assertEqual(fetch.call_count, 2)

    def test_link_existing_files_read_only(self):
        other = Path(tempfile.mkdtemp(prefix='sw-other-'))
        (other / 'sub').mkdir()
        good = other / 'sub' / 'model.bin'
        good.write_bytes(BODY)
        good.chmod(0o444)
        with self.use(entry(), entry(id='wrong', files=[{'path': 'model.bin', 'size': len(BODY), 'sha256': 'b' * 64}])):
            n = models.link(other, report=lambda *a: None)
            self.assertEqual(n, 1)
            dest = Path(os.environ['SPLATWEAVE_MODELS']) / 'demo' / 'w' / 'model.bin'
            self.assertTrue(dest.is_symlink())
            self.assertEqual(dest.resolve(), good)
            self.assertFalse((Path(os.environ['SPLATWEAVE_MODELS']) / 'wrong' / 'model.bin').exists())
        self.assertEqual(good.read_bytes(), BODY)
        self.assertEqual(oct(good.stat().st_mode & 0o777), '0o444')


if __name__ == '__main__':
    unittest.main()
