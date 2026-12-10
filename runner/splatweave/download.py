"""Resumable HTTPS downloads, checked by size and SHA-256 before a file takes its final name.

Only HTTPS, only to the hosts below (redirects included), no credentials ever sent (a Hugging Face token in the
environment is not used: every model here is ungated), a plain User-Agent and nothing else about the machine.
A download lands in `<name>.part`; an interrupted one continues from where it stopped (HTTP Range); the finished file
is hashed and renamed only if size and SHA-256 match the manifest. Hashes of large files are remembered by path, size
and modification time, so a 14 GB file is read in full once, not on every start.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__, home

ALLOWED_HOSTS = ('huggingface.co', '.huggingface.co', '.hf.co', 'github.com', '.githubusercontent.com', 'conda.anaconda.org')
USER_AGENT = f'splatweave/{__version__}'
CHUNK = 1 << 20


class DownloadError(RuntimeError):
    pass


class ChecksumError(DownloadError):
    pass


class Refused(DownloadError):
    """a URL or redirect outside the allowed hosts, or not HTTPS"""


def host_allowed(url: str, allowed=ALLOWED_HOSTS) -> bool:
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or '').lower()
    if u.scheme != 'https' or not host or u.username or u.password:
        return False
    return any(host == h or (h.startswith('.') and host.endswith(h)) for h in allowed)


def hf_url(repo: str, revision: str, path: str) -> str:
    """The download URL of one file of a Hugging Face repository at an exact commit."""
    return 'https://huggingface.co/{}/resolve/{}/{}'.format(
        urllib.parse.quote(repo, safe='/'), urllib.parse.quote(revision, safe=''), urllib.parse.quote(path, safe='/'))


class _Redirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed):
        self.allowed = allowed

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newurl = urllib.parse.urljoin(req.full_url, newurl)
        if not host_allowed(newurl, self.allowed):
            raise Refused(f'refused a redirect to {urllib.parse.urlsplit(newurl).hostname!r} (not an allowed host)')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener(allowed):
    # No proxy, cookie or auth handlers beyond the defaults; HTTPS certificates are checked by the default context.
    return urllib.request.build_opener(_Redirects(allowed))


# ---------------------------------------------------------------------------------------------------- hashing
def _hash_cache_path() -> Path:
    return home() / 'verified.json'


def _hash_cache() -> dict:
    try:
        return json.loads(_hash_cache_path().read_text())
    except (OSError, ValueError):
        return {}


def _key(path: Path) -> str:
    st = path.stat()
    return f'{path.resolve()}|{st.st_size}|{st.st_mtime_ns}'


def _remember(path: Path, digest: str):
    try:
        cache = {k: v for k, v in _hash_cache().items() if Path(k.split('|')[0]).exists()}
        cache[_key(path)] = digest
        target = _hash_cache_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + '.tmp')
        tmp.write_text(json.dumps(cache, indent=0))
        tmp.replace(target)
    except OSError:
        pass


def sha256_file(path, progress=None, remember=True) -> str:
    """SHA-256 of a file; remembered by (real path, size, mtime) so it is computed once."""
    path = Path(path)
    if remember and (digest := _hash_cache().get(_key(path))):
        return digest
    h, done, total = hashlib.sha256(), 0, path.stat().st_size
    with open(path, 'rb') as f:
        while block := f.read(CHUNK * 8):
            h.update(block)
            done += len(block)
            if progress:
                progress(done, total)
    digest = h.hexdigest()
    if remember:
        _remember(path, digest)
    return digest


def verified(path, size: int, sha256: str, progress=None) -> bool:
    path = Path(path)
    try:
        if path.stat().st_size != size:
            return False
    except OSError:
        return False
    return sha256_file(path, progress) == sha256


# ---------------------------------------------------------------------------------------------------- fetching
def fetch(url: str, dest, size: int, sha256: str, progress=None, retries: int = 5, allowed=ALLOWED_HOSTS,
          timeout: float = 60.) -> Path:
    """Download url to dest, continuing a .part file if there is one; returns dest once size and SHA-256 match.
    progress(done_bytes, total_bytes, bytes_per_second) is called about twice a second."""
    if not host_allowed(url, allowed):
        raise Refused(f'refused {url!r}: only HTTPS from {", ".join(allowed)}')
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    free = shutil.disk_usage(dest.parent).free
    if free < size - have + (256 << 20):
        raise DownloadError(f'not enough disk space in {dest.parent}: {(size - have) / 1e9:.2f} GB needed, '
                            f'{free / 1e9:.2f} GB free')
    h = hashlib.sha256()
    if have:
        with open(part, 'rb') as f:
            while block := f.read(CHUNK * 8):
                h.update(block)
    opener, attempt = _opener(allowed), 0
    while have < size:
        headers = {'User-Agent': USER_AGENT, 'Accept-Encoding': 'identity'}
        if have:
            headers['Range'] = f'bytes={have}-'
        try:
            with opener.open(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                if have and r.status != 206:  # the server sent the whole file: start over
                    have, h = 0, hashlib.sha256()
                    mode = 'wb'
                else:
                    mode = 'ab' if have else 'wb'
                t0, last, start = time.monotonic(), 0., have
                with open(part, mode) as f:
                    while block := r.read(CHUNK):
                        if have + len(block) > size:
                            raise ChecksumError(f'{dest.name}: the server sent more than the expected {size} bytes')
                        f.write(block)
                        h.update(block)
                        have += len(block)
                        now = time.monotonic()
                        if progress and now - last >= .5:
                            progress(have, size, (have - start) / max(now - t0, 1e-6))
                            last = now
                if have > start:
                    attempt = 0  # retries count only attempts that brought nothing
                if have < size:
                    raise DownloadError('connection closed early')
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # range not satisfiable: the part file is stale
                part.unlink(missing_ok=True)
                have, h = 0, hashlib.sha256()
                continue
            if e.code in (401, 403, 404):
                raise DownloadError(f'{dest.name}: HTTP {e.code} from {urllib.parse.urlsplit(e.url or url).hostname} '
                                    '(the file moved, or the repository became gated; nothing is sent to log in)') from None
            attempt += 1
            if attempt > retries:
                raise DownloadError(f'{dest.name}: HTTP {e.code} after {retries} retries') from None
            time.sleep(min(2 ** attempt, 30))
        except (urllib.error.URLError, OSError, DownloadError) as e:
            if isinstance(e, (ChecksumError, Refused)):
                part.unlink(missing_ok=True)
                raise
            attempt += 1
            if attempt > retries:
                raise DownloadError(f'{dest.name}: {e} (stopped after {retries} retries; run again to continue)') from None
            time.sleep(min(2 ** attempt, 30))
    if progress:
        progress(have, size, 0.)
    digest = h.hexdigest()
    if digest != sha256:
        part.unlink(missing_ok=True)
        raise ChecksumError(f'{dest.name}: SHA-256 {digest} does not match the manifest ({sha256}); the file was deleted')
    os.replace(part, dest)
    _remember(dest, digest)  # so the next start does not read the file again
    return dest
