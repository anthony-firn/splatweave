"""The open models Splatweave uses: the manifest (models.json), the licence rules, and `ensure`.

    ensure(model_id) -> pathlib.Path    shows the licence (once per model), downloads, verifies, returns the local path:
                                        the file for a one-file model, else the model's folder (the repository layout)

Licence rules, enforced here and not only written down: a model is used without further question only if it is
ungated (no login, no licence click on the hosting site) and its licence is one of PERMISSIVE with no limits on where
or for what its outputs are used. Anything else is refused unless the user opts in for that model explicitly
(`splatweave models get ID --allow-restricted`), after reading its licence; such a model can never be a default.

Command line (also `python -m splatweave.models`):
    list                       every model: size, licence, what it is for, whether it is here
    show ID                    the licence and source of one model
    get ID... | get --default  download (shows each licence first; --yes accepts it without asking)
    dir [PATH]                 show or set the one folder all models are kept in
    link --from DIR [ID...]    use files already on this machine: same name and size, then SHA-256 checked;
                               linked, never copied or changed
    pin REPO REVISION FILE...  print a manifest entry for files of a Hugging Face repository (for maintainers);
                               --quantize q8_0 marks its .safetensors files for the browser's quantize on arrival
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

from . import home
from .download import USER_AGENT, fetch, hf_url, host_allowed, sha256_file, verified

MANIFEST = Path(__file__).with_name('models.json')
PERMISSIVE = {'apache-2.0', 'mit', 'bsd-2-clause', 'bsd-3-clause', 'isc', 'zlib', 'cc0-1.0', 'unlicense'}
_HEX40 = re.compile(r'^[0-9a-f]{40}$')
_HEX64 = re.compile(r'^[0-9a-f]{64}$')
_ID = re.compile(r'^[a-z0-9][a-z0-9._-]{0,63}$')
# A file's optional `quantize`: what the browser makes of it as it arrives (platform/web/models.js). Absent: kept as
# downloaded. The runner always keeps files as downloaded.
QUANTIZE = ('q8_0',)


class ModelError(RuntimeError):
    pass


class LicenceRefused(ModelError):
    pass


class LicenceNotAccepted(ModelError):
    pass


# ---------------------------------------------------------------------------------------------------- manifest
def _safe_relpath(p) -> bool:
    if not isinstance(p, str) or not p or p.startswith(('/', '\\')) or '\\' in p or '\0' in p:
        return False
    return all(part not in ('', '.', '..') for part in p.split('/'))


def validate(m: dict) -> dict:
    """Check one manifest entry; raises ModelError naming what is wrong."""
    def need(cond, what):
        if not cond:
            raise ModelError(f'manifest entry {m.get("id")!r}: {what}')
    need(isinstance(m.get('id'), str) and _ID.fullmatch(m['id']), 'id must be lower-case letters, digits, . _ -')
    src = m.get('source') or {}
    need(src.get('kind') in ('huggingface', 'url'), 'source.kind must be huggingface or url')
    if src['kind'] == 'huggingface':
        need(isinstance(src.get('repo'), str) and re.fullmatch(r'[\w.-]+/[\w.-]+', src['repo']), 'source.repo')
        need(isinstance(src.get('revision'), str) and _HEX40.fullmatch(src['revision']), 'source.revision must be a commit')
    lic = m.get('licence') or {}
    need(isinstance(lic.get('spdx'), str) and isinstance(lic.get('url'), str) and lic['url'].startswith('https://'),
         'licence needs spdx and an https url')
    need(isinstance(m.get('files'), list) and m['files'], 'files')
    for f in m['files']:
        need(_safe_relpath(f.get('path')), f'unsafe file path {f.get("path")!r}')
        need(isinstance(f.get('size'), int) and f['size'] > 0, f'{f.get("path")}: size')
        need(isinstance(f.get('sha256'), str) and _HEX64.fullmatch(f['sha256']), f'{f.get("path")}: sha256')
        if src['kind'] == 'url':
            need(host_allowed(f.get('url', '')), f'{f.get("path")}: url must be https on an allowed host')
        need(f.get('quantize') is None or (f['quantize'] in QUANTIZE and f['path'].endswith('.safetensors')),
             f'{f.get("path")}: quantize must be one of {", ".join(QUANTIZE)}, on a .safetensors file')
    need(not (m.get('default') and restricted(m)), 'a model with a restricted licence cannot be a default')
    return m


def manifest(path=None) -> dict[str, dict]:
    data = json.loads(Path(path or MANIFEST).read_text())
    out = {}
    for m in data['models']:
        validate(m)
        if m['id'] in out:
            raise ModelError(f'manifest: {m["id"]} twice')
        out[m['id']] = m
    return out


def get(model_id: str) -> dict:
    models = manifest()
    if model_id not in models:
        raise ModelError(f'unknown model {model_id!r}; `splatweave models list` shows them')
    return models[model_id]


def size(m) -> int:
    return sum(f['size'] for f in m['files'])


def restricted(m) -> str | None:
    """Why this model falls outside the default licence rules, or None."""
    lic = m.get('licence', {})
    if m.get('gated', False):
        return 'gated on its hosting site (needs a login or a licence click)'
    if lic.get('spdx', '').lower() not in PERMISSIVE:
        return f'licence {lic.get("spdx")!r} is not one of {", ".join(sorted(PERMISSIVE))}'
    if lic.get('limits'):
        return 'licence limits: ' + '; '.join(lic['limits'])
    return None


# ---------------------------------------------------------------------------------------------------- places
def _config_path() -> Path:
    return home() / 'config.json'


def _config() -> dict:
    try:
        return json.loads(_config_path().read_text())
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def models_dir() -> Path:
    """The one folder all models are kept in: $SPLATWEAVE_MODELS, else the folder chosen with `models dir PATH`,
    else <home>/models."""
    chosen = os.environ.get('SPLATWEAVE_MODELS') or _config().get('models_dir')
    return Path(chosen).expanduser() if chosen else home() / 'models'


def set_models_dir(path) -> Path:
    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    _write_json(_config_path(), {**_config(), 'models_dir': str(path)})
    return path


def folder(m) -> Path:
    return models_dir() / m['id']


def local_path(m) -> Path:
    """What ensure returns: the file of a one-file model, else the model's folder."""
    return folder(m) / m['files'][0]['path'] if len(m['files']) == 1 else folder(m)


def status(m) -> dict:
    """Per model: how many of its files are here with the right size (cheap; ensure checks the SHA-256)."""
    here = partial = 0
    for f in m['files']:
        p = folder(m) / f['path']
        if p.exists() and p.stat().st_size == f['size']:
            here += 1
        elif p.with_name(p.name + '.part').exists():
            partial += 1
    state = 'here' if here == len(m['files']) else 'partial' if here or partial else 'missing'
    return {'state': state, 'files': len(m['files']), 'files_here': here, 'bytes': size(m)}


# ---------------------------------------------------------------------------------------------------- licences
def _licences_path() -> Path:
    return home() / 'licences.json'


def _fingerprint(m) -> str:
    lic = m['licence']
    return '|'.join([lic['spdx'], lic['url'], ';'.join(lic.get('limits', [])), str(m.get('gated', False))])


def accepted(m) -> bool:
    try:
        row = json.loads(_licences_path().read_text()).get(m['id'])
    except (OSError, ValueError):
        return False
    return bool(row) and row.get('fingerprint') == _fingerprint(m)


def record_acceptance(m, opted_in_restricted=False):
    try:
        rows = json.loads(_licences_path().read_text())
    except (OSError, ValueError):
        rows = {}
    rows[m['id']] = {'licence': m['licence']['spdx'], 'url': m['licence']['url'], 'fingerprint': _fingerprint(m),
                     'restricted_opt_in': opted_in_restricted, 'at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    _write_json(_licences_path(), rows)


def licence_text(m) -> str:
    lic, src = m['licence'], m['source']
    where = (f'https://huggingface.co/{src["repo"]}/tree/{src["revision"]}' if src['kind'] == 'huggingface'
             else ', '.join(f['url'] for f in m['files']))
    lines = [f'{m["id"]}: {m.get("name", m["id"])}',
             f'  For:      {m.get("for", "")}',
             f'  Licence:  {lic.get("name", lic["spdx"])}  {lic["url"]}',
             f'  Source:   {where}',
             f'  Size:     {size(m) / 1e9:.2f} GB in {len(m["files"])} file(s), each checked by SHA-256']
    if lic.get('note'):
        lines.append(f'  Note:     {lic["note"]}')
    why = restricted(m)
    if why:
        lines.append(f'  NOT OPEN BY OUR RULES: {why}. Used only if you opt in for this model.')
    return '\n'.join(lines)


def _ask(m, restricted_ok) -> bool:
    if not sys.stdin.isatty():
        return False
    print(licence_text(m), file=sys.stderr)
    prompt = 'Type yes to accept this licence and download: ' if not restricted_ok else \
        'Type "yes, restricted" to accept this restricted licence: '
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        return False
    return answer == ('yes, restricted' if restricted_ok else 'yes')


# ---------------------------------------------------------------------------------------------------- ensure
def _bar(name):
    def show(done, total, rate=0.):
        eta = (total - done) / rate if rate else 0
        sys.stderr.write(f'\r  {name}: {done / 1e9:6.2f} / {total / 1e9:.2f} GB  {rate / 1e6:6.1f} MB/s'
                         + (f'  {eta / 60:5.1f} min left' if rate else '') + ' ' * 4)
        if done >= total:
            sys.stderr.write('\n')
        sys.stderr.flush()
    return show if sys.stderr.isatty() else None


def ensure(model_id: str, *, accept: bool = False, allow_restricted: bool = False, progress=None) -> Path:
    """The local path of a model (see the module text), downloading and verifying what is missing.
    accept=True: the caller has shown the licence and the user agreed (e.g. `--yes`). Without it, an interactive
    terminal is asked once per model; elsewhere LicenceNotAccepted is raised with the command to run."""
    m = get(model_id)
    why = restricted(m)
    if why and not allow_restricted:
        raise LicenceRefused(f'{model_id}: {why}. Splatweave uses it only if you opt in: '
                             f'`splatweave models get {model_id} --allow-restricted` (read its licence first: '
                             f'{m["licence"]["url"]})')
    if not accepted(m):
        if not (accept or _ask(m, bool(why))):
            raise LicenceNotAccepted(f'{model_id}: licence not accepted yet. Read it with `splatweave models show '
                                     f'{model_id}` and accept with `splatweave models get {model_id}`')
        record_acceptance(m, opted_in_restricted=bool(why))
    base = folder(m)
    base.mkdir(parents=True, exist_ok=True)
    with open(base / '.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # two runs asking for the same model: the second waits, then finds it here
        for f in m['files']:
            dest = base / f['path']
            if dest.is_symlink() or dest.exists():
                if verified(dest, f['size'], f['sha256']):
                    continue
                dest.unlink()  # a wrong file in our folder, or a link whose target changed (the target is untouched)
            url = hf_url(m['source']['repo'], m['source']['revision'], f['path']) \
                if m['source']['kind'] == 'huggingface' else f['url']
            fetch(url, dest, f['size'], f['sha256'], progress=progress or _bar(f['path']))
    return local_path(m)


def link(from_dir, ids=None, report=print) -> int:
    """Link files that already exist on this machine into the models folder, after checking each one's SHA-256.
    The originals are only read. Returns how many files were linked."""
    from_dir = Path(from_dir).expanduser().resolve()
    by_name: dict[str, list[Path]] = {}
    for p in from_dir.rglob('*'):
        if p.is_file() and not p.is_symlink():
            by_name.setdefault(p.name, []).append(p)
    n = 0
    for m in manifest().values():
        if ids and m['id'] not in ids:
            continue
        for f in m['files']:
            dest = folder(m) / f['path']
            if dest.exists() and dest.stat().st_size == f['size']:
                continue
            same_size = [c for c in by_name.get(Path(f['path']).name, []) if c.stat().st_size == f['size']]
            for cand in same_size:
                report(f'  {m["id"]}/{f["path"]}: checking {cand} ({f["size"] / 1e9:.2f} GB) ...')
                if sha256_file(cand) != f['sha256']:
                    report('    SHA-256 differs: not linked')
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.unlink(missing_ok=True)
                dest.symlink_to(cand)
                report('    linked')
                n += 1
                break
            if not same_size and Path(f['path']).name in by_name:
                report(f'  {m["id"]}/{f["path"]}: a file of that name is there, but not of the same size')
    return n


# ---------------------------------------------------------------------------------------------------- pinning
def _hf_api(path: str):
    req = urllib.request.Request('https://huggingface.co/api/' + path, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def pin(repo: str, revision: str, files: list[str], quantize: str | None = None) -> dict:
    """A manifest entry for files of a Hugging Face repository at an exact commit: sizes and SHA-256 from the hub
    (LFS files) or by downloading the small file. Fills in licence and gating from the repository card. `quantize`
    marks the .safetensors files among them (see QUANTIZE)."""
    info = _hf_api(f'models/{repo}/revision/{revision}')
    sha = info['sha']
    card = info.get('cardData') or {}
    out = []
    for path in files:
        parent = path.rsplit('/', 1)[0] if '/' in path else ''
        tree = _hf_api(f'models/{repo}/tree/{sha}/{parent}'.rstrip('/'))
        row = next((e for e in tree if e['path'] == path), None)
        if row is None:
            raise ModelError(f'{repo}@{sha}: no file {path}')
        if row.get('lfs'):
            out.append({'path': path, 'size': row['lfs']['size'], 'sha256': row['lfs']['oid']})
        else:
            import hashlib
            req = urllib.request.Request(hf_url(repo, sha, path), headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
            out.append({'path': path, 'size': len(body), 'sha256': hashlib.sha256(body).hexdigest()})
    if quantize:
        if quantize not in QUANTIZE:
            raise ModelError(f'quantize must be one of {", ".join(QUANTIZE)}')
        for f in out:
            if f['path'].endswith('.safetensors'):
                f['quantize'] = quantize
    lic = str(card.get('license', 'unknown')).lower()
    return {'id': repo.split('/')[-1].lower(), 'name': repo, 'for': '',
            'source': {'kind': 'huggingface', 'repo': repo, 'revision': sha},
            'licence': {'spdx': lic, 'name': lic, 'url': f'https://huggingface.co/{repo}/blob/{sha}/README.md'},
            'gated': bool(info.get('gated')), 'default': False, 'files': out}


# ---------------------------------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='splatweave models', description='Download and check the open models.')
    sub = ap.add_subparsers(dest='cmd')
    sub.add_parser('list')
    p = sub.add_parser('show'); p.add_argument('id')
    p = sub.add_parser('get'); p.add_argument('ids', nargs='*'); p.add_argument('--default', action='store_true')
    p.add_argument('--yes', action='store_true', help='accept the licences shown, without asking')
    p.add_argument('--allow-restricted', action='store_true', help='opt in to a model outside the open-licence rules')
    p = sub.add_parser('dir'); p.add_argument('path', nargs='?')
    p = sub.add_parser('link'); p.add_argument('--from', dest='src', required=True); p.add_argument('ids', nargs='*')
    p = sub.add_parser('pin'); p.add_argument('repo'); p.add_argument('revision'); p.add_argument('files', nargs='+')
    p.add_argument('--quantize', choices=QUANTIZE)
    a = ap.parse_args(argv)
    models = manifest()
    if a.cmd in (None, 'list'):
        print(f'Models folder: {models_dir()}')
        for m in models.values():
            st = status(m)
            flag = ' (restricted: opt-in)' if restricted(m) else ''
            print(f'  {m["id"]:34s} {size(m) / 1e9:7.2f} GB  {m["licence"]["spdx"]:12s} {st["state"]:8s}'
                  f'{" default" if m.get("default") else ""}{flag}\n      {m.get("for", "")}')
        return 0
    if a.cmd == 'show':
        print(licence_text(get(a.id)))
        print(f'  Accepted: {"yes" if accepted(get(a.id)) else "not yet"};  here: {status(get(a.id))["state"]}')
        return 0
    if a.cmd == 'dir':
        print(set_models_dir(a.path) if a.path else models_dir())
        return 0
    if a.cmd == 'link':
        print(f'{link(a.src, a.ids)} file(s) linked into {models_dir()}')
        return 0
    if a.cmd == 'pin':
        print(json.dumps(pin(a.repo, a.revision, a.files, a.quantize), indent=1))
        return 0
    ids = a.ids or ([k for k, m in models.items() if m.get('default')] if a.default else [])
    if not ids:
        ap.error('name the models to get, or --default')
    total = sum(size(models[i]) for i in ids if i in models)
    print(f'{len(ids)} model(s), up to {total / 1e9:.1f} GB, into {models_dir()}. Have some of these files already? '
          '`splatweave models link --from DIR` checks them and links them instead.', file=sys.stderr)
    for i in ids:
        if a.yes and i in models:
            print(licence_text(models[i]), file=sys.stderr)
        try:
            print(ensure(i, accept=a.yes, allow_restricted=a.allow_restricted))
        except ModelError as e:
            print(f'error: {e}', file=sys.stderr)
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
