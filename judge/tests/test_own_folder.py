"""The folder of locks, signals and caches (SW_TMP): every tool that makes it refuses one that is not the user's own
alone (judge/swjudge/machine.py, cameras/tools/browser_check.py and the GPU job scripts in platform/tools/jobs/)."""
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'judge'))
from swjudge import machine as M  # noqa: E402

JOBS = sorted((ROOT / 'platform/tools/jobs').glob('*.sh'))


def browser_check_own():
    """browser_check.py's own, loaded without Playwright (which nothing here uses)"""
    api = types.ModuleType('playwright.sync_api')
    api.sync_playwright = None
    with mock.patch.dict(sys.modules, {'playwright': types.ModuleType('playwright'), 'playwright.sync_api': api}):
        spec = importlib.util.spec_from_file_location('browser_check', ROOT / 'cameras/tools/browser_check.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod.own


OWNS = pytest.mark.parametrize('own', [M.own, browser_check_own()], ids=['machine', 'browser_check'])


def folder(path, mode):
    path.mkdir()
    path.chmod(mode)
    return path


@OWNS
def test_made_for_this_user_only(own, tmp_path):
    made = own(tmp_path / 'a' / 'b')
    assert made.is_dir()
    assert [p.stat().st_mode & 0o777 for p in (tmp_path / 'a', made)] == [0o700, 0o700]


@OWNS
def test_kept_when_only_this_user_can_write(own, tmp_path):
    for mode in (0o700, 0o755):
        f = folder(tmp_path / oct(mode), mode)
        assert own(f) == f


@OWNS
def test_refused_when_others_can_write(own, tmp_path):
    for mode in (0o770, 0o757, 0o1777):
        with pytest.raises(SystemExit, match='not a folder of your own'):
            own(folder(tmp_path / oct(mode), mode))


@OWNS
def test_refused_when_a_link_or_a_file(own, tmp_path):
    real = folder(tmp_path / 'real', 0o700)
    (tmp_path / 'link').symlink_to(real)
    (tmp_path / 'gone').symlink_to(tmp_path / 'nothing')
    (tmp_path / 'file').write_text('')
    for name in ('link', 'gone', 'file'):
        with pytest.raises(SystemExit, match='not a folder of your own'):
            own(tmp_path / name)


@OWNS
@pytest.mark.skipif(os.getuid() == 0, reason='root owns /')
def test_refused_when_someone_else_owns_it(own):
    with pytest.raises(SystemExit, match='not a folder of your own'):
        own(Path('/'))


def job(script, tmp):
    return subprocess.run(['bash', str(script)], env={**os.environ, 'SW_TMP': str(tmp)}, capture_output=True, text=True,
                          timeout=60)


@pytest.mark.parametrize('script', JOBS, ids=[s.name for s in JOBS])
def test_job_scripts_check_the_folder(script, tmp_path):
    # (gpu.want in both folders: a job that passes the check gives way at once, exit 75, and starts nothing)
    bad, good = folder(tmp_path / 'bad', 0o777), folder(tmp_path / 'good', 0o700)
    for f in (bad, good):
        (f / 'gpu.want').write_text('')
    r = job(script, bad)
    assert (r.returncode, 'not a folder of your own' in r.stderr) == (1, True)
    assert job(script, good).returncode == 75
    (tmp_path / 'link').symlink_to(good)
    assert job(script, tmp_path / 'link').returncode == 1
