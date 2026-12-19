"""Machine rules for heavy steps: at least 4 GB available, one at a time under a lock file."""
import contextlib
import fcntl
import os
import stat
import sys
import time
from pathlib import Path

# Locks, the GPU queue's signal files and the judge's cache: a folder of the user's own (SW_TMP), not a fixed /tmp path
# another user of the machine could make first. Every tool that shares the locks must see the same SW_TMP, and refuses
# it unless it is a folder of the user's own that nobody else can write to (so not a shared one such as /tmp/splatweave).
TMP = Path(os.environ.get('SW_TMP') or Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'splatweave')
BUILD_LOCK = os.environ.get('SPLATWEAVE_BUILD_LOCK', str(TMP / 'build.lock'))
BROWSER_LOCK = os.environ.get('SPLATWEAVE_BROWSER_LOCK', str(TMP / 'browser.lock'))


def own(folder):
    """folder, made (with its missing parents) readable by this user only; refused unless it is a real folder of this
    user's own that nobody else can write to (one another user made first could swap the locks or the files read back)"""
    folder = Path(folder)
    for p in [p for p in (folder, *folder.parents) if not os.path.lexists(p)][::-1]:
        p.mkdir(mode=0o700, exist_ok=True)
    st = folder.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
        sys.exit(f'{folder}: not a folder of your own that only you can write to (owner {st.st_uid}, '
                 f'{stat.filemode(st.st_mode)}): set SW_TMP to one, or chmod go-w it if it is yours')
    return folder


def mem_gb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable'):
            return int(line.split()[1]) / 2**20
    return 0.


@contextlib.contextmanager
def heavy(lock=BUILD_LOCK, need_gb=4., wait_s=30, give_up_s=3 * 3600, log=print):
    """wait for need_gb available, take the lock, check again (else release and wait); yield while held"""
    t0 = time.time()
    while True:
        while mem_gb() < need_gb:
            if time.time() - t0 > give_up_s:
                sys.exit(f'gave up: under {need_gb:g} GB available for {give_up_s // 3600} h')
            log(f'waiting: {mem_gb():.1f} GB available')
            time.sleep(wait_s)
        f = open(own(Path(lock).parent) / Path(lock).name, 'a')
        fcntl.flock(f, fcntl.LOCK_EX)
        if mem_gb() >= need_gb:
            break
        f.close()
    try:
        yield
    finally:
        f.close()
