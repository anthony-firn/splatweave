"""Machine rules for heavy steps (lane rules): at least 4 GB available, one at a time under a lock file."""
import contextlib
import fcntl
import os
import sys
import time

BUILD_LOCK = os.environ.get('SPLATWEAVE_BUILD_LOCK', '/tmp/splatweave/build.lock')
BROWSER_LOCK = os.environ.get('SPLATWEAVE_BROWSER_LOCK', '/tmp/splatweave/browser.lock')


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
        f = open(lock, 'a')
        fcntl.flock(f, fcntl.LOCK_EX)
        if mem_gb() >= need_gb:
            break
        f.close()
    try:
        yield
    finally:
        f.close()
