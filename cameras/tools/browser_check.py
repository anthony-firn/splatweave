"""The camera crate in headless Chrome against the native build, on c5's frames (a subset, or all with --subset 0).

    python3 tools/browser_check.py [--subset 12] [--threads 0] [--native-threads 1] [--batch 1] [--keep]

Builds nothing: run ./build.sh first (it writes dist/cameras.wasm) and `cargo build --release` (target/release/c5).
In a fresh temporary folder outside the repository it links (never copies) the subset's pictures and outlines from
SPLATWEAVE_C5, streams them through the same session natively (`c5 stream`) and in the page (WebAssembly: one thread,
or with --threads N the threaded module on N pool workers), serves the folder on 127.0.0.1 only (with the cross-origin isolation headers threads need), and compares:
keypoints per frame, pairs, the solve's numbers and every camera. It also samples the browser's memory (the
proportional set size of every process under this one) and reports the peak. Exits 1 on any difference.

With --gpu the page makes the features on WebGPU (gpusift.js) on SwiftShader, the CPU's Vulkan (as phase 0's probe
runs it), and also on the CPU, and the test is their parity (GPU_PARITY) and the solve on the GPU's features against
native on the CPU's: within the native solve's own repeatability, the worst of its solves on features changed as the
GPU changes them (PERTURB; native-perturb-SEED.json beside native.json, made with it). With --backend nvidia (the GPU, through the queue: `gq ...`) it runs Chrome for
Testing 156 with Vulkan on the NVIDIA driver only (platform/NOTES.md's recipe), checks the adapter is the card,
and samples the card's temperature and clocks (nvidia-smi queries only) through the run. It gives way: exit 75 when
the GPU is wanted (--yield-file appears), or at the start when under 4 GB is available or the browser or build lock is
held, so it never holds the GPU while waiting. --native-only makes a folder's native answers and stops (before
taking the GPU); --no-check leaves the CPU's features out of the page (parity natively after: `c5 parity`), and
--save-features has the page send the GPU's features to the folder (gpu-features/feat-v1/NAME.bin, the native cache's
form); --timing times the GPU's passes (timestamp queries). The folder (only links and JSON) is left in SW_TMP with --keep, else moved aside to
SW_TMP/aside/ (nothing is deleted). SW_TMP, which also holds the locks: default ~/.cache/splatweave, the user's own.
"""
import argparse
import contextlib
import functools
import http.server
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent.parent
# locks and work folders: a folder of the user's own, not a fixed /tmp path another user could make first
TMP = Path(os.environ.get("SW_TMP") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "splatweave")


def own(folder: Path) -> Path:
    """folder, made (with its missing parents) readable by this user only; refused unless it is a real folder of this
    user's own that nobody else can write to (as judge/swjudge/machine.py's own)"""
    for p in [p for p in (folder, *folder.parents) if not os.path.lexists(p)][::-1]:
        p.mkdir(mode=0o700, exist_ok=True)
    st = folder.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
        sys.exit(f"{folder}: not a folder of your own that only you can write to (owner {st.st_uid}, "
                 f"{stat.filemode(st.st_mode)}): set SW_TMP to one, or chmod go-w it if it is yours")
    return folder


# WebGPU on SwiftShader, as platform/tools/probe_run.py (phase 0): Vulkan from Mesa's CPU driver only, so Chrome
# never opens the GPU, and a browser that does not call home
GPU_FLAGS = ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
             "--no-first-run", "--no-default-browser-check", "--disable-component-update", "--disable-sync", "--no-pings",
             "--disable-domain-reliability", "--disable-client-side-phishing-detection", "--safebrowsing-disable-auto-update"]
GPU_ENV = {"VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/lvp_icd.json", "VK_DRIVER_FILES": "/usr/share/vulkan/icd.d/lvp_icd.json",
           "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json"}
# The card (platform/tools/probe_run.py, docs/text-to-gaussian-plan.md: stable 151 headless shows no NVIDIA adapter here;
# Chrome for Testing 156 does, with these flags and Vulkan limited to the NVIDIA driver)
NV_CHROME = Path.home() / ".cache/ms-playwright/chromium-1248/chrome-linux64/chrome"
# The platform's whole recipe (platform/NOTES.md, "the launch recipe"): its flags (without the two after
# --disable-vulkan-surface, 156 gave this page no adapter), Chrome's logging on, `vulkaninfo --summary` in the same
# environment just before the launch, and the pages ask for the adapter up to 4 times 3 s apart (gpusift.js askAdapter)
NV_FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--disable-vulkan-surface",
            "--ignore-gpu-blocklist", "--use-webgpu-power-preference=default-high-performance",
            "--enable-logging=stderr", "--v=0"] + GPU_FLAGS[4:]
NV_ENV = {"VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json", "VK_DRIVER_FILES": "/usr/share/vulkan/icd.d/nvidia_icd.json"}
GIVE_WAY = 75


class Card:
    """The card's state every second (nvidia-smi queries only), so the GPU's timings carry the state they were taken in."""
    Q = "temperature.gpu,clocks.sm,clocks.mem,clocks.max.sm,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active"

    def __init__(self):
        self.rows, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def sample(self):
        v = subprocess.run(["nvidia-smi", f"--query-gpu={self.Q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip().split(", ")
        num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else x  # noqa: E731
        return {"t": time.time(), **dict(zip(["temp_c", "sm_mhz", "mem_mhz", "max_sm_mhz", "power_w", "util", "mem_mb", "throttle"], map(num, v)))}

    def run(self):
        while not self.stop.is_set():
            try:
                self.rows.append(self.sample())
            except Exception:  # noqa: BLE001
                pass
            self.stop.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(15)

    def over(self, t0, t1):
        rows = [r for r in self.rows if t0 - 0.5 <= r["t"] <= t1 + 0.5 and isinstance(r.get("temp_c"), float)]
        if not rows:
            return None
        out = {"samples": len(rows), "throttle": sorted({r["throttle"] for r in rows})}
        for k in ("temp_c", "sm_mhz", "mem_mhz", "power_w", "util"):
            v = sorted(r[k] for r in rows if isinstance(r[k], float))
            out[k] = {"median": v[len(v) // 2], "min": v[0], "max": v[-1]} if v else None
        return out
# Set before the first GPU run. Keypoints pair up (gpusift.rs Parity) within .01 px, .1% of the scale and .001 rad.
GPU_PARITY = {"paired": 0.995, "bytes_equal": 0.995, "mean_byte_diff": 0.01}
# The solve gate (2026-12-08, NOTES.md "The solve gate"): the GPU's solve may differ from native's by no more than
# native's own differs on features changed as the GPU changes them, the worst of these seeds for each measure:
# keypoints moved by up to .001 px, and as many keypoints and descriptor bytes changed as the card changed on c5's 574
# frames (.118% of keypoints unpaired, .029% of bytes): here .12% dropped and .03% of bytes moved by 1
SOLVE_KEYS = ("reproj_rel", "rotation_deg", "centre_rel", "focal_rel")
PERTURB = {"jitter": 0.001, "drop": 0.0012, "flip": 0.0003, "seeds": "1,2,3,4,5"}


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript"}

    def end_headers(self):
        # cross-origin isolation (SharedArrayBuffer for threads), as the plan's site serves it
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()

    def log_message(self, *_):
        pass

    def do_PUT(self):
        # the page's GPU features (--save-features), into gpu-features/feat-v1/ only
        parts = self.path.split("?")[0].strip("/").split("/")
        ok = len(parts) == 3 and parts[:2] == ["gpu-features", "feat-v1"] and parts[2].endswith(".bin") \
            and all(c.isalnum() or c in "-_." for c in parts[2]) and not parts[2].startswith(".")
        if not ok:
            self.send_error(403)
            return
        d = Path(self.directory) / "gpu-features" / "feat-v1"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / (parts[2] + ".tmp")
        tmp.write_bytes(self.rfile.read(int(self.headers["Content-Length"])))
        tmp.rename(d / parts[2])
        self.send_response(204)
        self.end_headers()


def descendants(root: int) -> list[int]:
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                ppid = int(open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d))
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        for k in kids.get(p, []):
            out.append(k)
            todo.append(k)
    return out


class MemorySampler:
    """the peak, over time, of the summed proportional set size (MB) of every process under this one"""

    def __init__(self, every: float = 1.0):
        self.peak, self.every, self.stop = 0.0, every, threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        self.parts: dict[str, int] = {}
        while not self.stop.is_set():
            total, parts = 0, {}
            for p in descendants(os.getpid()):
                try:
                    args = open(f"/proc/{p}/cmdline").read().replace("\0", " ").split()
                    opt = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in args if a.startswith("--") and "=" in a}
                    kind = opt.get("--type", Path(args[0]).name if args else "?")
                    if kind == "renderer":
                        kind += " " + opt.get("--renderer-client-id", "?")
                    elif kind == "utility":
                        kind += " " + opt.get("--utility-sub-type", "?").rsplit(".", 1)[-1]
                    for line in open(f"/proc/{p}/smaps_rollup"):
                        key, _, rest = line.partition(":")
                        if key in ("Pss", "Pss_Anon", "Pss_Shmem"):
                            kb = int(rest.split()[0])
                            total += kb if key == "Pss" else 0
                            name = kind if key == "Pss" else f"{kind} {key[4:].lower()}"
                            parts[name] = parts.get(name, 0) + kb
                except (OSError, ValueError):
                    pass
            if total / 1024 > self.peak:
                self.peak, self.parts = total / 1024, {k: round(v / 1024) for k, v in sorted(parts.items(), key=lambda kv: -kv[1])}
            self.stop.wait(self.every)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


@contextlib.contextmanager
def serve(root: Path):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(root)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def compare(native: dict, page: dict) -> list[str]:
    bad = []
    if native["features"] != page["features"]:
        diff = {k: (native["features"].get(k), page["features"].get(k)) for k in set(native["features"]) | set(page["features"]) if native["features"].get(k) != page["features"].get(k)}
        bad.append(f"keypoints differ: {diff}")
    for k in ("pairs", "verified_pairs", "matches"):
        if native[k] != page[k]:
            bad.append(f"{k}: native {native[k]} page {page[k]}")
    for k in ("frames", "registered", "points", "observations", "iterations", "tracks"):
        if native["stats"][k] != page["stats"][k]:
            bad.append(f"stats.{k}: native {native['stats'][k]} page {page['stats'][k]}")
    for k in ("reproj_px", "shared_f"):
        a, b = native["stats"][k], page["stats"][k]
        if a is not None and abs(a - b) > 1e-9 * max(1, abs(a)):
            bad.append(f"stats.{k}: native {a} page {b}")
    worst = 0.0
    for name, c in native["cams"].items():
        p = page["cams"].get(name)
        if p is None:
            bad.append(f"{name} missing in the page")
            continue
        for key in ("pose", "K"):
            for ra, rb in zip(c[key], p[key]):
                for x, y in zip(ra, rb):
                    worst = max(worst, abs(x - y))
    if worst > 1e-6:
        bad.append(f"cameras differ by up to {worst}")
    return bad


def parity_measures(pa: dict, frames: int) -> tuple[list[str], dict]:
    """A Parity (gpusift.rs: the page's answer, or `c5 parity`) against GPU_PARITY."""
    bad = []
    if pa.get("frames") != frames:
        bad.append(f"parity of {pa.get('frames')} frames, {frames} solved")
    cpu, gpu, n = pa.get("cpu", 0), pa.get("gpu", 0), max(pa.get("bytes", 0), 1)
    q = {"paired_of_cpu": pa.get("paired", 0) / max(cpu, 1), "paired_of_gpu": pa.get("paired", 0) / max(gpu, 1),
         "bytes_equal": pa.get("bytes_equal", 0) / n, "mean_byte_diff": pa.get("abs_byte_sum", 0) / n}
    if min(q["paired_of_cpu"], q["paired_of_gpu"]) < GPU_PARITY["paired"]:
        bad.append(f"keypoints paired: {q['paired_of_cpu']:.4f} of the CPU's, {q['paired_of_gpu']:.4f} of the GPU's")
    if q["bytes_equal"] < GPU_PARITY["bytes_equal"] or q["mean_byte_diff"] > GPU_PARITY["mean_byte_diff"]:
        bad.append(f"descriptor bytes equal {q['bytes_equal']:.4f}, mean difference {q['mean_byte_diff']:.4f}")
    return bad, {k: round(v, 6) for k, v in q.items()}


def perturb_bounds(root: Path, native: dict) -> tuple[dict | None, list[dict]]:
    """The solve gate's bounds: native's answers on perturbed features (native-perturb-SEED.json) against native's,
    the worst of the seeds for each measure."""
    rows = [solve_moves(native, json.loads(p.read_text()))[1] for p in sorted(root.glob("native-perturb-*.json"))]
    return ({k: max(r[k] for r in rows) for k in SOLVE_KEYS} if rows else None), rows


def compare_gpu(native: dict, page: dict, bounds: dict | None, parity: bool = True) -> tuple[list[str], dict]:
    """The GPU's features against the CPU's (parity: the page made both), and the solve on them against native's on
    the CPU's, within `bounds` (perturb_bounds)."""
    bad, g = [], page.get("gpu") or {}
    if g.get("fallback"):
        bad.append(f"{g['fallback']} frames fell back to the CPU")
    q = {}
    if parity:
        pb, q = parity_measures(g.get("parity") or {}, len(page["features"]))
        bad += pb
    sb, sq = solve_moves(native, page)
    bad += sb
    q.update(sq)
    if bounds is None:
        bad.append("no perturbed runs of the native solve beside native.json: no solve gate")
    else:
        for k in SOLVE_KEYS:
            if q[k] > bounds[k]:
                bad.append(f"solve {k}: {q[k]:.3g} over {bounds[k]:.3g}")
    return bad, {k: round(v, 6) for k, v in q.items()}


def solve_moves(native: dict, page: dict) -> tuple[list[str], dict]:
    """How far another answer's solve is from native's: reprojection (relative), and over the cameras the worst
    rotation (degrees), centre (over the median distance of native's centres from their mean) and focal (relative)."""
    import math
    bad = []
    a, b = native["stats"], page["stats"]
    if a["registered"] != b["registered"]:
        bad.append(f"registered: native {a['registered']} page {b['registered']}")
    reproj = abs(a["reproj_px"] - b["reproj_px"]) / a["reproj_px"]
    cs = [c["pose"] for c in native["cams"].values()]
    mid = [sum(c[i][3] for c in cs) / len(cs) for i in range(3)]
    spread = sorted(math.dist([c[i][3] for i in range(3)], mid) for c in cs)[len(cs) // 2]
    rot = cen = foc = 0.0
    for name, c in native["cams"].items():
        p = page["cams"].get(name)
        if p is None:
            bad.append(f"{name} missing in the page")
            continue
        ra, rb = c["pose"], p["pose"]
        # the angle from the chord, |Ra - Rb| = 2 sqrt(2) sin(angle / 2): sound with the answer's 1e-6 rounding
        chord = math.sqrt(sum((ra[i][j] - rb[i][j]) ** 2 for i in range(3) for j in range(3)))
        rot = max(rot, math.degrees(2 * math.asin(min(1.0, chord / (2 * math.sqrt(2))))))
        cen = max(cen, math.dist([ra[i][3] for i in range(3)], [rb[i][3] for i in range(3)]) / spread)
        foc = max(foc, abs(c["K"][0][0] - p["K"][0][0]) / c["K"][0][0])
    return bad, {"reproj_rel": reproj, "rotation_deg": rot, "centre_rel": cen, "focal_rel": foc}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subset", type=int, default=12, help="frames nearest the hero's direction; 0: all")
    ap.add_argument("--threads", type=int, default=0, help="the page's pool workers (threaded module); 0: one thread")
    ap.add_argument("--native-threads", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1, help="frames streamed between flushes, natively and in the page")
    ap.add_argument("--timeout-min", type=float, default=30)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--reuse", help="a folder from an earlier run (moved aside): its frames and native answer are used again")
    ap.add_argument("--gpu", action="store_true", help="features on WebGPU, compared with the CPU's")
    ap.add_argument("--backend", choices=["swiftshader", "nvidia"], default="swiftshader", help="WebGPU's adapter with --gpu")
    ap.add_argument("--yield-file", help="give way (exit 75) when this file appears (the GPU queue's gpu.want)")
    ap.add_argument("--native-only", action="store_true", help="make the folder's native answers (and perturbed runs) and stop")
    ap.add_argument("--no-check", action="store_true", help="with --gpu: no CPU features in the page (parity natively after)")
    ap.add_argument("--save-features", action="store_true", help="with --gpu: the page sends the GPU's features to the folder")
    ap.add_argument("--timing", action="store_true", help="with --gpu: the GPU's passes timed (timestamp queries)")
    a = ap.parse_args()
    own(TMP)
    nv = a.gpu and a.backend == "nvidia"
    if nv:
        import fcntl
        avail = int(next(ln for ln in open("/proc/meminfo") if ln.startswith("MemAvailable")).split()[1]) // 1024
        if avail < 4096 or (a.yield_file and Path(a.yield_file).exists()):
            print(f"giving way: {avail} MB available, wanted: {bool(a.yield_file and Path(a.yield_file).exists())}")
            sys.exit(GIVE_WAY)
        held = []
        for name in ("build.lock", "browser.lock"):
            f = open(TMP / name, "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"giving way: {name} is held")
                sys.exit(GIVE_WAY)
            held.append(f)
        if not a.reuse:
            sys.exit("--backend nvidia needs --reuse (make the native answer before taking the GPU)")
    dist = HERE / "dist"
    c5 = HERE / "target/release/c5"
    assert (dist / "cameras.wasm").exists() and (dist / "cameras-threads.wasm").exists() and c5.exists(), "run ./build.sh and cargo build --release first"
    root = Path(a.reuse) if a.reuse else Path(tempfile.mkdtemp(prefix="cam-browser-", dir=TMP))
    try:
        for f in dist.iterdir():
            shutil.copy(f, root / f.name)
        if not a.reuse:
            subprocess.run([str(c5), "subset", "--subset", str(a.subset), "--dir", str(root / "data")], check=True, capture_output=True)
            t = time.time()
            # (the perturbed runs before the answer, on the same features: the peak and wall then cover them too)
            jit = ["--jitter", str(PERTURB["jitter"]), "--drop", str(PERTURB["drop"]), "--flip", str(PERTURB["flip"]),
                   "--perturb-seeds", PERTURB["seeds"]] if a.gpu or a.native_only else []
            run = subprocess.run(["/usr/bin/time", "-f", "%M", str(c5), "stream", "--dir", str(root / "data"), "--out", str(root / "native.json"),
                                  "--threads", str(a.native_threads), "--batch", str(a.batch)] + jit, check=True, capture_output=True, text=True)
            (root / "native-run.json").write_text(json.dumps({"threads": a.native_threads, "wall_s": round(time.time() - t, 2),
                                                               "peak_rss_mb": round(int(run.stderr.strip().splitlines()[-1]) / 1024),
                                                               "perturb": PERTURB if jit else None}))
            print("native:", run.stdout.strip())
        if a.native_only:
            print("native answers in", root)
            return
        native = json.loads((root / "native.json").read_text())
        nrun = json.loads((root / "native-run.json").read_text()) if (root / "native-run.json").exists() else {}
        import fcntl
        lock = open(TMP / ("browser.lock" if not nv else "browser.lock.nv"), "w")  # (nvidia: browser.lock is held above)
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with serve(root) as base, sync_playwright() as pw, MemorySampler() as mem, (Card() if nv else contextlib.nullcontext()) as card:
                card_start, vulkan = card.sample() if nv else None, None
                flags = NV_FLAGS if nv else GPU_FLAGS if a.gpu else ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
                env = {**os.environ, **(NV_ENV if nv else GPU_ENV)} if a.gpu else None
                if nv:
                    try:
                        v = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=60, env=env)
                        vulkan = [l.strip() for l in v.stdout.splitlines() if "deviceName" in l or "driverInfo" in l][:4]
                    except Exception as e:  # noqa: BLE001
                        vulkan = [str(e)]
                    print("vulkaninfo:", vulkan, flush=True)
                    browser = pw.chromium.launch(executable_path=str(NV_CHROME), headless=True, args=flags, env=env)
                else:
                    try:
                        browser = pw.chromium.launch(channel="chrome", headless=True, args=flags, env=env)
                    except Exception:
                        browser = pw.chromium.launch(headless=True, args=flags, env=env)
                version = browser.version
                page = browser.new_page()
                problems = []
                page.on("console", lambda m: m.type == "error" and problems.append(m.text))
                page.on("pageerror", lambda e: problems.append(str(e)))
                page.on("response", lambda r: r.status >= 400 and problems.append(f"{r.status} {r.url}"))
                tp = time.time()
                page.goto((f"{base}/check-threads.html?threads={a.threads}&batch={a.batch}" if a.threads else f"{base}/check.html?batch={a.batch}")
                          + (("&gpu=1" + ("" if a.no_check else "&check=1") + ("&save=gpu-features/feat-v1/" if a.save_features else "")
                              + ("&timing=1" if a.timing else "")) if a.gpu else ""))
                deadline, last = tp + a.timeout_min * 60, 0.0
                # (timeout=0: a long call into the module holds the page's thread, and the read waits for it)
                t_solving = None
                while page.get_attribute("#out", "data-done", timeout=0) != "1":
                    if time.time() > deadline:
                        raise TimeoutError(f"page not done in {a.timeout_min} min")
                    if a.yield_file and Path(a.yield_file).exists():
                        browser.close()
                        print("giving way: the GPU is wanted")
                        sys.exit(GIVE_WAY)
                    if t_solving is None and page.get_attribute("#out", "data-progress", timeout=0) == "solving":
                        t_solving = time.time()
                    if time.time() - last > 60:
                        print(f"page: {page.get_attribute('#out', 'data-progress', timeout=0)} at {time.time() - tp:.0f} s, peak {mem.peak:.0f} MB", flush=True)
                        last = time.time()
                    page.wait_for_timeout(2000)
                page_wall = time.time() - tp
                rep = json.loads(page.text_content("#out"))
                browser.close()
                if nv:
                    # the card while the features were made (from the page's start until it was solving), and its samples
                    card_info = {"at_start": card_start, "features": card.over(tp, t_solving or time.time()), "end": card.sample()}
                    (root / f"card-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(card.rows))
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
        if "error" in rep or rep.get("code") != 0:
            print("page failed:", rep.get("error") or rep.get("result"), "page adapter:", rep.get("page_adapter"))
            sys.exit(1)
        res = rep["result"]
        gq = None
        if a.gpu:
            adapter = (rep.get("gpu") or {}).get("adapter") or {}
            bounds, jrows = perturb_bounds(root, native)
            bad, gq = compare_gpu(native, res, bounds, parity=not a.no_check)
            want = "nvidia" if nv else "swiftshader"
            if want not in json.dumps(adapter).lower():
                bad.append(f"the adapter is not {want}: {adapter}")
            bad += problems
        else:
            bad = compare(native, res) + problems
        summary = {
            "chrome": version,
            "frames": len(res["features"]),
            "keypoints": sum(res["features"].values()),
            "pairs": res["pairs"], "verified_pairs": res["verified_pairs"],
            "registered": res["stats"]["registered"], "points": res["stats"]["points"], "reproj_px": res["stats"]["reproj_px"],
            "native_ms": native["ms"], "wasm_ms": res["ms"], "native_threads": nrun.get("threads"), "page_threads": rep.get("threads"),
            "native_wall_s": nrun.get("wall_s"), "page_wall_s": round(page_wall, 2), "page_ms": rep.get("page_ms"),
            "native_peak_rss_mb": nrun.get("peak_rss_mb"), "wasm_memory_mb": rep["memory_mb"], "browser_peak_pss_mb": round(mem.peak), "browser_peak_by_process_mb": mem.parts,
            "same": not bad,
        }
        if a.gpu:
            summary["gpu"] = {**{k: v for k, v in rep["gpu"].items()}, "parity": res.get("gpu", {}).get("parity"), "check_ms": res.get("gpu", {}).get("check_ms"), "gates": gq,
                              "solve_bounds": bounds and {k: round(v, 6) for k, v in bounds.items()}, "perturb_seeds": len(jrows)}
            if a.save_features:
                summary["gpu"]["saved"] = len(list((root / "gpu-features" / "feat-v1").glob("*.bin")))
            if nv:
                summary["gpu"]["card"] = card_info
                summary["gpu"]["vulkaninfo"] = vulkan
                summary["gpu"]["page_adapter"] = rep.get("page_adapter")
                summary["chrome_path"] = str(NV_CHROME)
            summary["pass"] = summary.pop("same")
            stamp = time.strftime('%Y%m%d-%H%M%S')
            (root / f"summary-{stamp}.json").write_text(json.dumps(summary))
            (root / f"page-{stamp}.json").write_text(json.dumps(res))  # (the page's answer, to judge again later)
        print(json.dumps(summary))
        for b in bad:
            print("DIFF:", b)
        sys.exit(0 if not bad else 1)
    finally:
        if a.keep:
            print("kept:", root)
        else:
            aside = TMP / "aside"
            aside.mkdir(exist_ok=True)
            if root.parent != aside:
                root.rename(aside / root.name)


if __name__ == "__main__":
    main()
