"""Headless check of splatweave.js, the trainer's module for other pages, under the site's own headers.

Copies the built trainer folder from a site's public/ into a temporary root, adds a test page beside it (same
origin, same Content-Security-Policy as the site's /play/splatweave/ pages), and in headless Chromium: trains a
built-in object's pictures on the page's thread, in a worker the module starts (with progress, a preview and a
stop), and inside a module worker of the page's own. Fails on any console error, blocked request or failed check.
The server stops and the temporary root is removed when the check ends.

    python3 tools/check_module.py [--site ~/site]
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
from check_page import header_rules, headers_for, serve  # noqa: E402

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>splatweave.js check</title>
<script type="module" src="test.js"></script></head><body><pre id="out"></pre></body></html>
"""

TEST = """import { loadTrainer, trainInWorker, readPly } from "../trainer/splatweave.js";
const out = document.getElementById("out");
const report = {};
try {
  const t = await loadTrainer();
  const views = await t.example({ object: "chair" });
  let calls = 0;
  const a = await t.train(views, { steps: 100, progressEvery: 50, onProgress: () => calls++ });
  report.page = { heldOut: a.heldOut, count: a.gaussians.count, progressCalls: calls, plyBytes: a.ply.length };
  const progress = [];
  let preview = false;
  const b = await trainInWorker(views, { steps: 400, progressEvery: 100, preview: 1, onProgress: (p) => {
    progress.push([p.step, p.heldOut === null ? null : +p.heldOut.toFixed(4), +p.stepsPerSecond.toFixed(1)]);
    preview ||= p.preview?.data?.length === 4 * 96 * 96;
  } });
  report.worker = { heldOut: b.heldOut, count: b.gaussians.count, readBack: readPly(b.ply).count, cameras: b.cameras.length, progress, preview, seconds: b.seconds };
  const ac = new AbortController();
  report.stop = await trainInWorker(views, { steps: 3000, progressEvery: 50, signal: ac.signal,
    onProgress: (p) => p.step >= 100 && ac.abort() }).then(() => "finished", (e) => e.name);
  report.ownWorker = await new Promise((resolve, reject) => {
    const w = new Worker(new URL("test-worker.js", import.meta.url), { type: "module" });
    w.onmessage = (e) => { w.terminate(); resolve(e.data); };
    w.onerror = (e) => { w.terminate(); reject(new Error(e.message)); };
  });
} catch (e) {
  report.error = `${e.name}: ${e.message}`;
}
out.textContent = JSON.stringify(report);
out.dataset.done = "1";
"""

WORKER = """import { loadTrainer } from "../trainer/splatweave.js";
const t = await loadTrainer();
const views = await t.example({ object: "lamp", size: 64 });
const r = await t.train(views, { steps: 150, size: 64 });
self.postMessage({ heldOut: r.heldOut, count: r.gaussians.count, cameras: r.cameras.length });
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=str(Path.home() / "site"))
    args = ap.parse_args()
    public = Path(args.site).expanduser() / "public"
    rules = header_rules((public / "_headers").read_text())
    problems, report = [], {}
    with tempfile.TemporaryDirectory(prefix="sw-module-") as tmp:
        root = Path(tmp)
        shutil.copytree(public / "play/splatweave/trainer", root / "play/splatweave/trainer")
        test = root / "play/splatweave/module-check"
        test.mkdir(parents=True)
        (test / "index.html").write_text(PAGE)
        (test / "test.js").write_text(TEST)
        (test / "test-worker.js").write_text(WORKER)
        server = serve(root, rules)
        path = "/play/splatweave/module-check/"
        report["csp"] = headers_for(rules, path).get("Content-Security-Policy")
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page()
                page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") else None)
                page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
                page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url} {r.failure}"))
                page.goto(f"http://127.0.0.1:{server.server_port}{path}")
                page.locator("#out[data-done]").wait_for(timeout=300_000)
                report.update(json.loads(page.text_content("#out")))
                browser.close()
        finally:
            server.shutdown()
    w, o = report.get("worker", {}), report.get("ownWorker", {})
    checks = {
        "no error": "error" not in report,
        "page thread trains": report.get("page", {}).get("count", 0) > 1000 and report["page"]["progressCalls"] >= 3,
        "worker trains with progress and preview": w.get("count", 0) > 1000 and len(w.get("progress", [])) >= 4 and w.get("preview") is True,
        "worker's ply reads back": w.get("readBack") == w.get("count"),
        "worker held-out falls": len(w.get("progress", [])) >= 2 and w["progress"][-1][1] < w["progress"][0][1],
        "a stop ends the worker": report.get("stop") == "AbortError",
        "works inside the caller's own worker": o.get("count", 0) > 500 and o.get("cameras") == 32,
    }
    report["checks"] = checks
    report["problems"] = problems
    print(json.dumps(report, indent=1))
    ok = all(checks.values()) and not problems
    print("all passed" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
