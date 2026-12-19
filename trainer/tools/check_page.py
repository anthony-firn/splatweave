"""Headless check of the trainer page under the site's own headers.

Serves a site's public/ folder on a free local port, sending for each path the headers public/_headers gives it
(the most specific Content-Security-Policy wins, as on the live site), opens the trainer page in headless Chromium,
trains for a while, records steps per second and the held-out score, takes screenshots and fails on any console
error or blocked request. The server stops when the check ends.

    python3 tools/check_page.py [--site ~/site] [--seconds 60] [--out DIR]   (default: a new temporary folder)
"""
import argparse
import fnmatch
import functools
import json
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright


def header_rules(text):
    rules, path = [], None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            path = line.strip()
            rules.append((path, {}))
        elif path:
            name, _, value = line.strip().partition(":")
            rules[-1][1][name.strip()] = value.strip()
    return rules


def headers_for(rules, url_path):
    # every matching rule contributes; a later, longer pattern overrides the same header of a shorter one
    out = {}
    matching = [(p, h) for p, h in rules if fnmatch.fnmatchcase(url_path, p) or url_path == p.rstrip("*")]
    for _, h in sorted(matching, key=lambda r: len(r[0])):
        out.update(h)
    return out


def check_ply(path):
    """Read a 3DGS .ply with numpy alone: header, vertex count, and that every value is finite."""
    import numpy as np

    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    head = data[:end].decode()
    count = int(next(l.split()[2] for l in head.splitlines() if l.startswith("element vertex")))
    props = [l.split()[2] for l in head.splitlines() if l.startswith("property float")]
    rows = np.frombuffer(data[end:], dtype="<f4").reshape(count, len(props))
    col = {n: rows[:, i] for i, n in enumerate(props)}
    q = np.stack([col[f"rot_{k}"] for k in range(4)], 1)
    return {
        "bytes": len(data), "gaussians": count, "properties": len(props), "finite": bool(np.isfinite(rows).all()),
        "format": head.splitlines()[1], "has_f_rest": any(p.startswith("f_rest") for p in props),
        "unit_quaternions": bool(np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-4)),
        "y_range": [round(float(col["y"].min()), 2), round(float(col["y"].max()), 2)],
    }


def serve(root, rules):
    class Handler(SimpleHTTPRequestHandler):
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript"}

        def end_headers(self):
            for k, v in headers_for(rules, self.path.split("?")[0]).items():
                self.send_header(k, v)
            super().end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=str(Path.home() / "site"))
    ap.add_argument("--path", default="/play/splatweave/trainer/")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--out", help="where the screenshots go (default: a new temporary folder)")
    args = ap.parse_args()
    public = Path(args.site).expanduser() / "public"
    rules = header_rules((public / "_headers").read_text())
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="check-page-"))
    out.mkdir(parents=True, exist_ok=True)
    print("screenshots:", out, flush=True)
    server = serve(public, rules)
    url = f"http://127.0.0.1:{server.server_port}{args.path}"
    problems, report = [], {"url_path": args.path, "csp": headers_for(rules, args.path).get("Content-Security-Policy")}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1360, "height": 1000}, color_scheme="dark")
            page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
            page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url} {r.failure}"))
            t0 = time.time()
            page.goto(url)
            # locators run outside the page's script world, so the page's CSP (no eval) does not stop them
            page.locator("#status", has_text="Press Start").wait_for(timeout=120_000)
            report["views_s"] = round(time.time() - t0, 1)
            report["status_ready"] = page.text_content("#status")
            page.screenshot(path=str(out / "1-ready.png"), full_page=True)
            page.click("#go")
            t1 = time.time()
            marks = {}
            for at in (12, 20, args.seconds):
                page.wait_for_timeout(max(0, (t1 + at - time.time()) * 1000))
                marks[at] = {
                    "step": page.text_content("#n-step"), "rate": page.text_content("#n-rate"),
                    "rate_training_alone": page.get_attribute("#n-rate", "title"), "held": page.text_content("#n-held"),
                    "camera": page.text_content("#n-cam"), "exposure": page.text_content("#n-exp"),
                }
                page.screenshot(path=str(out / f"2-after-{int(at)}s.png"), full_page=True)
            report["marks"] = marks
            page.locator("#plot").scroll_into_view_if_needed()
            box = page.locator("#plot").bounding_box()
            page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
            page.wait_for_timeout(300)
            page.locator(".tr-chart").screenshot(path=str(out / "3-chart-hover.png"))
            # the Gaussians as a .ply download, read back with an independent parser
            with page.expect_download() as info:
                page.click("#export")
            path = out / "fit.ply"
            info.value.save_as(path)
            report["ply"] = check_ply(path)
            report["export_status"] = page.text_content("#status")
            # a second run: exposure correction off, from the same seeds
            page.click("label:has(#s-fix)")
            page.wait_for_timeout(1000)
            report["status_second_run"] = page.text_content("#status")
            if page.text_content("#go") != "Pause":
                page.click("#go")
            page.wait_for_timeout(15_000)
            report["legend"] = page.locator("#legend li").all_text_contents()
            # a held-out view
            page.click('#thumbs button[data-k="8"]')
            page.wait_for_timeout(800)
            report["held_view_info"] = page.text_content("#view-info")
            page.screenshot(path=str(out / "4-two-runs-held-view.png"), full_page=True)
            page.click("#go")  # pause
            page.emulate_media(color_scheme="light")
            page.wait_for_timeout(500)
            page.screenshot(path=str(out / "5-light.png"), full_page=True)
            # another object: the views are drawn again
            page.select_option("#s-object", "1")
            page.locator("#status", has_text="Press Start").wait_for(timeout=120_000)
            page.click("#go")
            page.wait_for_timeout(8_000)
            page.click("#go")
            page.wait_for_timeout(500)
            report["second_object_status"] = page.text_content("#status")
            page.screenshot(path=str(out / "5b-chair.png"), full_page=True)
            page.set_viewport_size({"width": 390, "height": 860})
            page.wait_for_timeout(500)
            page.screenshot(path=str(out / "6-phone.png"), full_page=True)
            from PIL import Image
            report["horizontal_overflow"] = Image.open(out / "6-phone.png").width > 390
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    report["problems"] = problems
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if problems or report.get("horizontal_overflow") else 0)


if __name__ == "__main__":
    main()
