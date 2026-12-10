"""Load the planner page headlessly with the site's real security headers and check that it runs.

    python3 tests/browser_check.py SITE_PUBLIC_DIR [SHOTS_DIR]

Serves SITE_PUBLIC_DIR on a free local port with the Content-Security-Policy that public/_headers gives
/play/splatweave/planner/, opens the page in headless Chromium (software WebGL, no graphics card), waits for the
weave and the comparison, draws every object in the picker, and fails on any console error, page error or CSP
violation. Screenshots (dark, light, narrow, reduced motion, each object) go to SHOTS_DIR when given.
"""
import contextlib
import fnmatch
import functools
import http.server
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGE = "/play/splatweave/planner/"


def headers_for(public: Path, path: str) -> dict:
    """The headers Netlify-style _headers rules give `path` (later, more specific rules win per header)."""
    rules, current = [], None
    for line in (public / "_headers").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith((" ", "\t")):
            current = (line.strip(), {})
            rules.append(current)
        elif current:
            k, _, v = line.strip().partition(":")
            current[1][k.strip()] = v.strip()
    out = {}
    for pattern, hs in rules:
        if fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(path, pattern.rstrip("*")):
            out.update(hs)
    return out


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript"}

    def log_message(self, *_):
        pass

    def end_headers(self):
        for k, v in headers_for(Path(self.directory), self.path.split("?")[0]).items():
            self.send_header(k, v)
        super().end_headers()


@contextlib.contextmanager
def serve(public: Path):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(public)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def check(public: Path, shots: Path | None):
    csp = headers_for(public, PAGE).get("Content-Security-Policy", "")
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp.split("script-src")[1].split(";")[0], csp
    print("CSP:", csp)
    problems = []
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    with serve(public) as base, sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        for name, opts in [("dark", {"color_scheme": "dark"}), ("light", {"color_scheme": "light"}),
                           ("narrow", {"color_scheme": "dark", "viewport": {"width": 390, "height": 844}, "device_scale_factor": 2}),
                           ("reduced", {"color_scheme": "dark", "reduced_motion": "reduce"})]:
            context = browser.new_context(viewport=opts.pop("viewport", {"width": 1360, "height": 1000}), **opts)
            page = context.new_page()
            page.on("console", lambda m, n=name: m.type in ("error", "warning") and problems.append(f"{n} console {m.type}: {m.text}"))
            page.on("pageerror", lambda e, n=name: problems.append(f"{n} page error: {e}"))
            page.add_init_script("document.addEventListener('securitypolicyviolation', e => console.error('CSP violation: ' + e.violatedDirective + ' ' + e.blockedURI))")
            page.goto(base + PAGE)
            page.wait_for_function("() => document.getElementById('status').textContent.startsWith('Planned in')", timeout=60000)
            status = page.text_content("#status")
            page.wait_for_function("() => document.getElementById('finding').textContent.startsWith('With these settings')", timeout=120000)
            finding = page.text_content("#finding")
            # the canvas has drawn something: sample its pixels through a screenshot of the element
            png = page.locator("#view").screenshot()
            assert len(png) > 20000, f"{name}: the sphere looks empty ({len(png)} bytes)"
            playing = page.get_attribute("#play", "aria-pressed")
            if name == "reduced":
                assert playing == "false", "reduced motion: playback started by itself"
                assert page.input_value("#step") == page.get_attribute("#step", "max"), "reduced motion: should show the finished weave"
            metrics = page.locator("#metrics dd").count()
            assert metrics >= 9, f"{name}: {metrics} counters"
            assert page.locator("#charts path.series").count() == 9, "three charts with three lines each"
            print(f"{name}: {status} | playing {playing} | {finding[:160]}…")
            if name == "dark":
                # every object in the picker draws (the plan does not change with it)
                shapes = page.eval_on_selector_all("#shape option", "os => os.map(o => o.value)")
                assert len(shapes) >= 5, shapes
                for shape in shapes:
                    page.select_option("#shape", shape)
                    page.wait_for_timeout(250)
                    png = page.locator("#view").screenshot(path=str(shots / f"planner-shape-{shape}.png") if shots else None)
                    assert len(png) > 20000, f"{shape}: the sphere looks empty"
                page.select_option("#shape", shapes[0])
                print("objects drawn:", ", ".join(shapes))
            if shots:
                if name != "reduced":
                    page.click("#play") if playing == "true" else None
                    page.fill("#step", "0")
                    page.evaluate("s => { const e = document.getElementById('step'); e.value = s; e.dispatchEvent(new Event('input')); }", str(int(page.get_attribute("#step", "max")) // 3))
                    page.wait_for_timeout(400)
                page.screenshot(path=str(shots / f"planner-{name}.png"), full_page=True)
                page.locator(".experiment").screenshot(path=str(shots / f"planner-{name}-panel.png"))
            context.close()
        # a second plan: change the order and the views, and the page plans again without errors
        context = browser.new_context(viewport={"width": 1360, "height": 1000}, color_scheme="dark")
        page = context.new_page()
        page.on("pageerror", lambda e: problems.append(f"replan page error: {e}"))
        page.on("console", lambda m: m.type == "error" and problems.append(f"replan console: {m.text}"))
        page.goto(base + PAGE)
        page.wait_for_function("() => document.getElementById('status').textContent.startsWith('Planned in')", timeout=60000)
        page.select_option("#order", "1")
        page.evaluate("() => { const e = document.getElementById('views'); e.value = '160'; e.dispatchEvent(new Event('input')); }")
        page.wait_for_function("() => document.getElementById('status').textContent.includes('Planned in') && document.getElementById('views-out').value === '160'", timeout=60000)
        page.wait_for_timeout(1500)
        print("replan:", page.text_content("#status"))
        if shots:
            page.screenshot(path=str(shots / "planner-coverage-160.png"), full_page=False)
        context.close()
        browser.close()
    if problems:
        raise SystemExit("\n".join(problems))
    print("planner page: loads under the real CSP, plans, plays, compares; no errors")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None)
