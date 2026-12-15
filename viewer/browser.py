"""One Chromium launch path for the pilot and browser tests; normal file security."""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import warnings
from pathlib import Path


def find_browser(explicit=None):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ValueError("browser not found: " + str(path))
        return str(path.resolve())
    candidates = [os.environ.get("DASV_BROWSER"),
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"]
    candidates += [shutil.which(name) for name in ("chromium", "chromium-browser", "google-chrome", "microsoft-edge")]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise ValueError("No Chromium browser found; pass --browser or set DASV_BROWSER")


def run_html(path, result_id, *, browser=None, timeout=45, diagnostics=None):
    """Wait for the explicit result, not Chromium's background process/pipe lifetime."""
    browser = find_browser(browser)
    started = time.monotonic()
    temporary = tempfile.TemporaryDirectory(prefix="dasv_browser_")
    report = diagnostics if diagnostics is not None else {}
    try:
        root = Path(temporary.name)
        output, log = root / "dom.html", root / "stderr.txt"
        pattern = re.compile(r'<pre id="' + re.escape(result_id) + r'">(.*?)</pre>', re.S)
        command = [browser, "--headless", "--disable-gpu", "--no-first-run",
                   "--user-data-dir=" + str(root / "profile"), "--dump-dom", "--virtual-time-budget=10000",
                   Path(path).resolve().as_uri()]
        with output.open("wb") as stdout, log.open("wb") as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                while True:
                    dom = output.read_text(encoding="utf-8", errors="replace")
                    code, match = process.poll(), pattern.search(dom)
                    elapsed = time.monotonic() - started
                    report.update(phase="result", returncode=code, seconds=round(elapsed, 3),
                                  output_bytes=output.stat().st_size)
                    if code not in (None, 0) or (code == 0 and not match) or elapsed >= timeout:
                        report.update(dom_tail=dom[-1200:], stderr_tail=log.read_text(encoding="utf-8", errors="replace")[-1200:])
                        raise RuntimeError("Browser returned no complete result: " + json.dumps(report))
                    if match:
                        result = json.loads(html.unescape(match.group(1)))
                        break
                    time.sleep(0.05)
                # A completed request is independent of an idle Edge plugin's lifetime.
                try:
                    process.wait(timeout=min(2, max(0.01, timeout - elapsed)))
                    report["terminated_after_result"] = False
                except subprocess.TimeoutExpired:
                    report["terminated_after_result"] = True
                report["phase"] = "complete"
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
                report["exit_returncode"] = process.returncode
        return result
    finally:
        # Only this call's owned scratch directory; never retry viewer operations.
        deadline = time.monotonic() + 2
        while True:
            try:
                temporary.cleanup()
                break
            except OSError:
                if time.monotonic() >= deadline:
                    report["retained_scratch"] = temporary.name
                    warnings.warn("Browser scratch is still locked: " + temporary.name)
                    break
                time.sleep(0.05)
