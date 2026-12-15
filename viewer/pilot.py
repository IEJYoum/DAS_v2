"""Headless core pilot. No permission dialog, old viewer, or web server.

python -m viewer.pilot --request REQUEST.json --store STORE --out RESULT.json
    [--session SESSION.json] [--browser PATH]

This first batch supports label/session/save operations, not image capture/mail.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from support.filesystem_utils import atomic_write_json
from .contracts import text, validate_context
from .records import load_store, materialize, write_record

ROOT = Path(__file__).resolve().parent


def find_browser(explicit=None):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ValueError("browser not found: " + str(path))
        return str(path.resolve())
    candidates = [os.environ.get("DASV_BROWSER"),
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    candidates += [shutil.which(name) for name in ("chromium", "chromium-browser", "google-chrome", "microsoft-edge")]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise ValueError("No Chromium browser found; pass --browser or set DASV_BROWSER")


def browser_request(request, *, browser=None, timeout=60):
    browser = find_browser(browser)
    with tempfile.TemporaryDirectory(prefix="dasv_pilot_") as temporary:
        root = Path(temporary)
        shutil.copytree(ROOT / "engine", root / "engine", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "apps/core_review.html", root / "index.html")
        shutil.copyfile(ROOT / "apps/core_review.js", root / "core_review.js")
        payload = json.dumps(request, ensure_ascii=False, allow_nan=False)
        script = "window.DASV_REQUEST = JSON.parse(" + json.dumps(payload, ensure_ascii=False).replace("</", "<\\/") + ");\n"
        (root / "request.js").write_text(script, encoding="utf-8")
        completed = subprocess.run([
            browser, "--headless", "--disable-gpu", "--no-first-run", "--allow-file-access-from-files",
            "--user-data-dir=" + str(root / "browser-profile"), "--dump-dom", "--virtual-time-budget=10000",
            (root / "index.html").as_uri(),
        ], capture_output=True, encoding="utf-8", errors="replace", timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        match = re.search(r'<pre id="DASV_RESULT">(.*?)</pre>', completed.stdout, re.S)
        if completed.returncode != 0 or not match:
            raise RuntimeError("Browser returned no complete core result: " + completed.stderr[-1200:])
        return json.loads(html.unescape(match.group(1)))


def _execute_session(request, store, *, session_path=None, browser=None):
    required = {"contract", "version", "context", "records", "commands"}
    if not isinstance(request, dict) or set(request) != required or request["contract"] != "dasv.pilot" or type(request["version"]) is not int or request["version"] != 1:
        raise ValueError("invalid pilot request contract")
    context = validate_context(request["context"])
    if not isinstance(request["records"], list) or not isinstance(request["commands"], list):
        raise ValueError("pilot records/commands must be arrays")
    for command in request["commands"]:
        if not isinstance(command, dict) or not {"name", "args", "operation"} <= set(command) <= {"name", "args", "operation", "dryRun"}:
            raise ValueError("invalid command request fields")
        text(command["operation"], "command operation", opaque=True)
        if "dryRun" in command and type(command["dryRun"]) is not bool:
            raise ValueError("dryRun must be boolean")
    disk = load_store(store, context)
    if disk["errors"]:
        raise ValueError("store contains invalid committed records: " + str(disk["errors"]))
    current = request["records"] + disk["records"]
    snapshot = None
    if session_path and Path(session_path).exists():
        snapshot = json.loads(Path(session_path).read_text(encoding="utf-8"))
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("committed"), list):
            raise ValueError("invalid saved session")
        snapshot["committed"] += current
        current = snapshot["committed"] + snapshot["pending"]
    materialize(current, context)
    if snapshot is not None:
        snapshot["committed"] = list({r["id"]: r for r in snapshot["committed"]}.values())
    current = list({r["id"]: r for r in current}.values())
    result = browser_request({**request, "records": current, "snapshot": snapshot}, browser=browser)
    if "snapshot" not in result:
        return result
    receipts, written = [], {}
    for publication in result["publications"]:
        for record in publication:
            try:
                receipt = write_record(store, record, context)
                written[record["id"]] = record
            except (ValueError, OSError) as exc:
                receipt = {"status": "failed", "id": record["id"], "error": str(exc)}
                result["ok"] = False
            receipts.append(receipt)
    state = result["snapshot"]
    state["committed"].extend(written.values())
    state["pending"] = [r for r in state["pending"] if r["id"] not in written]
    # Keep exact per-command delivery outcomes for retries, not just a window-local signature.
    for entry in state["history"]:
        outcome = entry.get("result", {})
        if entry["name"] == "store.save" and outcome.get("status") == "publication_requested":
            previous = {r["id"]: r for r in outcome.get("receipts", [])}
            previous.update({r["id"]: r for r in receipts if r["id"] in outcome["ids"]})
            matching = list(previous.values())
            if matching:
                outcome["receipts"] = matching
                outcome["status"] = "written" if len(matching) == len(outcome["ids"]) and all(r["status"] != "failed" for r in matching) else "partial_failure"
                if outcome["status"] == "partial_failure":
                    entry["ok"] = False
    state["committed"] = list({r["id"]: r for r in state["committed"]}.values())
    for entry in result["commands"]:
        updated = next((e for e in state["history"] if e["n"] == entry["n"]), None)
        if updated is not None:
            entry.update(updated)
    result["read"]["pending"] = len(state["pending"])
    result["read"]["history"] = state["history"][-100:]
    result["receipts"] = receipts
    result["store_pending"] = disk["pending"]
    result["saved_state"] = materialize(state["committed"] + state["pending"], context)
    if session_path:
        atomic_write_json(session_path, state)
    return result


def execute(request, store, *, session_path=None, browser=None):
    """One owner per mutable pilot snapshot; shared records remain lock-free.

    Refuse a competing process rather than overwrite its unsaved session state.
    Crash-left reservations require explicit recovery, never automatic stealing.
    """
    if session_path is None:
        return _execute_session(request, store, browser=browser)
    path = Path(session_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    reservation = path.with_name(path.name + ".busy")
    try:
        reservation.mkdir()
    except FileExistsError:
        raise ValueError("pilot session is busy or needs explicit recovery: " + str(path))
    try:
        return _execute_session(request, store, session_path=path, browser=browser)
    finally:
        reservation.rmdir()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--store", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--session")
    parser.add_argument("--browser")
    args = parser.parse_args(argv)
    try:
        result = execute(json.loads(Path(args.request).read_text(encoding="utf-8")),
                         args.store, session_path=args.session, browser=args.browser)
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result = {"ok": False, "error": str(exc)}
    atomic_write_json(args.out, result)
    print(json.dumps({"ok": result["ok"], "out": str(Path(args.out).resolve())}))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
