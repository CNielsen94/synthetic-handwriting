"""A local page for tuning a writer profile with sliders.

    python -m synthetic_handwriting.tuner [--port 8765] [--font-dir fonts] [--profiles-dir profiles]

Open http://127.0.0.1:8765/ . Tick "use profile value" off on a setting to fix it with the
slider or dropdown; the page redraws when you release a control, and "save as profile" writes
the ticked settings to <profiles-dir>/<name>.json. Pages are flat (fast) unless "photo" is on.
The server listens on 127.0.0.1 only.
"""
import argparse
import base64
import io
import json
import os
import random
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .markup import parse
from .preview import DEFAULT_TEXT
from .profiles import load_profiles, profile_specs
from .render import render_letter
from .settings import CATALOGUE, PAPER_TINTS, SettingsError, _plain, parse_spec
from .writing import PEN_KINDS

HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuner.html")
_RENDER_LOCK = threading.Lock()  # cached FreeType faces are not thread-safe
_BAD_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]*")
MAX_BODY = 1_000_000


def _colour_options(name):
    if name == "page.paper.tint":
        return [list(t) for t in PAPER_TINTS]
    seen = []
    for kind in PEN_KINDS.values():
        for colour in kind["colours"]:
            if list(colour) not in seen:
                seen.append(list(colour))
    return seen


def _step(lo, hi, integer):
    if integer:
        return 1
    raw = (hi - lo) / 100
    magnitude = 10 ** (len(str(int(1 / raw))) - 1 if raw < 1 else 0) if raw else 1
    for nice in (1, 2, 5):
        if raw <= nice / magnitude:
            return nice / magnitude
    return raw


def controls():
    """One entry per catalogue setting: what kind of control the page should draw for it."""
    out = []
    for name, s in CATALOGUE.items():
        lo = hi = step = options = None
        kind = "slider" if s.hard is not None else "select"
        if name in ("pen.colour", "page.paper.tint"):
            kind, options = "select", _colour_options(name)
        elif name == "font.name":
            kind = "text"
        elif s.allowed is not None:
            kind, options = "select", [_plain(a) for a in s.allowed]
        if kind == "slider":
            lo, hi = s.hard
            step = _step(lo, hi, s.integer)
        out.append({"name": name, "group": name.split(".")[0], "kind": kind, "min": lo, "max": hi, "step": step,
                    "integer": s.integer, "options": options, "doc": s.doc})
    return out


def _error(exc):
    return {"error": str(exc) or exc.__class__.__name__}


def render_request(payload, font_dir, profiles):
    try:
        profile = payload.get("profile") or None
        settings = payload.get("settings") or {}
        for name, value in settings.items():
            parse_spec(name, value)
        if profile not in (None, "random"):
            profile_specs(profile, profiles)
        variation = payload.get("variation")
        if variation is not None and (isinstance(variation, bool) or not isinstance(variation, (int, float))
                                      or variation < 0):
            raise SettingsError(f"variation must be a number of at least 0, got {variation!r}")
        text = payload.get("text") or DEFAULT_TEXT
        seed = str(payload.get("seed") or "tuner:0")
        with _RENDER_LOCK:
            image, meta = render_letter(parse(text), font_dir, random.Random(seed), profile=profile, settings=settings,
                                        variation=variation, profiles=profiles, camera=bool(payload.get("photo")))
        buf = io.BytesIO()
        image.convert("RGB").save(buf, "JPEG", quality=85)
        return {"image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                "resolved": _plain(meta["profile"]["settings"]),
                "lines": [row["text"] for row in meta["lines"]]}
    except Exception as exc:  # a bad request or an unfit letter must not take the page down
        return _error(exc)


def save_request(payload, profiles_dir):
    try:
        name = payload.get("name")
        if not isinstance(name, str) or not _BAD_NAME.fullmatch(name) or name.endswith("."):
            raise SettingsError(f"profile name {name!r} must be letters, digits, spaces, '_', '-' or '.', "
                                "starting with a letter or digit, with no path separators")
        settings = payload.get("settings") or {}
        for key, value in settings.items():
            parse_spec(key, value)
        extends = payload.get("extends") or None
        if extends is not None and extends not in load_profiles([profiles_dir] if os.path.isdir(profiles_dir) else []):
            raise SettingsError(f"extends: unknown profile {extends!r}")
        if name == extends:
            raise SettingsError(f"a profile cannot extend itself; save under a name other than {name!r}")
        os.makedirs(profiles_dir, exist_ok=True)
        path = os.path.join(profiles_dir, name + ".json")
        if payload.get("overwrite") is not True and (os.path.exists(path) or name in load_profiles()):
            return {"error": f"{name!r} is already a profile (saved or built in); set overwrite to replace it",
                    "exists": True}
        body = {"description": str(payload.get("description") or ""), "settings": settings}
        if extends:
            body = {"extends": extends, **body}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(body, fh, indent=2)
            fh.write("\n")
        return {"saved": path}
    except Exception as exc:
        return _error(exc)


def allowed_request(headers, port):
    """True for a request addressed to this local server from its own page (or from no browser)."""
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if headers.get("Host") not in hosts:
        return False
    origin = headers.get("Origin")
    return origin is None or origin in {f"http://{h}" for h in hosts}


def make_handler(font_dir, profiles_dir):
    def profiles():
        return load_profiles([profiles_dir] if os.path.isdir(profiles_dir) else [])

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body, content_type):
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page aborted this request; nobody is waiting

        def _json(self, data, status=200):
            self._send(status, json.dumps(data).encode("utf-8"), "application/json")

        def do_GET(self):
            if self.path == "/":
                with open(HTML, "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            elif self.path == "/controls":
                try:
                    self._json({"controls": controls(), "profiles": sorted(profiles()), "default_text": DEFAULT_TEXT})
                except Exception as exc:
                    self._json(_error(exc), 500)
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path not in ("/render", "/save"):
                return self._send(404, b"not found", "text/plain")
            if not allowed_request(self.headers, self.server.server_address[1]):
                return self._send(403, b"forbidden", "text/plain")
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json({"error": "bad request: Content-Length is not a number"}, 400)
            if length > MAX_BODY:
                return self._send(413, b"request too large", "text/plain")
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                return self._json({"error": f"bad request: {exc}"}, 400)
            try:
                if self.path == "/render":
                    result = render_request(payload, font_dir, profiles())
                else:
                    result = save_request(payload, profiles_dir)
            except Exception as exc:
                result = _error(exc)
            self._json(result, 400 if "error" in result else 200)

        def log_message(self, fmt, *args):
            sys.stderr.write("tuner: " + fmt % args + "\n")

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--font-dir", default="fonts")
    ap.add_argument("--profiles-dir", default="profiles", help="where saved profiles go and are read from")
    a = ap.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.font_dir, a.profiles_dir))
    print(f"tuner: http://127.0.0.1:{a.port}/  (profiles in {a.profiles_dir})", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
