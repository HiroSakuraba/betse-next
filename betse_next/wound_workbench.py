"""Local HTTP interface for drawing and running tissue experiments."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import logging
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from pydantic import ValidationError

from betse_next.presets import list_animal_presets
from betse_next.wound_replay import WoundExperiment, replay_template, run_wound_replay, wound_preview

_log = logging.getLogger(__name__)


class WoundServer(ThreadingHTTPServer):
    def __init__(self, port: int):
        super().__init__(("127.0.0.1", port), WoundHandler)
        self.solver_lock = Lock()
        editor = files("betse_next").joinpath("data/wound_workbench.html").read_text(encoding="utf-8")
        self.page = (replay_template().replace("<!-- REPLAY_DATA -->", "null")
                     .replace("<!-- WORKBENCH -->", editor))


class WoundHandler(BaseHTTPRequestHandler):
    def _send(self, status, payload, content_type="application/json; charset=utf-8"):
        content = payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; img-src data:; "
                         "frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, status, payload):
        self._send(status, json.dumps(payload, allow_nan=False, separators=(",", ":")))

    def _local(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host not in hosts or (origin is not None and origin != f"http://{host}"):
            self._json(403, {"error": "Open the workbench at its local address."})
            return False
        return True

    def _solve(self, action):
        if not self.server.solver_lock.acquire(blocking=False):
            self._json(409, {"error": "The solver is busy. Try again when the current run finishes."})
            return
        try:
            result = action()
        except ValueError as error:
            self._json(422, {"error": str(error)})
        except Exception:
            _log.exception("Wound experiment failed")
            self._json(500, {"error": "The solver could not finish the experiment. Check the terminal for details."})
        else:
            self._json(200, result)
        finally:
            self.server.solver_lock.release()

    def do_GET(self):
        if not self._local():
            return
        url = urlsplit(self.path)
        if url.path == "/":
            self._send(200, self.server.page, "text/html; charset=utf-8")
        elif url.path == "/replay-template":
            self._send(200, replay_template(), "text/plain; charset=utf-8")
        elif url.path == "/api/preview":
            qs = parse_qs(url.query)
            try:
                seed = int(qs.get("seed", ["11"])[0])
                if not 0 <= seed < 2**32:
                    raise ValueError
            except ValueError:
                self._json(400, {"error": "Enter a whole-number seed between 0 and 4294967295."})
                return
            preset = qs.get("preset", ["mammalian_epithelium"])[0]
            if preset not in set(list_animal_presets()):
                self._json(400, {"error": f"Unknown preset '{preset}'."})
                return
            self._solve(lambda: wound_preview(seed, preset=preset))
        elif url.path == "/favicon.ico":
            self._send(204, "", "image/x-icon")
        else:
            self._json(404, {"error": "This resource does not exist."})

    def do_POST(self):
        if not self._local():
            return
        if self.path != "/api/run":
            self._json(404, {"error": "This resource does not exist."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Send the experiment as JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 1 <= length <= 8192:
            self._json(413, {"error": "The experiment must fit in 8 KiB."})
            return
        try:
            experiment = WoundExperiment.model_validate_json(self.rfile.read(length))
        except ValidationError as error:
            issue = error.errors(include_context=False, include_input=False, include_url=False)[0]
            field = ".".join(map(str, issue["loc"]))
            self._json(422, {"error": f"{field}: {issue['msg']}" if field else issue["msg"]})
            return
        self._solve(lambda: run_wound_replay(experiment=experiment))


def serve_wound_workbench(port: int = 8766) -> None:
    with WoundServer(port) as server:
        print(f"Wound Repair Lab at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
