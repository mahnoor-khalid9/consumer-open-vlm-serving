"""The monitor: a local web page that shows the model serving, live or from a recording.

    Hub             keeps recent events and fans them out to every open page (Server-Sent Events)
    MonitorServer   serves the page, the event stream, and POST /ask (a prompt typed in the page)
    Replayer        plays a recording back with its original timing (no GPU, no model needed)

No torch import: replay runs anywhere Python runs.
"""
import base64
import io
import json
import queue
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("index.html")


class Hub:
    """Recent history (so a page opened late is not empty) plus one queue per open page."""

    def __init__(self):
        self.lock, self.clients = threading.Lock(), []
        self.fixed, self.samples, self.finished, self.current, self.layer = {}, deque(maxlen=900), deque(maxlen=50), [], None

    def __call__(self, event: dict):
        with self.lock:
            kind = event["e"]
            if kind in ("loaded", "mode"):
                self.fixed[kind] = event
            elif kind == "sample":
                self.samples.append(event)
            elif kind == "request":
                self.current = [event]
            elif kind in ("prompt_tokens", "tok") and len(self.current) < 8000:
                self.current.append(event)
            elif kind == "request_end":                # kept once, in finished (a late page gets it there)
                self.finished.append(event)
            elif kind == "layer":
                self.layer = event
            for q in self.clients:
                q.put(event)

    def subscribe(self) -> queue.Queue:
        q = queue.Queue()
        with self.lock:
            history = [*self.fixed.values(), *self.samples, *self.finished, *self.current] + ([self.layer] if self.layer else [])
            for event in sorted(history, key=lambda e: e["t"]):
                q.put(event)
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            self.clients.remove(q)


class Replayer(threading.Thread):
    def __init__(self, hub: Hub, events: list[dict], speed: float = 1.0):
        super().__init__(daemon=True)
        self.hub, self.events, self.speed = hub, sorted(events, key=lambda e: e["t"]), speed

    def run(self):
        t0, wall0 = self.events[0]["t"], time.time()
        self.hub({"t": t0, "e": "mode", "mode": "replay", "speed": self.speed})
        for event in self.events:
            wait = (event["t"] - t0) / self.speed - (time.time() - wall0)
            if wait > 0:
                time.sleep(wait)
            self.hub(event)


class MonitorServer:
    """ask(prompt, image, max_new_tokens, thinking) is called for POST /ask; None = replay only (no prompt box)."""

    def __init__(self, hub: Hub, ask=None, host: str = "127.0.0.1", port: int = 8565):
        self.hub, self.ask, self.host, self.port = hub, ask, host, port

    def serve_forever(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def _reply(self, code, body: bytes, kind="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path != "/events":
                    return self._reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                q = server.hub.subscribe()
                try:
                    while True:
                        try:
                            self.wfile.write(b"data: " + json.dumps(q.get(timeout=10), ensure_ascii=False).encode() + b"\n\n")
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    server.hub.unsubscribe(q)

            def do_POST(self):
                if self.path != "/ask" or server.ask is None:
                    return self._reply(404, b'{"error": "this monitor is a replay"}')
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    prompt = str(body["prompt"]).strip()
                    if not prompt:
                        raise ValueError("empty prompt")
                    image = server._image(body.get("image"))
                    tokens = max(1, min(int(body.get("max_new_tokens", 256)), 4096))
                except (ValueError, KeyError, TypeError) as error:
                    return self._reply(400, json.dumps({"error": str(error)}).encode())
                threading.Thread(target=server.ask, args=(prompt, image, tokens, bool(body.get("thinking"))),
                                 daemon=True).start()
                self._reply(202, b'{"queued": true}')

        print(f"[monitor] http://{self.host}:{self.port}/", flush=True)
        ThreadingHTTPServer((self.host, self.port), Handler).serve_forever()

    @staticmethod
    def _image(data_url):
        """A picture sent by the page as a data URL, as a PIL image (or None)."""
        if not data_url:
            return None
        from PIL import Image
        return Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[-1]))).convert("RGB")
