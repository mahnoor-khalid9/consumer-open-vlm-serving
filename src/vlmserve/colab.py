"""Small notebook interface; the model lives in a separate, stoppable process."""
import atexit
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen


CONFIGS = [
    {"label": "4-bit: all decoder layers stay on the GPU; lowest host RAM requirement.",
     "args": ["--precision", "nf4"]},
    {"label": "21 streamed layers: half the decoder layers stay in CPU RAM; needs high RAM.",
     "args": ["--preset", "stream21", "--precision", "fp16"]},
    {"label": "42 streamed layers: all decoder layers stay in CPU RAM; less GPU memory, slower; needs high RAM.",
     "args": ["--preset", "stream42", "--precision", "fp16"]},
]

_server = None
_cancel = threading.Event()
_lock = threading.Lock()


def _terminate(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _stop(expected=None):
    global _server
    with _lock:
        if expected is not None and _server is not expected:
            return
        process, _server = _server, None
        _cancel.set()
        _terminate(process)


def stop():
    """End this demo's serving process and release its CPU/GPU allocations."""
    _stop()
    print("Demo stopped; its GPU memory has been released.")


def _health(port):
    with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
        return json.load(response)


def _watch_idle(process, port, cancel, seconds):
    # Dashboard polling is not user activity, so an abandoned open tab also expires.
    unavailable_since = None
    while not cancel.wait(min(5, seconds)) and process.poll() is None:
        try:
            health = _health(port)
            unavailable_since = None
            if not health["busy"] and health["idle_seconds"] >= seconds:
                _stop(expected=process)
                print("Demo stopped after inactivity; its GPU memory has been released.")
                return
        except (URLError, OSError, ValueError, KeyError):
            unavailable_since = unavailable_since or time.monotonic()
            if time.monotonic() - unavailable_since >= seconds:
                _stop(expected=process)
                return


def start(choice, *, port=8565, idle_minutes=10, startup_timeout=1800, embed=True):
    """Load choice 1/2/3, replacing the previous model; stop on idle or kernel exit."""
    global _server, _cancel
    choice = str(choice).strip()
    if choice not in ("1", "2", "3"):
        raise ValueError("Choose 1, 2, or 3.")
    if idle_minutes <= 0:
        raise ValueError("idle_minutes must be positive")
    _stop()
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise RuntimeError("Stop the previous notebook server, then try again.") from error
    config = CONFIGS[int(choice) - 1]
    print("Loading " + config["label"], flush=True)
    log = Path(tempfile.gettempdir()) / f"vlmserve-colab-{port}.log"
    with _lock:
        _cancel = threading.Event()
        cancel = _cancel
        with log.open("w") as handle:
            _server = process = subprocess.Popen(
                [sys.executable, "-u", "-m", "vlmserve", "serve", *config["args"],
                 "--port", str(port), "--max-new-tokens", "1024"],
                stdout=handle, stderr=subprocess.STDOUT,
            )
    try:
        deadline = time.monotonic() + startup_timeout
        while True:
            if process.poll() is not None:
                raise RuntimeError("Loading failed. For choices 2/3, check CPU RAM.\n" + log.read_text()[-4000:])
            try:
                if _health(port)["ready"]:
                    break
            except (URLError, OSError, ValueError, KeyError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("Loading timed out.\n" + log.read_text()[-4000:])
            if cancel.wait(1):
                return
        threading.Thread(target=_watch_idle, args=(process, port, cancel, idle_minutes * 60), daemon=True).start()
        print(f"Ready. Stops automatically after {idle_minutes:g} minutes without a request.")
        if embed:
            from google.colab import output
            output.serve_kernel_port_as_iframe(port, path="/?transport=poll", height=900)
    except BaseException:
        _stop(expected=process)
        raise


atexit.register(_stop)
